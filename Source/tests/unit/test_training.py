# -*- coding: utf-8 -*-
"""
Unit & smoke tests for config, LR schedule, training, checkpoint reload,
batch vs single-sample inference, and evaluation immutability (Q09, Q10, Q11).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from minifasttext.checkpoint import load_checkpoint, save_checkpoint
from minifasttext.config import load_config, validate_config_dict
from minifasttext.model import MiniFastText
from minifasttext.predict import load_jsonl_records, predict_records
from minifasttext.train import compute_linear_token_lr, train_and_evaluate
from minifasttext.vocab import build_vocab

ROOT = Path(__file__).resolve().parents[2]
TOY_DATA = ROOT / "tests" / "fixtures" / "toy_separable.jsonl"
DEBUG_CFG = ROOT / "configs" / "b_debug.json"


def _weights_checksum(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def test_q09_linear_token_lr_schedule_start_mid_end_and_clamp():
    """Q09: Verify lr at start, mid, end, clamping at 0, and monotonic non-increase."""
    initial_lr = 0.25
    budget = 1000

    lr_start = compute_linear_token_lr(initial_lr, 0, budget, "linear_tokens")
    lr_mid = compute_linear_token_lr(initial_lr, 500, budget, "linear_tokens")
    lr_end = compute_linear_token_lr(initial_lr, 1000, budget, "linear_tokens")
    lr_over = compute_linear_token_lr(initial_lr, 1200, budget, "linear_tokens")

    assert lr_start == pytest.approx(0.25)
    assert lr_mid == pytest.approx(0.125)
    assert lr_end == pytest.approx(0.0)
    assert lr_over == pytest.approx(0.0)

    # Never increases across a full monotonic token sequence
    seq = [compute_linear_token_lr(initial_lr, t, budget) for t in range(0, 1100, 100)]
    assert all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))


def test_config_rejects_unknown_keys_and_invalid_combinations():
    raw = json.loads(DEBUG_CFG.read_text(encoding="utf-8"))

    bad_unknown = dict(raw)
    bad_unknown["surprise_key"] = 123
    with pytest.raises(ValueError, match="Unknown config key"):
        validate_config_dict(bad_unknown)

    bad_bucket = dict(raw)
    bad_bucket["word_ngrams"] = 1
    bad_bucket["bucket"] = 10_000_000
    with pytest.raises(ValueError, match="bucket=0"):
        validate_config_dict(bad_bucket)

    for bad_lr in (float("nan"), float("inf"), float("-inf")):
        bad_lr_cfg = dict(raw)
        bad_lr_cfg["lr"] = bad_lr
        with pytest.raises(ValueError, match="finite"):
            validate_config_dict(bad_lr_cfg)

    # F06 strict type checks: reject bool("false") string, bool-as-int, and num_classes != 4
    bad_bool_str = dict(raw, shuffle="false")
    with pytest.raises(ValueError, match="boolean"):
        validate_config_dict(bad_bool_str)

    bad_bool_int = dict(raw, dim=True)
    with pytest.raises(ValueError, match="integer"):
        validate_config_dict(bad_bool_int)

    bad_classes = dict(raw, num_classes=3)
    with pytest.raises(ValueError, match="num_classes"):
        validate_config_dict(bad_classes)


def test_protocol_preflight_blocks_tuning_and_final_misuse(tmp_path: Path):
    raw = json.loads(DEBUG_CFG.read_text(encoding="utf-8"))

    # Tuning cannot set max_updates or use non-standard splits
    bad_tune = dict(raw, stage="tuning", train_split="train_fit", eval_split="validation")
    with pytest.raises(ValueError, match="max_updates"):
        validate_config_dict(bad_tune)

    good_tune_cfg = validate_config_dict(
        dict(
            raw,
            stage="tuning",
            data_manifest=str(tmp_path / "missing_manifest.json"),
            train_split="train_fit",
            eval_split="validation",
            max_updates=None,
        )
    )
    # Missing manifest must be rejected
    with pytest.raises(FileNotFoundError, match="data_manifest"):
        train_and_evaluate(
            cfg=good_tune_cfg,
            train_path=TOY_DATA,
            eval_path=TOY_DATA,
            run_id="bad_tune_missing_manifest",
            out_root=tmp_path,
        )

    # Even with an existing manifest, train_path == eval_path must be rejected
    fake_manifest = tmp_path / "manifest.json"
    fake_manifest.write_text("{}", encoding="utf-8")
    tune_with_manifest = validate_config_dict(
        dict(
            raw,
            stage="tuning",
            data_manifest=str(fake_manifest),
            train_split="train_fit",
            eval_split="validation",
            max_updates=None,
        )
    )
    with pytest.raises(ValueError, match="same file"):
        train_and_evaluate(
            cfg=tune_with_manifest,
            train_path=TOY_DATA,
            eval_path=TOY_DATA,
            run_id="bad_tune_same_file",
            out_root=tmp_path,
        )

    # Final without selection_lock must be rejected
    final_cfg = validate_config_dict(
        dict(
            raw,
            stage="final",
            data_manifest=str(fake_manifest),
            train_split="train_full",
            eval_split="test",
            max_updates=None,
        )
    )
    other_eval = tmp_path / "other_eval.jsonl"
    other_eval.write_text(TOY_DATA.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="selection-lock"):
        train_and_evaluate(
            cfg=final_cfg,
            train_path=TOY_DATA,
            eval_path=other_eval,
            run_id="bad_final_no_lock",
            out_root=tmp_path,
            selection_lock_path=None,
        )


def test_q10_q11_toy_separable_checkpoint_reload_and_immutability(tmp_path: Path):
    """
    Q10 & Q11:
    - Toy separable 4-marker dataset reaches >= 98% train accuracy within <= 2000 updates.
    - Checkpoint save/reload produces identical logits within 1e-6.
    - Batch inference (batch_size=4) matches single-sample (batch_size=1) predictions/logits.
    - Repeated evaluate/predict calls do not alter weights or vocab checksums.
    - Existing run_id cannot be overwritten.
    """
    cfg = load_config(DEBUG_CFG)
    res = train_and_evaluate(
        cfg=cfg,
        train_path=TOY_DATA,
        eval_path=TOY_DATA,
        run_id="toy_debug_run1",
        out_root=tmp_path,
        filter_splits=True,
    )

    assert res["metrics"]["accuracy"] >= 0.98
    assert res["provenance"]["updates"] <= 2000

    run_dir = Path(res["run_dir"])
    ckpt_path = run_dir / "checkpoint.pt"
    assert (run_dir / "resolved_config.json").exists()
    assert (run_dir / "provenance.json").exists()
    assert (run_dir / "train_log.jsonl").exists()
    assert (run_dir / "predictions.csv").exists()
    assert (run_dir / "metrics.json").exists()

    # Non-overwrite guard
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        train_and_evaluate(
            cfg=cfg,
            train_path=TOY_DATA,
            eval_path=TOY_DATA,
            run_id="toy_debug_run1",
            out_root=tmp_path,
            filter_splits=True,
        )

    # Reload checkpoint & compare batch_size=1 vs batch_size=4 + repeated immutability (Q11)
    model, vocab, meta = load_checkpoint(ckpt_path)
    records = load_jsonl_records(TOY_DATA)

    w_before = _weights_checksum(model)
    v_before = vocab.checksum

    rows_bs1, logits_bs1 = predict_records(
        model,
        records,
        vocab,
        word_ngrams=cfg.word_ngrams,
        bucket=cfg.bucket,
        run_id="toy_bs1",
        batch_size=1,
    )
    rows_bs4, logits_bs4 = predict_records(
        model,
        records,
        vocab,
        word_ngrams=cfg.word_ngrams,
        bucket=cfg.bucket,
        run_id="toy_bs4",
        batch_size=4,
    )

    torch.testing.assert_close(logits_bs1, logits_bs4, rtol=1e-6, atol=1e-6)
    assert [r["y_pred"] for r in rows_bs1] == [r["y_pred"] for r in rows_bs4]
    assert [r["sample_id"] for r in rows_bs1] == [r["sample_id"] for r in rows_bs4]

    # Q11: weights & vocab checksums strictly unchanged after multiple inference calls
    assert _weights_checksum(model) == w_before
    assert vocab.checksum == v_before

    # Q10 strict pre-save vs post-reload logits & weights verification
    pre_model = MiniFastText(num_features=vocab.nwords, dim=cfg.dim, num_classes=cfg.num_classes)
    with torch.no_grad():
        pre_model.embedding.weight.uniform_(-0.2, 0.2)
        pre_model.fc.weight.uniform_(-0.3, 0.3)
    _, pre_logits = predict_records(
        pre_model, records, vocab, word_ngrams=cfg.word_ngrams, bucket=cfg.bucket, run_id="pre", batch_size=4
    )
    pre_w = _weights_checksum(pre_model)
    test_ckpt = tmp_path / "strict_reload.pt"
    save_checkpoint(test_ckpt, pre_model, vocab, cfg.word_ngrams, cfg.bucket, provenance={})

    post_model, post_vocab, _ = load_checkpoint(test_ckpt)
    _, post_logits = predict_records(
        post_model, records, post_vocab, word_ngrams=cfg.word_ngrams, bucket=cfg.bucket, run_id="post", batch_size=4
    )
    assert _weights_checksum(post_model) == pre_w
    torch.testing.assert_close(post_logits, pre_logits, rtol=1e-6, atol=1e-6)

    # F03 negative test: scaling output weights by 2x preserves argmax/accuracy,
    # so reload check MUST catch logits & parameter mismatch.
    mutated_ckpt = tmp_path / "mutated_reload.pt"
    payload = torch.load(test_ckpt, map_location="cpu", weights_only=False)
    payload["model_state_dict"]["fc.weight"] = payload["model_state_dict"]["fc.weight"] * 2.0
    torch.save(payload, mutated_ckpt)
    mut_model, mut_vocab, _ = load_checkpoint(mutated_ckpt)
    mut_rows, mut_logits = predict_records(
        mut_model, records, mut_vocab, word_ngrams=cfg.word_ngrams, bucket=cfg.bucket, run_id="mut", batch_size=4
    )
    _, pre_rows_logits = predict_records(
        pre_model, records, vocab, word_ngrams=cfg.word_ngrams, bucket=cfg.bucket, run_id="pre2", batch_size=4
    )
    assert _weights_checksum(mut_model) != pre_w
    assert not torch.allclose(mut_logits, pre_rows_logits, rtol=1e-6, atol=1e-6)

    # Provenance completeness check (F05)
    prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    for k in (
        "train_file_sha256",
        "eval_file_sha256",
        "train_source_fingerprint",
        "eval_source_fingerprint",
        "dependency_lock_sha256",
        "feature_version",
        "python_version",
        "dependencies",
    ):
        assert k in prov and prov[k] is not None
    assert set(prov["dependencies"].keys()) == {"torch", "numpy", "scikit-learn"}
