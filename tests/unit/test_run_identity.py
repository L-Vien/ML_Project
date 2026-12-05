# -*- coding: utf-8 -*-
"""
Unit tests for run identity, verified resume, resource budget, and pilot subsets
(QA05, QA06, QA08, QA09).
"""
from __future__ import annotations

import json
from pathlib import Path

from experiments.resource_monitor import compute_rss_budget_bytes, run_monitored_subprocess
from experiments.run_grid import compute_run_identity, verify_complete_run_for_reuse
from experiments.subsets import build_pilot_subsets, verify_pilot_subset_membership
from minifasttext.config import TrainConfig


def _make_cfg(**overrides) -> TrainConfig:
    base = dict(
        schema_version="1.0",
        stage="pilot",
        experiment_id="E06_pilot_small",
        data_manifest="data/processed/data_manifest.json",
        train_split="train_fit",
        eval_split="validation",
        dim=10,
        lr=0.1,
        epochs=1,
        word_ngrams=1,
        bucket=0,
        min_count=1,
        batch_size=1,
        seed=42,
        threads=1,
        optimizer="SGD",
        weight_decay=0.0,
        momentum=0.0,
        character_subwords=False,
        shuffle=False,
        lr_schedule="linear_tokens",
        max_updates=None,
        num_classes=4,
    )
    base.update(overrides)
    return TrainConfig(**base)


def test_run_identity_sensitivity_qa05():
    root = Path(".")
    cfg = _make_cfg()
    id0 = compute_run_identity(cfg, "t1", "e1", "m1", root)
    id_same = compute_run_identity(_make_cfg(), "t1", "e1", "m1", root)
    assert id0 == id_same

    assert compute_run_identity(_make_cfg(lr=0.25), "t1", "e1", "m1", root) != id0
    assert compute_run_identity(_make_cfg(seed=7), "t1", "e1", "m1", root) != id0
    assert compute_run_identity(cfg, "t2", "e1", "m1", root) != id0
    assert compute_run_identity(cfg, "t1", "e2", "m1", root) != id0
    assert compute_run_identity(cfg, "t1", "e1", "m2", root) != id0


def test_verified_resume_checks_artifacts_qa06(tmp_path: Path, monkeypatch):
    import experiments.run_grid as rg

    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        '{"sample_id":"a","label":0,"split":"validation","text":"x"}\n'
        '{"sample_id":"b","label":1,"split":"validation","text":"y"}\n',
        encoding="utf-8",
    )

    run_dir = tmp_path / "run_ok"
    run_dir.mkdir()
    (run_dir / "resolved_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "checkpoint.pt").write_bytes(b"ckpt")
    (run_dir / "provenance.json").write_text("{}", encoding="utf-8")
    (run_dir / "metrics.json").write_text('{"accuracy": 0.5, "macro_f1": 0.5}', encoding="utf-8")
    (run_dir / "predictions.csv").write_text("sample_id,pred_label\na,0\nb,0\n", encoding="utf-8")

    monkeypatch.setattr(rg, "load_checkpoint", lambda p: (None, None, {}))
    monkeypatch.setattr(rg, "evaluate_files", lambda g, p: {"accuracy": 0.5, "macro_f1": 0.5})

    row = {"status": "COMPLETE", "run_identity": "abc123", "run_dir": str(run_dir)}
    ok, _ = verify_complete_run_for_reuse(row, "abc123", eval_path)
    assert ok is True

    # Identity mismatch
    ok, _ = verify_complete_run_for_reuse(row, "different", eval_path)
    assert ok is False

    # Recomputed metric mismatch
    monkeypatch.setattr(rg, "evaluate_files", lambda g, p: {"accuracy": 1.0, "macro_f1": 1.0})
    ok, _ = verify_complete_run_for_reuse(row, "abc123", eval_path)
    assert ok is False


def test_rss_budget_and_insufficient_ram_qa08(tmp_path: Path):
    gb = 1024**3
    assert compute_rss_budget_bytes(8 * gb, 6 * gb) == min(int(0.70 * 8 * gb), 5 * gb)
    res = run_monitored_subprocess(
        ["python3", "-c", "print(1)"],
        cwd=tmp_path,
        run_dir=tmp_path / "r_oom",
        timeout_sec=10.0,
        min_required_ram_bytes=1024 * gb,  # impossibly large
    )
    assert res["status"] == "FAILED_RESOURCE"
    assert (tmp_path / "r_oom" / "resource.json").exists()


def test_pilot_subsets_stratified_and_nested_qa09(tmp_path: Path, monkeypatch):
    import experiments.subsets as sub

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    train_src = proc_dir / "train_fit.jsonl"
    val_src = proc_dir / "validation.jsonl"
    with train_src.open("w", encoding="utf-8") as f:
        for i in range(40):
            f.write(json.dumps({"sample_id": f"tr_{i}", "label": i % 4, "split": "train_fit", "text": "a b"}) + "\n")
    with val_src.open("w", encoding="utf-8") as f:
        for i in range(20):
            f.write(json.dumps({"sample_id": f"va_{i}", "label": i % 4, "split": "validation", "text": "a b"}) + "\n")

    monkeypatch.setattr(
        sub,
        "SUBSET_SPECS",
        {
            "pilot_train_small": {"parent": "train_fit", "per_class": 2, "total": 8},
            "pilot_val_small": {"parent": "validation", "per_class": 1, "total": 4},
            "pilot_train_scale": {"parent": "train_fit", "per_class": 4, "total": 16},
            "pilot_val_scale": {"parent": "validation", "per_class": 2, "total": 8},
        },
    )

    out_dir = tmp_path / "pilots"
    manifest = build_pilot_subsets(processed_dir=proc_dir, out_dir=out_dir, subset_seed=42)
    assert manifest["subset_seed"] == 42
    assert verify_pilot_subset_membership(out_dir / "pilot_train_small.jsonl", train_src, "train_fit")["rows"] == 8
    assert verify_pilot_subset_membership(out_dir / "pilot_train_scale.jsonl", train_src, "train_fit")["rows"] == 16
    assert verify_pilot_subset_membership(out_dir / "pilot_val_small.jsonl", val_src, "validation")["rows"] == 4
    assert verify_pilot_subset_membership(out_dir / "pilot_val_scale.jsonl", val_src, "validation")["rows"] == 8
    # Small must be a strict subset of scale
    assert verify_pilot_subset_membership(out_dir / "pilot_train_small.jsonl", out_dir / "pilot_train_scale.jsonl", "train_fit")["rows"] == 8
