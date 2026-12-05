# -*- coding: utf-8 -*-
"""
Training loop and CLI for MiniFastText (B05).

Implements:
- Deterministic seeding (Python/NumPy/PyTorch) and explicit CPU thread count.
- Token-based linear learning rate decay (computed before each optimizer.step).
- Strict non-overwrite run directories with resolved_config, provenance,
  checkpoint, vocab, train_log.jsonl, predictions.csv, and metrics.json.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
import torch.nn as nn

from evaluation.evaluate import evaluate_files
from minifasttext.checkpoint import FEATURE_VERSION, save_checkpoint
from minifasttext.config import TrainConfig, load_config
from minifasttext.features import encode_features
from minifasttext.fingerprint import (
    get_dependency_lock_sha256,
    get_eval_source_fingerprint,
    get_train_source_fingerprint,
)
from minifasttext.model import MiniFastText, collate_feature_bags
from minifasttext.predict import load_jsonl_records, predict_records, write_predictions_csv
from minifasttext.vocab import build_vocab, tokenize_canonical


def compute_linear_token_lr(
    initial_lr: float,
    processed_tokens: int,
    total_tokens_budget: int,
    schedule: str = "linear_tokens",
) -> float:
    """Compute lr before update: initial_lr * max(0, 1 - processed_tokens / total_tokens_budget)."""
    if schedule == "constant":
        return float(initial_lr)
    if schedule != "linear_tokens":
        raise ValueError(f"Unsupported lr_schedule: {schedule}")
    if total_tokens_budget <= 0:
        raise ValueError(f"total_tokens_budget must be > 0, got {total_tokens_budget}")
    progress = float(processed_tokens) / float(total_tokens_budget)
    return float(initial_lr) * max(0.0, 1.0 - progress)


def _set_determinism(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_state(cwd: Path) -> tuple[str | None, bool | None]:
    try:
        c = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(cwd), capture_output=True, text=True, timeout=5
        )
        if c.returncode != 0:
            return None, None
        s = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(cwd), capture_output=True, text=True, timeout=5
        )
        dirty = bool(s.stdout.strip()) if s.returncode == 0 else None
        return c.stdout.strip(), dirty
    except Exception:
        return None, None


def _validate_protocol_preflight(
    cfg: TrainConfig,
    train_path: Path,
    eval_path: Path,
    selection_lock_path: Path | None,
) -> tuple[str | None, str | None]:
    """Enforce manifest, split separation, and selection_lock rules before creating run_dir."""
    manifest_path = Path(cfg.data_manifest)
    manifest_sha = _sha256_file(manifest_path)

    if cfg.stage in {"pilot", "tuning", "final"}:
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"stage={cfg.stage!r} requires existing data_manifest: {manifest_path}"
            )
        if train_path.resolve() == eval_path.resolve():
            raise ValueError(
                f"stage={cfg.stage!r} forbids using the same file for train and eval: {train_path}"
            )

    lock_sha: str | None = None
    if cfg.stage == "final":
        if selection_lock_path is None:
            raise ValueError("stage='final' requires --selection-lock path")
        if not selection_lock_path.exists():
            raise FileNotFoundError(f"selection_lock.json not found: {selection_lock_path}")
        lock_data = json.loads(selection_lock_path.read_text(encoding="utf-8"))
        selected = lock_data.get("selected", lock_data.get("selections", lock_data))
        if not isinstance(selected, dict) or cfg.experiment_id not in selected:
            raise ValueError(
                f"selection_lock {selection_lock_path} does not contain experiment_id={cfg.experiment_id!r}"
            )
        entry = selected[cfg.experiment_id]
        if isinstance(entry, dict) and "lr" in entry:
            if float(entry["lr"]) != cfg.lr:
                raise ValueError(
                    f"Final lr={cfg.lr} does not match selection_lock lr={entry['lr']} for {cfg.experiment_id}"
                )
        lock_sha = _sha256_file(selection_lock_path)

    return manifest_sha, lock_sha


def train_and_evaluate(
    cfg: TrainConfig,
    train_path: Path,
    eval_path: Path,
    run_id: str,
    out_root: Path = Path("outputs/runs"),
    filter_splits: bool = False,
    selection_lock_path: Path | None = None,
) -> dict[str, Any]:
    """Train MiniFastText according to cfg, save all artifacts, and evaluate on eval_path."""
    run_dir = out_root / run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing run directory: {run_dir}. Use a new run_id."
        )

    manifest_sha, lock_sha = _validate_protocol_preflight(
        cfg=cfg,
        train_path=train_path,
        eval_path=eval_path,
        selection_lock_path=selection_lock_path,
    )

    enforce_splits = filter_splits or (cfg.stage in {"pilot", "tuning", "final"})
    train_records = load_jsonl_records(
        train_path, expected_split=cfg.train_split if enforce_splits else None
    )
    eval_records = load_jsonl_records(
        eval_path, expected_split=cfg.eval_split if enforce_splits else None
    )

    if cfg.stage in {"pilot", "tuning", "final"}:
        train_ids = {str(r["sample_id"]) for r in train_records}
        eval_ids = {str(r["sample_id"]) for r in eval_records}
        overlap = sorted(train_ids & eval_ids)
        if overlap:
            raise ValueError(
                f"Data leakage detected: {len(overlap)} overlapping sample_id(s) between train and eval (first 5: {overlap[:5]})"
            )

    run_dir.mkdir(parents=True, exist_ok=False)
    _set_determinism(cfg.seed, cfg.threads)

    t_feat_start = time.perf_counter()
    vocab = build_vocab(
        (str(r["text"]) for r in train_records),
        min_count=cfg.min_count,
    )
    train_bags = [
        encode_features(str(r["text"]), vocab, word_ngrams=cfg.word_ngrams, bucket=cfg.bucket)
        for r in train_records
    ]
    train_labels = [int(r["label"]) for r in train_records]
    train_raw_tokens = [len(tokenize_canonical(str(r["text"]))) for r in train_records]
    feature_extraction_sec = time.perf_counter() - t_feat_start

    total_tokens_budget = sum(train_raw_tokens) * cfg.epochs
    num_features = vocab.nwords + (cfg.bucket if cfg.word_ngrams > 1 else 0)

    model = MiniFastText(
        num_features=num_features,
        dim=cfg.dim,
        num_classes=cfg.num_classes,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )

    processed_tokens = 0
    updates = 0
    initial_lr = cfg.lr
    current_lr = cfg.lr
    train_log_path = run_dir / "train_log.jsonl"

    indices = list(range(len(train_records)))
    rng = random.Random(cfg.seed)

    t_train_start = time.perf_counter()
    model.train()
    stop_early = False

    with train_log_path.open("w", encoding="utf-8") as log_f:
        for epoch in range(1, cfg.epochs + 1):
            if cfg.shuffle:
                rng.shuffle(indices)

            epoch_loss_sum = 0.0
            epoch_samples = 0
            t_ep_start = time.perf_counter()

            for start in range(0, len(indices), cfg.batch_size):
                batch_idx = indices[start : start + cfg.batch_size]
                batch_bags = [train_bags[i] for i in batch_idx]
                batch_targets = torch.tensor([train_labels[i] for i in batch_idx], dtype=torch.long)
                batch_tokens = sum(train_raw_tokens[i] for i in batch_idx)

                flat_ids, offsets = collate_feature_bags(batch_bags)
                optimizer.zero_grad()
                logits = model(flat_ids, offsets)
                loss = criterion(logits, batch_targets)

                if not math.isfinite(float(loss.item())):
                    raise FloatingPointError(
                        f"Non-finite loss={loss.item()} at epoch={epoch}, update={updates}"
                    )

                loss.backward()

                current_lr = compute_linear_token_lr(
                    initial_lr=initial_lr,
                    processed_tokens=processed_tokens,
                    total_tokens_budget=total_tokens_budget,
                    schedule=cfg.lr_schedule,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                optimizer.step()

                processed_tokens += batch_tokens
                updates += 1
                epoch_loss_sum += float(loss.item()) * len(batch_idx)
                epoch_samples += len(batch_idx)

                if cfg.max_updates is not None and updates >= cfg.max_updates:
                    stop_early = True
                    break

            epoch_sec = time.perf_counter() - t_ep_start
            log_entry = {
                "epoch": epoch,
                "mean_loss": epoch_loss_sum / max(1, epoch_samples),
                "updates": updates,
                "processed_tokens": processed_tokens,
                "current_lr": current_lr,
                "epoch_sec": epoch_sec,
            }
            log_f.write(json.dumps(log_entry) + "\n")
            if stop_early:
                break

    train_sec = time.perf_counter() - t_train_start

    # Save resolved config, vocab, checkpoint
    resolved_cfg_path = run_dir / "resolved_config.json"
    resolved_cfg_path.write_text(
        json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    vocab.save(run_dir / "vocab.json")

    cwd_root = Path.cwd()
    code_commit, dirty_state = _git_state(cwd_root)
    label_map_sha = _sha256_file(cwd_root / "data" / "processed" / "label_map.json")
    provenance = {
        "run_id": run_id,
        "experiment_id": cfg.experiment_id,
        "stage": cfg.stage,
        "seed": cfg.seed,
        "threads": cfg.threads,
        "config_hash": cfg.config_hash(),
        "data_manifest": cfg.data_manifest,
        "data_manifest_sha256": manifest_sha,
        "label_map_sha256": label_map_sha,
        "feature_version": FEATURE_VERSION,
        "train_file": str(train_path),
        "train_file_sha256": _sha256_file(train_path),
        "eval_file": str(eval_path),
        "eval_file_sha256": _sha256_file(eval_path),
        "selection_lock_sha256": lock_sha,
        "train_source_fingerprint": get_train_source_fingerprint(cwd_root),
        "eval_source_fingerprint": get_eval_source_fingerprint(cwd_root),
        "dependency_lock_sha256": get_dependency_lock_sha256(cwd_root),
        "code_commit": code_commit,
        "dirty_state": dirty_state,
        "python_version": sys.version,
        "dependencies": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "vocab_checksum": vocab.checksum,
        "nwords": vocab.nwords,
        "num_features": num_features,
        "token_count_mode": "raw_tokens_including_eos",
        "processed_tokens": processed_tokens,
        "total_tokens_budget": total_tokens_budget,
        "updates": updates,
        "initial_lr": initial_lr,
        "final_lr": current_lr,
        "feature_extraction_sec": feature_extraction_sec,
        "train_sec": train_sec,
        "completed_at": datetime.datetime.now().astimezone().isoformat(),
    }

    ckpt_path = run_dir / "checkpoint.pt"
    t_save_start = time.perf_counter()
    save_checkpoint(
        path=ckpt_path,
        model=model,
        vocab=vocab,
        word_ngrams=cfg.word_ngrams,
        bucket=cfg.bucket,
        provenance=provenance,
    )
    save_sec = time.perf_counter() - t_save_start
    provenance["save_sec"] = save_sec
    provenance["checkpoint_size_bytes"] = ckpt_path.stat().st_size

    # Inference on eval_path
    t_inf_start = time.perf_counter()
    pred_rows, _ = predict_records(
        model=model,
        records=eval_records,
        vocab=vocab,
        word_ngrams=cfg.word_ngrams,
        bucket=cfg.bucket,
        run_id=run_id,
        batch_size=max(1, cfg.batch_size),
    )
    inference_sec = time.perf_counter() - t_inf_start
    provenance["inference_sec"] = inference_sec

    pred_csv_path = run_dir / "predictions.csv"
    write_predictions_csv(pred_csv_path, pred_rows)

    (run_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    metrics = evaluate_files(
        gold_path=eval_path,
        pred_path=pred_csv_path,
        expected_split=cfg.eval_split if filter_splits else None,
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "provenance": provenance,
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MiniFastText Train CLI (B05)")
    parser.add_argument("--config", required=True, help="Path to JSON config")
    parser.add_argument("--train", required=True, help="Path to training JSONL")
    parser.add_argument("--eval", required=True, help="Path to eval JSONL")
    parser.add_argument("--run-id", required=True, help="Unique run ID")
    parser.add_argument("--out-root", default="outputs/runs", help="Root dir for run outputs")
    parser.add_argument("--filter-splits", action="store_true", help="Filter JSONL by split name")
    parser.add_argument("--selection-lock", default=None, help="Path to selection_lock.json (required for stage=final)")
    args = parser.parse_args(argv)

    cfg = load_config(Path(args.config))
    res = train_and_evaluate(
        cfg=cfg,
        train_path=Path(args.train),
        eval_path=Path(args.eval),
        run_id=args.run_id,
        out_root=Path(args.out_root),
        filter_splits=args.filter_splits,
        selection_lock_path=Path(args.selection_lock) if args.selection_lock else None,
    )
    print(json.dumps(res["metrics"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
