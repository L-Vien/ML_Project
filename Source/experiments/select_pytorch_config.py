# -*- coding: utf-8 -*-
"""
Deterministic selection lock generator and validator for PyTorch tuning.
Validates all expected tuning candidates from outputs/pytorch_runs.csv against
configs/pytorch_tuning.json, recomputes validation metrics from eval_predictions.jsonl,
applies the validation selection rule, writes pytorch_tuning_summary.{csv,json} and
pytorch_tuning_report.txt, and atomically writes configs/pytorch_selection.json.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from evaluation.evaluate import evaluate_files
from experiments.run_grid import (
    _read_registry,
    compute_run_identity,
    expand_grid_jobs,
    verify_complete_run_for_reuse,
)
from minifasttext.config import TrainConfig
from minifasttext.fingerprint import sha256_file


def select_best_candidate(candidates: list[dict[str, Any]], tol: float = 1e-12) -> dict[str, Any]:
    """
    validation selection rule:
      1. Higher validation correct_count (exact int)
      2. Higher validation macro_f1 (if |a - b| > 1e-12)
      3. Smaller lr
    """
    if not candidates:
        raise ValueError("Cannot select best candidate from empty list")

    def _is_better(a: dict[str, Any], b: dict[str, Any]) -> bool:
        ca, cb = int(a["correct_count"]), int(b["correct_count"])
        if ca != cb:
            return ca > cb
        fa, fb = float(a["macro_f1"]), float(b["macro_f1"])
        if abs(fa - fb) > tol:
            return fa > fb
        return float(a["lr"]) < float(b["lr"])

    best = candidates[0]
    for cand in candidates[1:]:
        if _is_better(cand, best):
            best = cand
    return best


def _canonical_lock_core(lock_payload: dict[str, Any]) -> dict[str, Any]:
    """Return lock payload without volatile timestamps for idempotency check."""
    core = dict(lock_payload)
    core.pop("created_at", None)
    return core


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".lock_tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def lock_selection(
    registry_path: Path,
    grid_path: Path,
    out_lock_path: Path,
    summary_dir: Path = Path("outputs/summary"),
    root: Path = Path("."),
) -> dict[str, Any]:
    if not registry_path.exists():
        raise FileNotFoundError(f"Registry not found: {registry_path}")
    if not grid_path.exists():
        raise FileNotFoundError(f"Grid config not found: {grid_path}")

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    if str(grid.get("stage")) != "tuning":
        raise ValueError(f"Selection lock requires stage=='tuning', got {grid.get('stage')!r}")

    suite_id = str(grid["suite_id"])
    manifest_path = Path(grid["data_manifest"])
    eval_path = Path(grid["eval_path"])
    eval_split = str(grid["eval_split"])
    manifest_sha = sha256_file(manifest_path)
    eval_sha = sha256_file(eval_path)

    jobs = expand_grid_jobs(grid, root=root)
    registry_rows = _read_registry(registry_path)

    candidates: list[dict[str, Any]] = []
    missing_or_invalid: list[str] = []

    for job in jobs:
        cfg: TrainConfig = job["config"]
        job_id = str(job["job_id"])
        t_sha = sha256_file(job["train_path"])
        e_sha = sha256_file(job["eval_path"])
        expected_identity = compute_run_identity(cfg, t_sha, e_sha, manifest_sha, root)

        matching = [
            r for r in registry_rows
            if r.get("suite_id") == suite_id and r.get("job_id") == job_id
        ]
        if not matching:
            missing_or_invalid.append(f"{job_id}: no registry entry")
            continue

        latest = matching[-1]
        ok, note = verify_complete_run_for_reuse(latest, expected_identity, job["eval_path"])
        if not ok:
            missing_or_invalid.append(f"{job_id}: {note}")
            continue

        run_dir = Path(latest["run_dir"])
        preds_path = run_dir / "predictions.csv"
        metrics_path = run_dir / "metrics.json"
        ckpt_path = run_dir / "checkpoint.pt"

        recomputed = evaluate_files(eval_path, preds_path)
        stored_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        n_samples = int(recomputed["n_samples"])
        cm = recomputed["confusion_matrix"]
        correct_count = sum(int(cm[i][i]) for i in range(len(cm)))
        if int(stored_metrics["n_samples"]) != n_samples:
            raise ValueError(
                f"{job_id}: recomputed n_samples={n_samples} != metrics.json {stored_metrics['n_samples']}"
            )
        if abs(float(recomputed["accuracy"]) - float(stored_metrics["accuracy"])) > 1e-12:
            raise ValueError(
                f"{job_id}: recomputed accuracy={recomputed['accuracy']} != metrics.json {stored_metrics['accuracy']}"
            )
        if abs(float(recomputed["macro_f1"]) - float(stored_metrics["macro_f1"])) > 1e-12:
            raise ValueError(
                f"{job_id}: recomputed macro_f1={recomputed['macro_f1']} != metrics.json {stored_metrics['macro_f1']}"
            )

        candidates.append(
            {
                "job_id": job_id,
                "run_id": latest["run_id"],
                "experiment_id": cfg.experiment_id,
                "lr": cfg.lr,
                "word_ngrams": cfg.word_ngrams,
                "bucket": cfg.bucket,
                "dim": cfg.dim,
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "seed": cfg.seed,
                "threads": cfg.threads,
                "run_identity": expected_identity,
                "config_hash": cfg.config_hash(),
                "accuracy": float(recomputed["accuracy"]),
                "macro_f1": float(recomputed["macro_f1"]),
                "correct_count": correct_count,
                "total_eval": n_samples,
                "elapsed_wall_sec": float(latest["elapsed_wall_sec"]) if latest.get("elapsed_wall_sec") else 0.0,
                "peak_rss_mb": float(latest["peak_rss_mb"]) if latest.get("peak_rss_mb") else 0.0,
                "run_dir": str(run_dir.as_posix()),
                "checkpoint_path": str(ckpt_path.as_posix()),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "predictions_sha256": sha256_file(preds_path),
                "selected": False,
            }
        )

    if missing_or_invalid:
        raise RuntimeError(
            "Cannot lock selection; missing or invalid tuning candidates:\n  - "
            + "\n  - ".join(missing_or_invalid)
        )

    selected_by_exp: dict[str, dict[str, Any]] = {}
    for exp_id in sorted(grid["experiments"].keys()):
        exp_cands = [c for c in candidates if c["experiment_id"] == exp_id]
        best = select_best_candidate(exp_cands)
        best["selected"] = True
        selected_by_exp[exp_id] = dict(best)

    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = summary_dir / "pytorch_tuning_summary.csv"
    csv_fields = [
        "job_id",
        "run_id",
        "experiment_id",
        "lr",
        "word_ngrams",
        "bucket",
        "correct_count",
        "total_eval",
        "accuracy",
        "macro_f1",
        "elapsed_wall_sec",
        "peak_rss_mb",
        "selected",
        "run_identity",
        "config_hash",
        "run_dir",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for c in candidates:
            writer.writerow({k: c[k] for k in csv_fields})

    summary_json = {
        "suite_id": suite_id,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "selection_rule": grid.get("selection_rule", {}),
        "eval_split": eval_split,
        "eval_path": str(eval_path.as_posix()),
        "eval_sha256": eval_sha,
        "total_candidates": len(candidates),
        "candidates": candidates,
        "selected": selected_by_exp,
    }
    (summary_dir / "pytorch_tuning_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "B09 Tuning & Selection Report (E06 Unigram, E07 Bigram 10M)",
        f"Generated: {summary_json['generated_at']}",
        f"Eval split: {eval_split} ({eval_path.as_posix()}, sha256={eval_sha})",
        "Selection rule: correct_count (int desc) -> macro_f1 (tol 1e-12 desc) -> lr (asc)",
        "",
        "All 8 Candidates:",
    ]
    for c in candidates:
        flag = " [SELECTED]" if c["selected"] else ""
        lines.append(
            f"  {c['job_id']} | {c['experiment_id']} lr={c['lr']}: "
            f"correct={c['correct_count']}/{c['total_eval']} "
            f"acc={c['accuracy']:.6f} macro_f1={c['macro_f1']:.6f} "
            f"wall={c['elapsed_wall_sec']:.2f}s rss={c['peak_rss_mb']:.2f}MB{flag}"
        )
    lines += ["", "Locked Winners:"]
    for exp_id, win in selected_by_exp.items():
        lines.append(
            f"  {exp_id}: lr={win['lr']} (run_id={win['run_id']}, correct={win['correct_count']}, macro_f1={win['macro_f1']:.6f})"
        )
    (summary_dir / "pytorch_tuning_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lock_payload = {
        "schema_version": "1.0",
        "state": "LOCKED",
        "scope": "pytorch_unigram_bigram",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "grid_config_path": str(grid_path.as_posix()),
        "grid_config_sha256": sha256_file(grid_path),
        "registry_path": str(registry_path.as_posix()),
        "registry_sha256": sha256_file(registry_path),
        "data_manifest": str(manifest_path.as_posix()),
        "data_manifest_sha256": manifest_sha,
        "eval_split": eval_split,
        "eval_path": str(eval_path.as_posix()),
        "eval_sha256": eval_sha,
        "selection_rule": grid.get("selection_rule", {}),
        "selected": selected_by_exp,
    }

    if out_lock_path.exists():
        existing = json.loads(out_lock_path.read_text(encoding="utf-8"))
        if _canonical_lock_core(existing) == _canonical_lock_core(lock_payload):
            return {"status": "verified unchanged", "lock_path": str(out_lock_path), "lock": existing}
        raise FileExistsError(
            f"Refusing to overwrite existing selection lock with different content: {out_lock_path}"
        )

    _atomic_write_json(out_lock_path, lock_payload)
    return {"status": "locked", "lock_path": str(out_lock_path), "lock": lock_payload}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate B09 tuning runs and lock selection")
    parser.add_argument("--registry", required=True, help="Path to outputs/pytorch_runs.csv")
    parser.add_argument("--grid", required=True, help="Path to configs/pytorch_tuning.json")
    parser.add_argument("--out", required=True, help="Path to configs/pytorch_selection.json")
    parser.add_argument("--summary-dir", default="outputs/summary", help="Summary output directory")
    args = parser.parse_args()

    res = lock_selection(
        registry_path=Path(args.registry),
        grid_path=Path(args.grid),
        out_lock_path=Path(args.out),
        summary_dir=Path(args.summary_dir),
    )
    print(json.dumps({"status": res["status"], "lock_path": res["lock_path"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
