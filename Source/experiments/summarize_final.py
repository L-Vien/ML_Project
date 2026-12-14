# -*- coding: utf-8 -*-
"""
B10 Final 3-seed summary generator and protocol validator.
Reads outputs/pytorch_runs.csv, configs/pytorch_final.json, and configs/pytorch_selection.json,
recomputes test metrics from predictions.csv, computes mean and sample std (ddof=1),
and writes outputs/summary/pytorch_final_summary.{json,csv} and pytorch_final_report.txt.
"""
from __future__ import annotations

import argparse
import datetime
import csv
import json
import math
import statistics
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


def _sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(var)


def summarize_final(
    registry_path: Path,
    grid_path: Path,
    lock_path: Path,
    summary_dir: Path = Path("outputs/summary"),
    root: Path = Path("."),
) -> dict[str, Any]:
    if not registry_path.exists():
        raise FileNotFoundError(f"Registry not found: {registry_path}")
    if not grid_path.exists():
        raise FileNotFoundError(f"Final grid config not found: {grid_path}")
    if not lock_path.exists():
        raise FileNotFoundError(f"Selection lock not found: {lock_path}")

    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    if str(grid.get("stage")) != "final":
        raise ValueError(f"Expected stage=='final', got {grid.get('stage')!r}")

    suite_id = str(grid["suite_id"])
    manifest_path = Path(grid["data_manifest"])
    eval_path = Path(grid["eval_path"])
    manifest_sha = sha256_file(manifest_path)
    eval_sha = sha256_file(eval_path)

    jobs = expand_grid_jobs(grid, root=root, selection_lock_path=lock_path)
    registry_rows = _read_registry(registry_path)

    runs: list[dict[str, Any]] = []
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

        complete_rows = [r for r in matching if r.get("status") == "COMPLETE"]
        if len(complete_rows) > 1:
            missing_or_invalid.append(f"{job_id}: duplicate COMPLETE entries ({len(complete_rows)})")
            continue

        latest = matching[-1]
        ok, note = verify_complete_run_for_reuse(latest, expected_identity, job["eval_path"])
        if not ok:
            missing_or_invalid.append(f"{job_id}: {note}")
            continue

        run_dir = Path(latest["run_dir"])
        preds_path = run_dir / "predictions.csv"
        metrics_path = run_dir / "metrics.json"
        recomputed = evaluate_files(eval_path, preds_path)
        stored_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        n_samples = int(recomputed["n_samples"])
        cm = recomputed["confusion_matrix"]
        correct_count = sum(int(cm[i][i]) for i in range(len(cm)))

        if int(stored_metrics["n_samples"]) != n_samples or n_samples != 7600:
            raise ValueError(f"{job_id}: expected 7600 test samples, got {n_samples}")

        runs.append(
            {
                "job_id": job_id,
                "run_id": latest["run_id"],
                "experiment_id": cfg.experiment_id,
                "seed": cfg.seed,
                "lr": cfg.lr,
                "word_ngrams": cfg.word_ngrams,
                "bucket": cfg.bucket,
                "correct_count": correct_count,
                "total_eval": n_samples,
                "accuracy": float(recomputed["accuracy"]),
                "accuracy_pct": float(recomputed["accuracy"]) * 100.0,
                "macro_f1": float(recomputed["macro_f1"]),
                "elapsed_wall_sec": float(latest["elapsed_wall_sec"]),
                "peak_rss_mb": float(latest["peak_rss_mb"]),
                "run_identity": expected_identity,
                "config_hash": cfg.config_hash(),
                "run_dir": str(run_dir.as_posix()),
            }
        )

    if missing_or_invalid:
        raise RuntimeError(
            "Cannot summarize final runs; missing or invalid jobs:\n  - "
            + "\n  - ".join(missing_or_invalid)
        )

    paper_ref = {"E06": 91.5, "E07": 92.5}
    aggregates: dict[str, dict[str, Any]] = {}
    for exp_id in ("E06", "E07"):
        exp_runs = [r for r in runs if r["experiment_id"] == exp_id]
        accs = [r["accuracy_pct"] for r in exp_runs]
        f1s = [r["macro_f1"] for r in exp_runs]
        walls = [r["elapsed_wall_sec"] for r in exp_runs]
        rss_vals = [r["peak_rss_mb"] for r in exp_runs]
        mean_acc = sum(accs) / len(accs)
        aggregates[exp_id] = {
            "n_seeds": len(exp_runs),
            "seeds": [r["seed"] for r in exp_runs],
            "lr": exp_runs[0]["lr"],
            "word_ngrams": exp_runs[0]["word_ngrams"],
            "bucket": exp_runs[0]["bucket"],
            "accuracy_pct_mean": mean_acc,
            "accuracy_pct_std_ddof1": _sample_std(accs),
            "macro_f1_mean": sum(f1s) / len(f1s),
            "macro_f1_std_ddof1": _sample_std(f1s),
            "wall_sec_median": statistics.median(walls),
            "wall_sec_mean": sum(walls) / len(walls),
            "peak_rss_mb_max": max(rss_vals),
            "paper_table1_pct": paper_ref[exp_id],
            "diff_vs_paper_pp": mean_acc - paper_ref[exp_id],
        }

    summary_dir.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "job_id",
        "run_id",
        "experiment_id",
        "seed",
        "lr",
        "word_ngrams",
        "bucket",
        "correct_count",
        "total_eval",
        "accuracy",
        "accuracy_pct",
        "macro_f1",
        "elapsed_wall_sec",
        "peak_rss_mb",
        "run_identity",
        "config_hash",
        "run_dir",
    ]
    with (summary_dir / "pytorch_final_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in runs:
            writer.writerow({k: r[k] for k in csv_fields})

    summary_payload = {
        "suite_id": suite_id,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "train_split": grid["train_split"],
        "eval_split": grid["eval_split"],
        "eval_path": str(eval_path.as_posix()),
        "eval_sha256": eval_sha,
        "selection_lock_path": str(lock_path.as_posix()),
        "selection_lock_sha256": sha256_file(lock_path),
        "total_runs": len(runs),
        "runs": runs,
        "aggregates": aggregates,
    }
    (summary_dir / "pytorch_final_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "B10 Final 3-Seed Evaluation Report (train_full -> test)",
        f"Generated: {summary_payload['generated_at']}",
        f"Eval split: test ({eval_path.as_posix()}, sha256={eval_sha})",
        "",
        "Per-seed Test Results (7,600 samples):",
    ]
    for r in runs:
        lines.append(
            f"  {r['job_id']} | {r['experiment_id']} seed={r['seed']} lr={r['lr']}: "
            f"correct={r['correct_count']}/{r['total_eval']} "
            f"acc={r['accuracy_pct']:.4f}% macro_f1={r['macro_f1']:.6f} "
            f"wall={r['elapsed_wall_sec']:.2f}s rss={r['peak_rss_mb']:.2f}MB"
        )
    lines += ["", "Aggregated (mean ± sample std ddof=1):"]
    for exp_id, agg in aggregates.items():
        lines.append(
            f"  {exp_id} (lr={agg['lr']}): "
            f"acc={agg['accuracy_pct_mean']:.4f}% ± {agg['accuracy_pct_std_ddof1']:.4f}% "
            f"(paper={agg['paper_table1_pct']:.1f}%, diff={agg['diff_vs_paper_pp']:+.4f} pp), "
            f"macro_f1={agg['macro_f1_mean']:.6f} ± {agg['macro_f1_std_ddof1']:.6f}, "
            f"median_wall={agg['wall_sec_median']:.2f}s, max_rss={agg['peak_rss_mb_max']:.2f}MB"
        )
    (summary_dir / "pytorch_final_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize B10 final 3-seed test runs")
    parser.add_argument("--registry", default="outputs/pytorch_runs.csv")
    parser.add_argument("--grid", default="configs/pytorch_final.json")
    parser.add_argument("--selection-lock", default="configs/pytorch_selection.json")
    parser.add_argument("--summary-dir", default="outputs/summary")
    args = parser.parse_args()

    res = summarize_final(
        registry_path=Path(args.registry),
        grid_path=Path(args.grid),
        lock_path=Path(args.selection_lock),
        summary_dir=Path(args.summary_dir),
    )
    print(json.dumps({"total_runs": res["total_runs"], "aggregates": res["aggregates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
