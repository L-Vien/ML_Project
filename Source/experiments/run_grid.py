# -*- coding: utf-8 -*-
"""
Sequential grid runner with deterministic run identity, registry tracking,
verified resume, and B08 budget estimation (B08 / B09).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from evaluation.evaluate import evaluate_files
from experiments.resource_monitor import run_monitored_subprocess
from experiments.subsets import build_pilot_subsets, verify_pilot_subset_membership
from minifasttext.checkpoint import FEATURE_VERSION, load_checkpoint
from minifasttext.config import TrainConfig, validate_config_dict
from minifasttext.fingerprint import (
    get_dependency_lock_sha256,
    get_train_source_fingerprint,
    sha256_file,
)

REGISTRY_FIELDS = [
    "run_id",
    "suite_id",
    "job_id",
    "experiment_id",
    "stage",
    "lr",
    "word_ngrams",
    "bucket",
    "seed",
    "run_identity",
    "config_hash",
    "data_hash",
    "code_fingerprint",
    "status",
    "reason",
    "supersedes",
    "run_dir",
    "accuracy",
    "macro_f1",
    "correct_count",
    "elapsed_wall_sec",
    "peak_rss_mb",
    "updated_at",
]


def compute_run_identity(
    cfg: TrainConfig,
    train_sha256: str | None,
    eval_sha256: str | None,
    manifest_sha256: str | None,
    root: Path,
) -> str:
    payload = {
        "experiment_id": cfg.experiment_id,
        "stage": cfg.stage,
        "config_hash": cfg.config_hash(),
        "seed": cfg.seed,
        "train_sha256": train_sha256,
        "eval_sha256": eval_sha256,
        "manifest_sha256": manifest_sha256,
        "train_source_fingerprint": get_train_source_fingerprint(root),
        "feature_version": FEATURE_VERSION,
        "dependency_lock_sha256": get_dependency_lock_sha256(root),
        "python_version": sys.version.split()[0],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def expand_grid_jobs(
    grid: dict[str, Any],
    root: Path = Path("."),
    selection_lock_path: Path | None = None,
) -> list[dict[str, Any]]:
    stage = str(grid["stage"])
    fixed = dict(grid["fixed_config"])
    schema_version = str(grid["schema_version"])
    manifest_path = str(grid["data_manifest"])
    expanded: list[dict[str, Any]] = []

    if stage == "pilot":
        subsets_dir = Path(grid["pilot_subsets_dir"])
        for job in grid["jobs"]:
            train_path = subsets_dir / f"{job['train_subset']}.jsonl"
            eval_path = subsets_dir / f"{job['eval_subset']}.jsonl"
            cfg_dict = {
                "schema_version": schema_version,
                "stage": "pilot",
                "experiment_id": job["experiment_id"],
                "data_manifest": manifest_path,
                "train_split": job["train_split"],
                "eval_split": job["eval_split"],
                "word_ngrams": job["word_ngrams"],
                "bucket": job["bucket"],
                **fixed,
            }
            cfg = validate_config_dict(cfg_dict)
            expanded.append(
                {
                    "job_id": job["job_id"],
                    "train_path": train_path,
                    "eval_path": eval_path,
                    "parent_train": Path("data/processed") / f"{job['train_split']}.jsonl",
                    "parent_eval": Path("data/processed") / f"{job['eval_split']}.jsonl",
                    "config": cfg,
                }
            )
    elif stage == "tuning":
        train_path = Path(grid["train_path"])
        eval_path = Path(grid["eval_path"])
        for exp_id in ("E06", "E07"):
            exp_spec = grid["experiments"][exp_id]
            for lr in grid["lr_values"]:
                lr_tag = str(lr).replace(".", "p")
                job_id = f"{exp_id}_lr{lr_tag}"
                cfg_dict = {
                    "schema_version": schema_version,
                    "stage": "tuning",
                    "experiment_id": exp_id,
                    "data_manifest": manifest_path,
                    "train_split": grid["train_split"],
                    "eval_split": grid["eval_split"],
                    "word_ngrams": exp_spec["word_ngrams"],
                    "bucket": exp_spec["bucket"],
                    **fixed,
                    "lr": lr,
                }
                cfg = validate_config_dict(cfg_dict)
                expanded.append(
                    {
                        "job_id": job_id,
                        "train_path": train_path,
                        "eval_path": eval_path,
                        "config": cfg,
                    }
                )
    elif stage == "final":
        lock_file = selection_lock_path or (Path(grid["selection_lock"]) if grid.get("selection_lock") else None)
        if lock_file is None or not lock_file.exists():
            raise FileNotFoundError(f"stage='final' requires an existing selection_lock.json, got {lock_file}")
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
        if lock.get("state") != "LOCKED":
            raise ValueError(f"Selection lock is not LOCKED: state={lock.get('state')!r}")
        train_path = Path(grid["train_path"])
        eval_path = Path(grid["eval_path"])
        seeds = [int(s) for s in grid["seeds"]]
        for exp_id in ("E06", "E07"):
            sel = lock["selected"][exp_id]
            for seed in seeds:
                job_id = f"{exp_id}_seed{seed}"
                cfg_dict = {
                    "schema_version": schema_version,
                    "stage": "final",
                    "experiment_id": exp_id,
                    "data_manifest": manifest_path,
                    "train_split": grid["train_split"],
                    "eval_split": grid["eval_split"],
                    "word_ngrams": int(sel["word_ngrams"]),
                    "bucket": int(sel["bucket"]),
                    **fixed,
                    "lr": float(sel["lr"]),
                    "seed": seed,
                }
                cfg = validate_config_dict(cfg_dict)
                expanded.append(
                    {
                        "job_id": job_id,
                        "train_path": train_path,
                        "eval_path": eval_path,
                        "selection_lock_path": lock_file,
                        "config": cfg,
                    }
                )
    else:
        raise ValueError(f"Unsupported grid stage={stage!r}; expected 'pilot', 'tuning', or 'final'")

    return expanded


def _read_registry(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_registry(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in REGISTRY_FIELDS})
    tmp.replace(path)


def verify_complete_run_for_reuse(
    reg_row: dict[str, str],
    expected_identity: str,
    eval_path: Path,
) -> tuple[bool, str]:
    """Check whether an existing COMPLETE run can be safely reused."""
    if reg_row.get("status") != "COMPLETE":
        return False, f"status={reg_row.get('status')}"
    if reg_row.get("run_identity") != expected_identity:
        return False, "run_identity mismatch"

    run_dir = Path(reg_row.get("run_dir", ""))
    required = ["resolved_config.json", "provenance.json", "checkpoint.pt", "predictions.csv", "metrics.json"]
    for fname in required:
        if not (run_dir / fname).exists():
            return False, f"missing {fname}"

    try:
        load_checkpoint(run_dir / "checkpoint.pt")
        saved_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        recomputed = evaluate_files(eval_path, run_dir / "predictions.csv")
        if abs(float(saved_metrics["accuracy"]) - float(recomputed["accuracy"])) > 1e-12:
            return False, "recomputed accuracy mismatch"
        if abs(float(saved_metrics["macro_f1"]) - float(recomputed["macro_f1"])) > 1e-12:
            return False, "recomputed macro_f1 mismatch"
    except Exception as exc:
        return False, f"verification error: {exc}"

    return True, "verified reusable"


def _write_b08_budget(out_root: Path, registry_rows: list[dict[str, Any]], budget_seconds: int) -> None:
    by_job = {r["job_id"]: r for r in registry_rows if r.get("suite_id") == "b08_pilot" and r.get("status") == "COMPLETE"}
    p04 = by_job.get("P04")
    p05 = by_job.get("P05")
    if not p04 or not p05:
        return

    def _read_prov(row: dict[str, str]) -> dict[str, Any]:
        return json.loads((Path(row["run_dir"]) / "provenance.json").read_text(encoding="utf-8"))

    def _read_res(row: dict[str, str]) -> dict[str, Any]:
        return json.loads((Path(row["run_dir"]) / "resource.json").read_text(encoding="utf-8"))

    p04_prov, p04_res = _read_prov(p04), _read_res(p04)
    p05_prov, p05_res = _read_prov(p05), _read_res(p05)

    # Estimate 5 epochs on 108,000 train_fit + 12,000 validation from 10,000-sample 1-epoch pilots
    scale_factor = 10.8 * 5.0
    val_factor = 12000.0 / 2000.0

    e06_train_est = float(p04_prov["train_sec"]) * scale_factor
    e06_inf_est = float(p04_prov["inference_sec"]) * val_factor
    e06_fixed = float(p04_prov["feature_extraction_sec"]) + float(p04_prov["save_sec"])
    e06_one_fit = e06_train_est + e06_inf_est + e06_fixed

    e07_train_est = float(p05_prov["train_sec"]) * scale_factor
    e07_inf_est = float(p05_prov["inference_sec"]) * val_factor
    e07_fixed = float(p05_prov["feature_extraction_sec"]) + float(p05_prov["save_sec"])
    e07_one_fit = e07_train_est + e07_inf_est + e07_fixed

    raw_8_fits = 4.0 * e06_one_fit + 4.0 * e07_one_fit
    margined_8_fits = raw_8_fits * 1.5

    budget = {
        "schema_version": "1.0",
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
        "budget_seconds": budget_seconds,
        "measured_pilots": {
            job_id: {
                "accuracy": float(r["accuracy"]),
                "macro_f1": float(r["macro_f1"]),
                "elapsed_wall_sec": float(r["elapsed_wall_sec"]),
                "peak_rss_mb": float(r["peak_rss_mb"]),
            }
            for job_id, r in sorted(by_job.items())
        },
        "estimates_b09_tuning": {
            "e06_one_fit_sec_est": round(e06_one_fit, 2),
            "e07_one_fit_sec_est": round(e07_one_fit, 2),
            "raw_8_fits_sec_est": round(raw_8_fits, 2),
            "margined_1p5x_sec_est": round(margined_8_fits, 2),
            "within_budget": margined_8_fits <= budget_seconds,
            "note": "Linear extrapolation from 10,000-sample 1-epoch pilots (P04/P05); not a strict linearity guarantee.",
        },
        "operating_config_b09": {
            "batch_size": 1,
            "threads": 1,
            "e06_peak_rss_mb": p04_res.get("peak_rss_mb"),
            "e07_peak_rss_mb": p05_res.get("peak_rss_mb"),
        },
    }
    summary_dir = Path("outputs/summary")
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "b08_budget.json").write_text(
        json.dumps(budget, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "B08 Pilot & Resource Budget Report",
        f"Generated: {budget['generated_at']}",
        f"Configured budget_seconds: {budget_seconds}",
        "",
        "Measured Pilots (1 epoch, batch_size=1, threads=1, WSL2 CPU):",
    ]
    for jid, m in budget["measured_pilots"].items():
        lines.append(
            f"  {jid}: acc={m['accuracy']:.4f}, macro_f1={m['macro_f1']:.4f}, wall={m['elapsed_wall_sec']:.2f}s, peak_rss={m['peak_rss_mb']:.2f} MB"
        )
    lines += [
        "",
        "Estimated B09 Tuning Cost (8 fits on 108,000 train_fit / 12,000 validation, 5 epochs):",
        f"  E06 (unigram) est/fit: {e06_one_fit:.2f}s",
        f"  E07 (bigram 10M) est/fit: {e07_one_fit:.2f}s",
        f"  Raw 8 fits est: {raw_8_fits:.2f}s ({raw_8_fits/60:.2f} min)",
        f"  With 1.5x margin: {margined_8_fits:.2f}s ({margined_8_fits/60:.2f} min) <= {budget_seconds}s: {budget['estimates_b09_tuning']['within_budget']}",
    ]
    (summary_dir / "b08_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_grid_command(
    config_path: Path,
    mode: str,
    selection_lock_path: Path | None = None,
) -> int:
    root = Path.cwd()
    grid = json.loads(config_path.read_text(encoding="utf-8"))
    suite_id = str(grid["suite_id"])
    stage = str(grid["stage"])
    out_root = Path(grid["out_root"])
    registry_path = Path(grid["registry_path"])
    manifest_sha = sha256_file(Path(grid["data_manifest"]))
    jobs = expand_grid_jobs(grid, root=root, selection_lock_path=selection_lock_path)

    registry_rows = _read_registry(registry_path)
    plan_items: list[dict[str, Any]] = []

    for job in jobs:
        cfg: TrainConfig = job["config"]
        t_sha = sha256_file(job["train_path"])
        e_sha = sha256_file(job["eval_path"])
        identity = compute_run_identity(cfg, t_sha, e_sha, manifest_sha, root)

        # Check latest matching row in registry
        matching = [r for r in registry_rows if r.get("job_id") == job["job_id"] and r.get("suite_id") == suite_id]
        reusable = False
        reuse_note = "pending"
        reusable_run_id = None
        if matching:
            latest = matching[-1]
            reusable, reuse_note = verify_complete_run_for_reuse(latest, identity, job["eval_path"])
            if reusable:
                reusable_run_id = latest["run_id"]

        plan_items.append(
            {
                "job_id": job["job_id"],
                "experiment_id": cfg.experiment_id,
                "lr": cfg.lr,
                "word_ngrams": cfg.word_ngrams,
                "bucket": cfg.bucket,
                "run_identity": identity,
                "config_hash": cfg.config_hash(),
                "reusable": reusable,
                "reusable_run_id": reusable_run_id,
                "status_note": reuse_note,
            }
        )

    if mode == "plan":
        print(
            json.dumps(
                {
                    "suite_id": suite_id,
                    "stage": stage,
                    "total_jobs": len(plan_items),
                    "reusable_jobs": sum(1 for x in plan_items if x["reusable"]),
                    "pending_jobs": sum(1 for x in plan_items if not x["reusable"]),
                    "jobs": plan_items,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    # mode == "run"
    if stage == "pilot":
        subsets_dir = Path(grid["pilot_subsets_dir"])
        if not (subsets_dir / "pilot_manifest.json").exists():
            build_pilot_subsets(
                processed_dir=Path("data/processed"),
                out_dir=subsets_dir,
                subset_seed=int(grid.get("subset_seed", 42)),
            )
        for job in jobs:
            verify_pilot_subset_membership(job["train_path"], job["parent_train"], job["config"].train_split)
            verify_pilot_subset_membership(job["eval_path"], job["parent_eval"], job["config"].eval_split)

    code_fp = get_train_source_fingerprint(root)
    job_timeout = float(grid.get("job_timeout_sec", 7200))

    for job, pinfo in zip(jobs, plan_items):
        if pinfo["reusable"]:
            continue

        cfg = job["config"]
        identity = pinfo["run_identity"]
        ts_tag = datetime.datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
        existing_attempts = [r for r in registry_rows if r.get("job_id") == job["job_id"] and r.get("suite_id") == suite_id]
        attempt = len(existing_attempts) + 1
        supersedes = existing_attempts[-1]["run_id"] if existing_attempts else ""

        run_id = f"{job['job_id']}_{identity[:8]}_a{attempt}_{ts_tag}"
        run_dir = out_root / run_id
        tmp_cfg_path = run_dir / "grid_job_config.json"
        run_dir.mkdir(parents=True, exist_ok=False)
        tmp_cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")

        # Write RUNNING row before starting subprocess
        reg_entry: dict[str, Any] = {
            "run_id": run_id,
            "suite_id": suite_id,
            "job_id": job["job_id"],
            "experiment_id": cfg.experiment_id,
            "stage": cfg.stage,
            "lr": cfg.lr,
            "word_ngrams": cfg.word_ngrams,
            "bucket": cfg.bucket,
            "seed": cfg.seed,
            "run_identity": identity,
            "config_hash": cfg.config_hash(),
            "data_hash": f"{sha256_file(job['train_path'])}:{sha256_file(job['eval_path'])}",
            "code_fingerprint": code_fp,
            "status": "RUNNING",
            "reason": "executing",
            "supersedes": supersedes,
            "run_dir": run_dir.as_posix(),
            "accuracy": "",
            "macro_f1": "",
            "correct_count": "",
            "elapsed_wall_sec": "",
            "peak_rss_mb": "",
            "updated_at": datetime.datetime.now().astimezone().isoformat(),
        }
        registry_rows.append(reg_entry)
        _write_registry(registry_path, registry_rows)

        # Remove run_dir created only for staging config? Keep tmp_cfg outside or pass inner run_id!
        # Since train.py refuses to overwrite run_dir, run train.py into a child or pass clean run_dir:
        # Move tmp_cfg_path to out_root/.staging_<run_id>.json and remove empty run_dir before invoking train.py
        staged_cfg = out_root / f".staged_{run_id}.json"
        staged_cfg.write_text(tmp_cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
        tmp_cfg_path.unlink()
        run_dir.rmdir()

        cmd = [
            sys.executable,
            "-m",
            "minifasttext.train",
            "--config",
            str(staged_cfg),
            "--train",
            str(job["train_path"]),
            "--eval",
            str(job["eval_path"]),
            "--run-id",
            run_id,
            "--out-root",
            str(out_root),
            "--filter-splits",
        ]
        if stage == "final" and job.get("selection_lock_path") is not None:
            cmd.extend(["--selection-lock", str(job["selection_lock_path"])])
        res = run_monitored_subprocess(
            cmd=cmd,
            cwd=root,
            run_dir=run_dir,
            timeout_sec=job_timeout,
        )
        staged_cfg.unlink(missing_ok=True)

        if res["status"] == "COMPLETE":
            # Verify reload + recompute metric from predictions.csv
            try:
                load_checkpoint(run_dir / "checkpoint.pt")
                recomputed = evaluate_files(job["eval_path"], run_dir / "predictions.csv")
                acc = float(recomputed["accuracy"])
                f1 = float(recomputed["macro_f1"])
                correct_cnt = int(sum(recomputed["confusion_matrix"][i][i] for i in range(4)))
                reg_entry["status"] = "COMPLETE"
                reg_entry["reason"] = "verified_complete"
                reg_entry["accuracy"] = f"{acc:.8f}"
                reg_entry["macro_f1"] = f"{f1:.8f}"
                reg_entry["correct_count"] = str(correct_cnt)
            except Exception as exc:
                reg_entry["status"] = "FAILED"
                reg_entry["reason"] = f"post_run_verification_failed: {exc}"
        else:
            reg_entry["status"] = res["status"]
            reg_entry["reason"] = res["reason"]

        reg_entry["elapsed_wall_sec"] = str(res.get("elapsed_wall_sec", ""))
        reg_entry["peak_rss_mb"] = str(res.get("peak_rss_mb", ""))
        reg_entry["updated_at"] = datetime.datetime.now().astimezone().isoformat()
        _write_registry(registry_path, registry_rows)

        if reg_entry["status"] != "COMPLETE":
            print(json.dumps(reg_entry, indent=2, ensure_ascii=False))
            return 1

    if stage == "pilot":
        _write_b08_budget(out_root, registry_rows, int(grid.get("budget_seconds", 28800)))

    print(
        json.dumps(
            {
                "suite_id": suite_id,
                "stage": stage,
                "status": "COMPLETE",
                "total_jobs": len(jobs),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential Grid Runner (B08/B09/B10)")
    parser.add_argument("--config", required=True, help="Path to grid JSON config")
    parser.add_argument("--selection-lock", default=None, help="Path to selection_lock.json (required for stage=final)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true", help="Dry-run plan and estimates only")
    group.add_argument("--run", action="store_true", help="Execute pending grid jobs")
    args = parser.parse_args(argv)

    mode = "plan" if args.plan else "run"
    lock_p = Path(args.selection_lock) if args.selection_lock else None
    return run_grid_command(Path(args.config), mode=mode, selection_lock_path=lock_p)


if __name__ == "__main__":
    sys.exit(main())
