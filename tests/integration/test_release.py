# -*- coding: utf-8 -*-
"""
Release QA checks for B10 final 3-seed runs and selection lock integrity.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path


def test_release_final_runs_and_selection_lock():
    reg_path = Path(os.environ.get("FASTTEXT_QA_REGISTRY", "outputs/run_registry_b.csv"))
    lock_path = Path(os.environ.get("FASTTEXT_QA_SELECTION_LOCK", "configs/selection_lock.json"))
    summary_path = Path("outputs/summary/b10_final_summary.json")

    assert reg_path.exists(), f"Missing registry: {reg_path}"
    assert lock_path.exists(), f"Missing selection lock: {lock_path}"
    assert summary_path.exists(), f"Missing B10 summary: {summary_path}"
    assert Path("outputs/summary/b10_final_summary.csv").exists()
    assert Path("outputs/summary/b10_report.txt").exists()

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["state"] == "LOCKED"
    assert lock["scope"] == "part_b_E06_E07"

    with reg_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    final_rows = [r for r in rows if r.get("suite_id") == "b10_final"]
    expected_jobs = [f"{exp}_seed{s}" for exp in ("E06", "E07") for s in (42, 43, 44)]

    for jid in expected_jobs:
        matching = [r for r in final_rows if r["job_id"] == jid and r["status"] == "COMPLETE"]
        assert len(matching) == 1, f"Expected exactly 1 COMPLETE entry for {jid}, got {len(matching)}"
        row = matching[0]
        exp_id = row["experiment_id"]
        assert float(row["lr"]) == float(lock["selected"][exp_id]["lr"])
        run_dir = Path(row["run_dir"])
        for fname in ["resolved_config.json", "provenance.json", "resource.json", "predictions.csv", "metrics.json", "checkpoint.pt"]:
            assert (run_dir / fname).exists(), f"{jid} missing {fname}"
        cfg = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
        assert cfg["stage"] == "final"
        assert cfg["train_split"] == "train_full"
        assert cfg["eval_split"] == "test"
        prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
        assert prov["stage"] == "final"
        assert prov.get("selection_lock_sha256") is not None
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert int(metrics["n_samples"]) == 7600
