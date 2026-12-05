# -*- coding: utf-8 -*-
"""
Integration tests for B09 tuning grid (8 candidates) and selection lock.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path


def test_b09_tuning_and_selection_lock():
    reg_path = Path(os.environ.get("FASTTEXT_QA_REGISTRY", "outputs/run_registry_b.csv"))
    lock_path = Path(os.environ.get("FASTTEXT_QA_SELECTION_LOCK", "configs/selection_lock.json"))
    summary_path = Path("outputs/summary/b09_tuning_summary.json")

    assert reg_path.exists(), f"Missing registry: {reg_path}"
    assert lock_path.exists(), f"Missing selection lock: {lock_path}"
    assert summary_path.exists(), f"Missing tuning summary: {summary_path}"
    assert Path("outputs/summary/b09_tuning_summary.csv").exists()
    assert Path("outputs/summary/b09_report.txt").exists()

    with reg_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    tune_rows = [r for r in rows if r.get("suite_id") == "b09_tuning"]
    latest_by_job = {r["job_id"]: r for r in tune_rows}
    expected_jobs = [
        f"{exp}_lr{str(lr).replace('.', 'p')}"
        for exp in ["E06", "E07"]
        for lr in [0.05, 0.1, 0.25, 0.5]
    ]
    for jid in expected_jobs:
        assert jid in latest_by_job, f"Missing tuning job {jid}"
        assert latest_by_job[jid]["status"] == "COMPLETE", f"{jid} not COMPLETE"

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["state"] == "LOCKED"
    assert lock["scope"] == "part_b_E06_E07"
    assert lock["eval_split"] == "validation"
    assert set(lock["selected"].keys()) == {"E06", "E07"}
    for exp_id in ["E06", "E07"]:
        win = lock["selected"][exp_id]
        assert win["experiment_id"] == exp_id
        assert int(win["total_eval"]) == 12000
        assert Path(win["checkpoint_path"]).exists()
        assert win["checkpoint_path"].endswith("checkpoint.pt")
