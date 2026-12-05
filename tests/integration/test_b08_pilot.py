# -*- coding: utf-8 -*-
"""
Integration tests for B08 pilot execution & budget report (QA04).
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path


def test_b08_pilot_registry_and_budget_qa04():
    reg_path = Path(os.environ.get("FASTTEXT_QA_REGISTRY", "outputs/run_registry_b.csv"))
    assert reg_path.exists(), f"Missing registry: {reg_path}"

    with reg_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    pilot_rows = [r for r in rows if r.get("suite_id") == "b08_pilot"]
    latest_by_job = {}
    for r in pilot_rows:
        latest_by_job[r["job_id"]] = r

    for jid in ["P01", "P02", "P03", "P04", "P05"]:
        assert jid in latest_by_job, f"Missing pilot job {jid} in {reg_path}"
        row = latest_by_job[jid]
        assert row["status"] == "COMPLETE", f"{jid} status={row['status']} ({row.get('reason')})"
        run_dir = Path(row["run_dir"])
        for fname in ["resolved_config.json", "metrics.json", "provenance.json", "resource.json", "predictions.csv", "checkpoint.pt"]:
            assert (run_dir / fname).exists(), f"{jid} missing {fname}"

    budget_path = Path("outputs/summary/b08_budget.json")
    assert budget_path.exists(), "Missing outputs/summary/b08_budget.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    est = budget["estimates_b09_tuning"]
    assert math.isfinite(float(est["margined_1p5x_sec_est"]))
    assert isinstance(est["within_budget"], bool)
    assert Path("outputs/summary/b08_report.txt").exists()
