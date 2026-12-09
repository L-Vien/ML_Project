# -*- coding: utf-8 -*-
"""
Integration tests for B11 comparison tables, error analysis, and PNG charts (F03).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.image as mpimg


def test_b11_comparison_and_error_analysis_artifacts():
    comp_path = Path("outputs/summary/b11_comparison.json")
    comp_csv = Path("outputs/summary/b11_comparison_table.csv")
    err_path = Path("outputs/error_analysis/b11_error_analysis.json")
    ex_csv = Path("outputs/error_analysis/b11_error_examples.csv")

    for p in (
        comp_path,
        comp_csv,
        Path("outputs/summary/b11_comparison_report.txt"),
        Path("outputs/summary/b11_accuracy_comparison.png"),
        Path("outputs/summary/b11_per_class_f1.png"),
        Path("outputs/summary/b11_e09_bucket_sweep.png"),
        err_path,
        ex_csv,
        Path("outputs/error_analysis/b11_error_report.txt"),
        Path("outputs/error_analysis/b11_error_breakdown.png"),
    ):
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    aggs = comp["aggregates"]
    for exp_id in ("E01", "E02", "E03", "E04", "E06", "E07"):
        assert exp_id in aggs, f"Missing {exp_id} in b11_comparison.json"
        assert aggs[exp_id]["accuracy_pct_mean"] > 90.0

    # Verify CSV values match JSON
    with comp_csv.open("r", encoding="utf-8", newline="") as f:
        csv_rows = {r["experiment_id"]: r for r in csv.DictReader(f)}
    assert set(csv_rows.keys()) == {"E01", "E02", "E03", "E04", "E06", "E07"}
    for exp_id, row in csv_rows.items():
        assert abs(float(row["accuracy_pct_mean"]) - float(aggs[exp_id]["accuracy_pct_mean"])) < 1e-3

    # Verify paired delta, E09 bucket sweep, and manifest
    paired = comp["paired_e07_minus_e06"]
    assert len(paired["per_seed"]) == 3
    assert comp["manifest"]["inputs"]["test_sha256"] is not None
    assert comp["manifest"]["scope"]["part_a_e09_bucket_sweep"] == "COMPLETE_EXPLORATORY_1SEED"
    e09 = comp["e09_bucket_sweep"]
    assert [r["bucket"] for r in e09["rows"]] == [100000, 1000000, 5000000, 10000000]

    # Verify error analysis sums, non-trivial counts, and example CSV
    err = json.loads(err_path.read_text(encoding="utf-8"))
    assert err["total_test_samples"] == 7600
    assert err["train_full_vocab_size"] > 100000
    for sk in ("seed_42", "seed_43", "seed_44"):
        counts = err["part_b_unigram_vs_bigram"][sk]["counts"]
        assert sum(counts.values()) == 7600
        assert counts["a_wrong_b_right"] > 0 and counts["both_wrong"] > 0

    with ex_csv.open("r", encoding="utf-8", newline="") as f:
        ex_rows = list(csv.DictReader(f))
    assert len(ex_rows) == 15
    assert "full_text" in ex_rows[0] and len(ex_rows[0]["full_text"]) > 0

    # Verify all 3 PNGs are valid non-empty images
    for png in (
        Path("outputs/summary/b11_accuracy_comparison.png"),
        Path("outputs/summary/b11_per_class_f1.png"),
        Path("outputs/summary/b11_e09_bucket_sweep.png"),
        Path("outputs/error_analysis/b11_error_breakdown.png"),
    ):
        arr = mpimg.imread(png)
        assert arr.ndim == 3 and arr.shape[0] > 100 and arr.shape[1] > 100
