# -*- coding: utf-8 -*-
"""
Unit and synthetic-fixture tests for B11 compare & error analysis (F01-F05, M5).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.image as mpimg
import pytest

from evaluation.compare import compute_accuracy_diff, run_compare
from evaluation.error_analysis import _load_preds_by_id, run_error_analysis
from evaluation.evaluate import evaluate_files


def _write_fixture_suite(tmp_path: Path):
    gold_path = tmp_path / "test.jsonl"
    train_path = tmp_path / "train_full.jsonl"
    manifest_path = tmp_path / "data_manifest.json"
    manifest_path.write_text(json.dumps({"dataset": "Synthetic AG News Fixture"}), encoding="utf-8")

    # 8 samples, 2 per class
    gold_rows = [
        {"sample_id": "t0", "label": 0, "split": "test", "text": "world news alpha"},
        {"sample_id": "t1", "label": 0, "split": "test", "text": "world news oovtok"},
        {"sample_id": "t2", "label": 1, "split": "test", "text": "sports goal beta"},
        {"sample_id": "t3", "label": 1, "split": "test", "text": "sports goal gamma"},
        {"sample_id": "t4", "label": 2, "split": "test", "text": "stock market delta"},
        {"sample_id": "t5", "label": 2, "split": "test", "text": "stock market eps"},
        {"sample_id": "t6", "label": 3, "split": "test", "text": "tech chip zeta"},
        {"sample_id": "t7", "label": 3, "split": "test", "text": "tech chip eta"},
    ]
    gold_path.write_text("\n".join(json.dumps(r) for r in gold_rows) + "\n", encoding="utf-8")
    train_rows = [r for r in gold_rows if r["sample_id"] != "t1"] + [
        {"sample_id": "tr_extra", "label": 0, "split": "train_full", "text": "world news"}
    ]
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

    lock_path = tmp_path / "selection_lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "state": "LOCKED",
                "selected": {
                    "E06": {"lr": 0.1, "word_ngrams": 1, "bucket": 0},
                    "E07": {"lr": 0.25, "word_ngrams": 2, "bucket": 100},
                },
            }
        ),
        encoding="utf-8",
    )

    # Known predictions on 8 samples:
    # seed 42: E06 gets 6/8 (75.0%), E07 gets 7/8 (87.5%) -> delta = +12.5 pp
    # seed 43: E06 gets 5/8 (62.5%), E07 gets 7/8 (87.5%) -> delta = +25.0 pp
    pred_map = {
        ("E06", 42): [1, 0, 1, 1, 0, 2, 3, 3],  # t0 wrong, t4 wrong -> 6/8
        ("E07", 42): [0, 0, 1, 1, 0, 2, 3, 3],  # t4 wrong -> 7/8 (t0 E06_wrong/E07_right)
        ("E06", 43): [1, 1, 1, 1, 0, 2, 3, 3],  # 5/8
        ("E07", 43): [0, 0, 1, 1, 2, 0, 3, 3],  # 7/8
    }

    reg_path = tmp_path / "run_registry_b.csv"
    reg_rows = []
    for (exp_id, seed), preds in pred_map.items():
        rid = f"{exp_id}_seed{seed}_fix"
        rdir = tmp_path / "runs" / rid
        rdir.mkdir(parents=True)
        (rdir / "resolved_config.json").write_text(
            json.dumps(
                {
                    "stage": "final",
                    "train_split": "train_full",
                    "eval_split": "test",
                    "experiment_id": exp_id,
                    "seed": seed,
                    "lr": 0.1 if exp_id == "E06" else 0.25,
                    "word_ngrams": 1 if exp_id == "E06" else 2,
                    "bucket": 0 if exp_id == "E06" else 100,
                }
            ),
            encoding="utf-8",
        )
        (rdir / "provenance.json").write_text(json.dumps({"stage": "final"}), encoding="utf-8")
        p_csv = rdir / "predictions.csv"
        with p_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run_id", "sample_id", "y_true", "y_pred"])
            for gr, yp in zip(gold_rows, preds):
                w.writerow([rid, gr["sample_id"], gr["label"], yp])
        m = evaluate_files(gold_path, p_csv)
        (rdir / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
        reg_rows.append(
            {
                "run_id": rid,
                "suite_id": "b10_final",
                "job_id": f"{exp_id}_seed{seed}",
                "experiment_id": exp_id,
                "seed": str(seed),
                "lr": "0.1" if exp_id == "E06" else "0.25",
                "status": "COMPLETE",
                "run_dir": str(rdir),
                "elapsed_wall_sec": "10.0",
                "peak_rss_mb": "100.0",
            }
        )

    with reg_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
        w.writeheader()
        w.writerows(reg_rows)

    return gold_path, train_path, manifest_path, lock_path, reg_path


def test_hand_calculated_paper_diff_m5():
    d = compute_accuracy_diff(92.0, 92.5)
    assert abs(d["abs_pp"] - (-0.5)) < 1e-12
    assert abs(d["rel_pct"] - (-0.5 / 92.5 * 100.0)) < 1e-12
    assert abs(d["rel_pct"] - (-0.5405405405405405)) < 1e-10


def test_synthetic_fixture_compare_and_error_analysis_f03_f04(tmp_path: Path):
    gold_path, train_path, manifest_path, lock_path, reg_path = _write_fixture_suite(tmp_path)
    comp_out = tmp_path / "summary"
    err_out = tmp_path / "err"

    comp = run_compare(
        registry_path=reg_path,
        lock_path=lock_path,
        day5_summary_path=tmp_path / "missing_day5.json",
        test_path=gold_path,
        out_dir=comp_out,
        data_manifest_path=manifest_path,
        required_seeds=(42, 43),
    )
    assert abs(comp["aggregates"]["E06"]["accuracy_pct_mean"] - 68.75) < 1e-9
    assert abs(comp["aggregates"]["E07"]["accuracy_pct_mean"] - 87.5) < 1e-9
    assert abs(comp["paired_e07_minus_e06"]["mean_delta_pp"] - 18.75) < 1e-9
    # F04: when Part A is missing, report must say NEEDS_A and dataset must come from manifest
    rep_txt = (comp_out / "b11_comparison_report.txt").read_text(encoding="utf-8")
    assert "Synthetic AG News Fixture" in rep_txt
    assert "NEEDS_A" in rep_txt
    assert "HuggingFace" not in rep_txt
    # Check PNG is a valid image
    img = mpimg.imread(comp_out / "b11_accuracy_comparison.png")
    assert img.shape[0] > 50 and img.shape[1] > 50

    err = run_error_analysis(
        registry_path=reg_path,
        day5_dir=tmp_path / "no_day5",
        test_path=gold_path,
        train_full_path=train_path,
        out_dir=err_out,
        required_seeds=(42, 43),
    )
    c42 = err["part_b_unigram_vs_bigram"]["seed_42"]["counts"]
    assert c42 == {"a_wrong_b_right": 1, "a_right_b_wrong": 0, "both_wrong": 1, "both_right": 6}
    assert sum(c42.values()) == 8
    img_err = mpimg.imread(err_out / "b11_error_breakdown.png")
    assert img_err.shape[0] > 50 and img_err.shape[1] > 50


def test_negative_missing_seed_rejected_f01(tmp_path: Path):
    gold_path, _, manifest_path, lock_path, reg_path = _write_fixture_suite(tmp_path)
    # Ask for 3 seeds when fixture only has 2 -> must fail
    with pytest.raises(ValueError, match="Missing required COMPLETE final runs"):
        run_compare(
            registry_path=reg_path,
            lock_path=lock_path,
            day5_summary_path=tmp_path / "missing_day5.json",
            test_path=gold_path,
            out_dir=tmp_path / "out",
            data_manifest_path=manifest_path,
            required_seeds=(42, 43, 44),
        )


def test_negative_duplicate_id_and_bad_run_id_rejected_f02(tmp_path: Path):
    gold_by_id = {"s1": {"sample_id": "s1", "label": 0}, "s2": {"sample_id": "s2", "label": 1}}
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("run_id,sample_id,y_true,y_pred\nr1,s1,0,0\nr1,s1,0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        _load_preds_by_id(dup_csv, gold_by_id, expected_run_id="r1")

    bad_rid_csv = tmp_path / "bad_rid.csv"
    bad_rid_csv.write_text("run_id,sample_id,y_true,y_pred\nwrong,s1,0,0\nwrong,s2,1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="run_id mismatch"):
        _load_preds_by_id(bad_rid_csv, gold_by_id, expected_run_id="r1")


def test_negative_missing_train_vocab_rejected_f05(tmp_path: Path):
    gold_path, _, _, _, reg_path = _write_fixture_suite(tmp_path)
    with pytest.raises(FileNotFoundError, match="Training source for vocab/OOV analysis not found"):
        run_error_analysis(
            registry_path=reg_path,
            day5_dir=tmp_path / "no_day5",
            test_path=gold_path,
            train_full_path=tmp_path / "does_not_exist.jsonl",
            out_dir=tmp_path / "out_err",
            required_seeds=(42, 43),
        )
