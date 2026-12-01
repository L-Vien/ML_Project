# -*- coding: utf-8 -*-
"""
Unit tests for evaluation.evaluate (Q01 & Q02).
Covers golden hand-calculated metrics, CSV shuffle invariance, and strict
rejection of malformed / mismatched / leaked prediction CSVs.
"""
from __future__ import annotations

import csv
import random
import subprocess
import sys
from pathlib import Path

import pytest

from evaluation.evaluate import EvaluationValidationError, evaluate_files, main

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GOLD_20 = FIXTURES / "gold.jsonl"
PRED_20 = FIXTURES / "pred_valid.csv"
GOLD_4 = FIXTURES / "gold_4sample.jsonl"
PRED_4 = FIXTURES / "pred_4sample.csv"


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def _write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_q02_golden_4sample_hand_calculated():
    """Q02: gold=[0,1,2,3], pred=[0,1,1,3] -> acc=0.75, macro_f1=2/3, cm_sum=4."""
    m = evaluate_files(GOLD_4, PRED_4)
    assert m["run_id"] == "golden_4"
    assert m["n_samples"] == 4
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["accuracy_pct"] == pytest.approx(75.0)
    assert m["per_class_f1"]["0"] == pytest.approx(1.0)
    assert m["per_class_f1"]["1"] == pytest.approx(2.0 / 3.0)
    assert m["per_class_f1"]["2"] == pytest.approx(0.0)
    assert m["per_class_f1"]["3"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(2.0 / 3.0)

    cm = m["confusion_matrix"]
    assert sum(sum(row) for row in cm) == 4
    # Row = gold 2, Col = predicted 1
    assert cm[2][1] == 1
    assert cm[0][0] == 1
    assert cm[1][1] == 1
    assert cm[3][3] == 1


def test_q01_shuffle_csv_preserves_metrics(tmp_path: Path):
    """Q01: Shuffling CSV row order must not change any computed metric."""
    fields, rows = _read_csv_rows(PRED_4)
    shuffled = list(rows)
    random.Random(123).shuffle(shuffled)
    # Ensure order actually changed
    assert [r["sample_id"] for r in shuffled] != [r["sample_id"] for r in rows]

    shuffled_csv = tmp_path / "pred_shuffled.csv"
    _write_csv_rows(shuffled_csv, fields, shuffled)

    m_orig = evaluate_files(GOLD_4, PRED_4)
    m_shuf = evaluate_files(GOLD_4, shuffled_csv)

    assert m_shuf["accuracy"] == pytest.approx(m_orig["accuracy"])
    assert m_shuf["macro_f1"] == pytest.approx(m_orig["macro_f1"])
    assert m_shuf["per_class_f1"] == pytest.approx(m_orig["per_class_f1"])
    assert m_shuf["confusion_matrix"] == m_orig["confusion_matrix"]


def test_fixture_20_samples_end_to_end(tmp_path: Path):
    """20-sample fixture (18/20 correct) runs cleanly via CLI and writes metrics.json."""
    out_dir = tmp_path / "eval_out"
    rc = main(["--gold", str(GOLD_20), "--pred", str(PRED_20), "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "metrics.json").exists()

    m = evaluate_files(GOLD_20, PRED_20, expected_split="test")
    assert m["n_samples"] == 20
    assert m["accuracy"] == pytest.approx(0.9)


def test_q01_reject_missing_id(tmp_path: Path):
    fields, rows = _read_csv_rows(PRED_4)
    bad = tmp_path / "missing_id.csv"
    _write_csv_rows(bad, fields, rows[:-1])
    with pytest.raises(EvaluationValidationError, match="Missing"):
        evaluate_files(GOLD_4, bad)


def test_q01_reject_extra_id(tmp_path: Path):
    fields, rows = _read_csv_rows(PRED_4)
    extra = dict(rows[0])
    extra["sample_id"] = "g_extra"
    bad = tmp_path / "extra_id.csv"
    _write_csv_rows(bad, fields, rows + [extra])
    with pytest.raises(EvaluationValidationError, match="extra"):
        evaluate_files(GOLD_4, bad)


def test_q01_reject_duplicate_id(tmp_path: Path):
    fields, rows = _read_csv_rows(PRED_4)
    bad = tmp_path / "dup_id.csv"
    _write_csv_rows(bad, fields, [rows[0], rows[0], rows[2], rows[3]])
    with pytest.raises(EvaluationValidationError, match="Duplicate"):
        evaluate_files(GOLD_4, bad)


def test_q01_reject_y_true_mismatch(tmp_path: Path):
    fields, rows = _read_csv_rows(PRED_4)
    rows[0]["y_true"] = "3"
    bad = tmp_path / "y_true_mismatch.csv"
    _write_csv_rows(bad, fields, rows)
    with pytest.raises(EvaluationValidationError, match="y_true mismatch"):
        evaluate_files(GOLD_4, bad)


def test_q01_reject_mixed_run_id(tmp_path: Path):
    fields, rows = _read_csv_rows(PRED_4)
    rows[1]["run_id"] = "other_run"
    bad = tmp_path / "mixed_run.csv"
    _write_csv_rows(bad, fields, rows)
    with pytest.raises(EvaluationValidationError, match="Mixed run_id"):
        evaluate_files(GOLD_4, bad)


def test_q01_reject_nan_probability(tmp_path: Path):
    fields, rows = _read_csv_rows(PRED_4)
    rows[2]["p0"] = "nan"
    bad = tmp_path / "nan_prob.csv"
    _write_csv_rows(bad, fields, rows)
    with pytest.raises(EvaluationValidationError, match="Non-finite"):
        evaluate_files(GOLD_4, bad)


def test_q01_reject_incomplete_probability_columns(tmp_path: Path):
    fields, rows = _read_csv_rows(PRED_4)
    partial_fields = [c for c in fields if c not in ("p2", "p3")]
    partial_rows = [{k: r[k] for k in partial_fields} for r in rows]
    bad = tmp_path / "partial_probs.csv"
    _write_csv_rows(bad, partial_fields, partial_rows)
    with pytest.raises(EvaluationValidationError, match="Incomplete probability"):
        evaluate_files(GOLD_4, bad)


def test_q01_reject_out_of_domain_label(tmp_path: Path):
    fields, rows = _read_csv_rows(PRED_4)
    rows[0]["y_pred"] = "4"
    bad = tmp_path / "bad_label.csv"
    _write_csv_rows(bad, fields, rows)
    with pytest.raises(EvaluationValidationError, match="Out-of-domain"):
        evaluate_files(GOLD_4, bad)


def test_q01_cli_returns_nonzero_on_invalid_csv(tmp_path: Path):
    """CLI must exit with non-zero code on invalid prediction CSV."""
    fields, rows = _read_csv_rows(PRED_4)
    bad = tmp_path / "cli_bad.csv"
    _write_csv_rows(bad, fields, rows[:-1])

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.evaluate",
            "--gold",
            str(GOLD_4),
            "--pred",
            str(bad),
            "--out",
            str(tmp_path / "cli_out"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "EVALUATION VALIDATION ERROR" in proc.stderr
