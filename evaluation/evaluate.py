# -*- coding: utf-8 -*-
"""
Shared evaluator for fastText AG News replication (B02).

Strictly joins gold JSONL and prediction CSV by `sample_id`, validates schema,
run_id uniqueness, label domain {0, 1, 2, 3}, y_true consistency, and finite
probability fields (p0..p3). Computes accuracy (0..1), Macro-F1, per-class F1,
and confusion matrix (rows=gold, cols=predicted).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

LABELS = [0, 1, 2, 3]
PROB_COLS = ["p0", "p1", "p2", "p3"]
REQUIRED_PRED_COLS = {"run_id", "sample_id", "y_true", "y_pred"}


class EvaluationValidationError(ValueError):
    """Raised when gold or prediction artifacts violate contract/schema rules."""


def _parse_label(raw: Any, field_name: str, sample_id: str) -> int:
    if isinstance(raw, bool):
        raise EvaluationValidationError(
            f"Invalid boolean value for {field_name} at sample_id={sample_id!r}"
        )
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise EvaluationValidationError(
                f"Empty {field_name} at sample_id={sample_id!r}"
            )
        try:
            val = int(stripped)
        except ValueError as exc:
            raise EvaluationValidationError(
                f"Non-integer {field_name}={raw!r} at sample_id={sample_id!r}"
            ) from exc
    else:
        raise EvaluationValidationError(
            f"Unsupported type for {field_name}={raw!r} at sample_id={sample_id!r}"
        )

    if val not in LABELS:
        raise EvaluationValidationError(
            f"Out-of-domain {field_name}={val} at sample_id={sample_id!r}; expected {LABELS}"
        )
    return val


def load_gold(gold_path: Path, expected_split: str | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate gold JSONL keyed by sample_id."""
    if not gold_path.exists():
        raise EvaluationValidationError(f"Gold file not found: {gold_path}")

    records: dict[str, dict[str, Any]] = {}
    with gold_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvaluationValidationError(
                    f"Malformed JSON in {gold_path} line {line_no}: {exc}"
                ) from exc

            for req in ("sample_id", "label", "split"):
                if req not in obj:
                    raise EvaluationValidationError(
                        f"Missing required field {req!r} in {gold_path} line {line_no}"
                    )

            sid = str(obj["sample_id"]).strip()
            if not sid:
                raise EvaluationValidationError(
                    f"Empty sample_id in {gold_path} line {line_no}"
                )
            if sid in records:
                raise EvaluationValidationError(
                    f"Duplicate sample_id={sid!r} in gold file {gold_path}"
                )

            label = _parse_label(obj["label"], "label", sid)
            split = str(obj["split"]).strip()
            if not split:
                raise EvaluationValidationError(
                    f"Empty split for sample_id={sid!r} in {gold_path}"
                )
            if expected_split is not None and split != expected_split:
                raise EvaluationValidationError(
                    f"Split mismatch at sample_id={sid!r}: got {split!r}, expected {expected_split!r}"
                )

            records[sid] = {"sample_id": sid, "label": label, "split": split}

    if not records:
        raise EvaluationValidationError(f"Gold file is empty: {gold_path}")
    return records


def load_predictions(pred_path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    """Load and validate prediction CSV keyed by sample_id."""
    if not pred_path.exists():
        raise EvaluationValidationError(f"Prediction file not found: {pred_path}")

    with pred_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise EvaluationValidationError(f"Prediction CSV has no header: {pred_path}")

        field_set = set(reader.fieldnames)
        missing_cols = sorted(REQUIRED_PRED_COLS - field_set)
        if missing_cols:
            raise EvaluationValidationError(
                f"Prediction CSV missing required columns {missing_cols}: {pred_path}"
            )

        present_prob_cols = [c for c in PROB_COLS if c in field_set]
        if present_prob_cols and len(present_prob_cols) != len(PROB_COLS):
            raise EvaluationValidationError(
                f"Incomplete probability columns in {pred_path}: got {present_prob_cols}, expected all {PROB_COLS}"
            )
        has_probs = len(present_prob_cols) == len(PROB_COLS)

        preds: dict[str, dict[str, Any]] = {}
        run_ids: set[str] = set()

        for row_no, row in enumerate(reader, start=2):
            sid = (row.get("sample_id") or "").strip()
            if not sid:
                raise EvaluationValidationError(
                    f"Empty sample_id in {pred_path} row {row_no}"
                )
            if sid in preds:
                raise EvaluationValidationError(
                    f"Duplicate sample_id={sid!r} in prediction CSV {pred_path}"
                )

            rid = (row.get("run_id") or "").strip()
            if not rid:
                raise EvaluationValidationError(
                    f"Empty run_id at sample_id={sid!r} in {pred_path}"
                )
            run_ids.add(rid)
            if len(run_ids) > 1:
                raise EvaluationValidationError(
                    f"Mixed run_id values in {pred_path}: {sorted(run_ids)}"
                )

            y_true = _parse_label(row.get("y_true"), "y_true", sid)
            y_pred = _parse_label(row.get("y_pred"), "y_pred", sid)

            probs: list[float] | None = None
            if has_probs:
                probs = []
                for pcol in PROB_COLS:
                    raw_p = (row.get(pcol) or "").strip()
                    if not raw_p:
                        raise EvaluationValidationError(
                            f"Empty probability {pcol} at sample_id={sid!r}"
                        )
                    try:
                        val_p = float(raw_p)
                    except ValueError as exc:
                        raise EvaluationValidationError(
                            f"Invalid probability {pcol}={raw_p!r} at sample_id={sid!r}"
                        ) from exc
                    if not math.isfinite(val_p) or val_p < 0.0 or val_p > 1.0:
                        raise EvaluationValidationError(
                            f"Non-finite or out-of-range probability {pcol}={val_p!r} at sample_id={sid!r}"
                        )
                    probs.append(val_p)

            preds[sid] = {
                "run_id": rid,
                "sample_id": sid,
                "y_true": y_true,
                "y_pred": y_pred,
                "probs": probs,
            }

    if not preds:
        raise EvaluationValidationError(f"Prediction CSV has no data rows: {pred_path}")

    return next(iter(run_ids)), preds


def evaluate_files(
    gold_path: Path,
    pred_path: Path,
    expected_split: str | None = None,
) -> dict[str, Any]:
    """Validate gold + predictions by sample_id and compute standard metrics."""
    gold = load_gold(gold_path, expected_split=expected_split)
    run_id, preds = load_predictions(pred_path)

    gold_ids = set(gold.keys())
    pred_ids = set(preds.keys())

    missing_ids = sorted(gold_ids - pred_ids)
    if missing_ids:
        raise EvaluationValidationError(
            f"Missing {len(missing_ids)} sample_id(s) in predictions (first 5: {missing_ids[:5]})"
        )

    extra_ids = sorted(pred_ids - gold_ids)
    if extra_ids:
        raise EvaluationValidationError(
            f"Found {len(extra_ids)} extra sample_id(s) in predictions not in gold (first 5: {extra_ids[:5]})"
        )

    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    for sid in sorted(gold_ids):
        g_label = gold[sid]["label"]
        p_row = preds[sid]
        if p_row["y_true"] != g_label:
            raise EvaluationValidationError(
                f"y_true mismatch at sample_id={sid!r}: CSV has {p_row['y_true']}, gold has {g_label}"
            )
        y_true_list.append(g_label)
        y_pred_list.append(p_row["y_pred"])

    acc = float(accuracy_score(y_true_list, y_pred_list))
    macro_f1 = float(
        f1_score(y_true_list, y_pred_list, labels=LABELS, average="macro", zero_division=0)
    )
    per_class_f1 = [
        float(x)
        for x in f1_score(
            y_true_list, y_pred_list, labels=LABELS, average=None, zero_division=0
        )
    ]
    cm = confusion_matrix(y_true_list, y_pred_list, labels=LABELS).tolist()

    return {
        "run_id": run_id,
        "gold_path": str(gold_path),
        "pred_path": str(pred_path),
        "n_samples": len(y_true_list),
        "labels": LABELS,
        "accuracy": acc,
        "accuracy_pct": round(acc * 100.0, 4),
        "macro_f1": macro_f1,
        "per_class_f1": {str(lbl): per_class_f1[idx] for idx, lbl in enumerate(LABELS)},
        "confusion_matrix": cm,
        "confusion_matrix_convention": "rows=gold, cols=predicted",
        "zero_division": 0,
        "evaluated_at": datetime.datetime.now().astimezone().isoformat(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shared Evaluator (B02)")
    parser.add_argument("--gold", required=True, help="Path to gold JSONL")
    parser.add_argument("--pred", required=True, help="Path to prediction CSV")
    parser.add_argument("--out", required=True, help="Output directory for metrics.json")
    parser.add_argument(
        "--expected-split",
        default=None,
        help="Optional split name to enforce on gold records (e.g., validation, test)",
    )
    args = parser.parse_args(argv)

    try:
        metrics = evaluate_files(
            gold_path=Path(args.gold),
            pred_path=Path(args.pred),
            expected_split=args.expected_split,
        )
    except EvaluationValidationError as exc:
        print(f"[EVALUATION VALIDATION ERROR] {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "metrics.json"
    out_file.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
