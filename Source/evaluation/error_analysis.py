"""Pure helpers for ID-validated paired error analysis."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CLASS_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
LENGTH_BINS_CONFIG = {"EMPTY": "0", "1-20": "1..20", "21-40": "21..40", "41-80": "41..80", ">80": ">80"}
OOV_RATE_BINS_CONFIG = {"EMPTY": "null", "ZERO": "0", "LOW": "(0, .05]", "MID": "(.05, .20]", "HIGH": "(.20, 1]"}


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Gold JSONL not found: {path}")
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            sid = str(row["sample_id"])
            if sid in records:
                raise ValueError(f"Duplicate sample_id={sid!r} in gold file {path} at line {line_no}")
            lbl = int(row["label"])
            if lbl not in CLASS_NAMES:
                raise ValueError(f"Out-of-range gold label={lbl} for {sid!r}")
            records[sid] = row
    if not records:
        raise ValueError(f"Gold file is empty: {path}")
    return records


def _load_preds_by_id(
    path: Path,
    gold_by_id: dict[str, dict[str, Any]],
    expected_run_id: str | None = None,
) -> dict[str, int]:
    if not path.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {path}")
    preds: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"sample_id", "y_true", "y_pred"}
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(f"Invalid predictions CSV header in {path}: {reader.fieldnames}")
        if expected_run_id is not None and "run_id" not in reader.fieldnames:
            raise ValueError(f"Missing 'run_id' column in {path}")
        for idx, row in enumerate(reader, start=2):
            sid = str(row["sample_id"])
            if sid in preds:
                raise ValueError(f"Duplicate sample_id={sid!r} in predictions CSV {path} at row {idx}")
            if sid not in gold_by_id:
                raise ValueError(f"Unknown sample_id={sid!r} in predictions CSV {path}")
            if expected_run_id is not None and str(row["run_id"]) != expected_run_id:
                raise ValueError(f"run_id mismatch in {path} row {idx}: {row['run_id']!r} != {expected_run_id!r}")
            y_true = int(row["y_true"])
            if y_true != int(gold_by_id[sid]["label"]):
                raise ValueError(f"y_true mismatch for {sid!r} in {path}: {y_true} != {gold_by_id[sid]['label']}")
            y_pred = int(row["y_pred"])
            if y_pred not in CLASS_NAMES:
                raise ValueError(f"Out-of-range y_pred={y_pred} for {sid!r} in {path}")
            preds[sid] = y_pred
    if set(preds.keys()) != set(gold_by_id.keys()):
        raise ValueError(f"Prediction sample_id set does not match gold ({len(preds)} vs {len(gold_by_id)}) in {path}")
    return preds


def _build_train_vocab(train_full_path: Path) -> set[str]:
    if not train_full_path.exists():
        raise FileNotFoundError(f"Training source for vocab/OOV analysis not found: {train_full_path}")
    vocab: set[str] = set()
    with train_full_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            vocab.update(str(row["text"]).split())
    if not vocab:
        raise ValueError(f"Training vocab is empty from {train_full_path}")
    return vocab


def _length_bucket(n_tokens: int) -> str:
    return "EMPTY" if not n_tokens else "1-20" if n_tokens <= 20 else "21-40" if n_tokens <= 40 else "41-80" if n_tokens <= 80 else ">80"


def _oov_rate_bucket(oov_rate: float | None) -> str:
    return "EMPTY" if oov_rate is None else "ZERO" if oov_rate == 0 else "LOW" if oov_rate <= .05 else "MID" if oov_rate <= .20 else "HIGH"


def _finalize_strata(strata_counts: dict[str, Counter]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, cnt in strata_counts.items():
        d = dict(cnt)
        total = sum(d.values())
        a_err = d.get("a_wrong_b_right", 0) + d.get("both_wrong", 0)
        b_err = d.get("a_right_b_wrong", 0) + d.get("both_wrong", 0)
        out[k] = {
            **d,
            "total": total,
            "a_error_rate": (a_err / total) if total else None,
            "b_error_rate": (b_err / total) if total else None,
        }
    return out


def compare_pair_by_sample_id(
    gold_by_id: dict[str, dict[str, Any]],
    pred_a: dict[str, int],
    pred_b: dict[str, int],
    train_vocab: set[str],
    name_a: str = "unigram",
    name_b: str = "bigram",
) -> dict[str, Any]:
    if not train_vocab:
        raise ValueError("train_vocab must be non-empty for OOV analysis")
    if set(gold_by_id.keys()) != set(pred_a.keys()) or set(gold_by_id.keys()) != set(pred_b.keys()):
        raise ValueError("sample_id sets do not match across gold, pred_a, and pred_b")

    groups: dict[str, list[str]] = {
        "a_wrong_b_right": [],
        "a_right_b_wrong": [],
        "both_wrong": [],
        "both_right": [],
    }
    by_class: dict[str, Counter] = {str(c): Counter() for c in range(4)}
    by_len: dict[str, Counter] = defaultdict(Counter)
    by_oov: dict[str, Counter] = defaultdict(Counter)
    by_oov_rate: dict[str, Counter] = defaultdict(Counter)

    for sid in sorted(gold_by_id.keys()):
        rec = gold_by_id[sid]
        y = int(rec["label"])
        pa = pred_a[sid]
        pb = pred_b[sid]
        ok_a = pa == y
        ok_b = pb == y

        if not ok_a and ok_b:
            g = "a_wrong_b_right"
        elif ok_a and not ok_b:
            g = "a_right_b_wrong"
        elif not ok_a and not ok_b:
            g = "both_wrong"
        else:
            g = "both_right"

        groups[g].append(sid)
        by_class[str(y)][g] += 1
        tokens = str(rec["text"]).split()
        by_len[_length_bucket(len(tokens))][g] += 1

        n_oov = sum(1 for t in tokens if t not in train_vocab)
        oov_rate = (n_oov / len(tokens)) if tokens else None
        by_oov["has_oov" if n_oov > 0 else "no_oov"][g] += 1
        by_oov_rate[_oov_rate_bucket(oov_rate)][g] += 1

    counts = {k: len(v) for k, v in groups.items()}
    if sum(counts.values()) != len(gold_by_id):
        raise AssertionError("Group counts do not sum to total samples")

    examples: dict[str, list[dict[str, Any]]] = {}
    for g in ("a_wrong_b_right", "a_right_b_wrong", "both_wrong"):
        ex_list = []
        for sid in groups[g][:5]:
            rec = gold_by_id[sid]
            full_text = str(rec["text"])
            tokens = full_text.split()
            oov_tokens = [t for t in tokens if t not in train_vocab]
            truncated = len(full_text) > 160
            ex_list.append(
                {
                    "group": g,
                    "sample_id": sid,
                    "true_label": int(rec["label"]),
                    "true_class": CLASS_NAMES[int(rec["label"])],
                    f"{name_a}_pred": pred_a[sid],
                    f"{name_b}_pred": pred_b[sid],
                    "n_tokens": len(tokens),
                    "n_oov_tokens": len(oov_tokens),
                    "oov_rate": round(len(oov_tokens) / len(tokens), 6) if tokens else None,
                    "oov_sample": oov_tokens[:5],
                    "text_truncated": truncated,
                    "text_snippet": full_text[:160],
                    "full_text": full_text,
                }
            )
        examples[g] = ex_list

    return {
        "pair": f"{name_a}_vs_{name_b}",
        "total_samples": len(gold_by_id),
        "counts": counts,
        "net_gain_b_minus_a": counts["a_wrong_b_right"] - counts["a_right_b_wrong"],
        "by_class": _finalize_strata(by_class),
        "by_length_bucket": _finalize_strata(by_len),
        "by_oov": _finalize_strata(by_oov),
        "by_oov_rate_bucket": _finalize_strata(by_oov_rate),
        "examples_first_5_sorted": examples,
    }


