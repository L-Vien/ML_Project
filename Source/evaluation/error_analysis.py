# -*- coding: utf-8 -*-
"""
Rule-based Paired Error Analysis (Unigram vs Bigram, PyTorch vs official).

Strictly validates gold JSONL, prediction CSVs (no duplicate sample_id,
valid labels, matching y_true/run_id), registry completeness, and training
vocab availability. Computes 4-group paired partitions, class/length/OOV-rate
strata with denominators and error rates, deterministic first-5 sorted
examples with full_text + truncation flag, manifest, and PNG chart.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.run_grid import _read_registry
from minifasttext.fingerprint import sha256_file

CLASS_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
LENGTH_BINS_CONFIG = {"EMPTY": "0", "1-20": "1..20", "21-40": "21..40", "41-80": "41..80", ">80": ">80"}
OOV_RATE_BINS_CONFIG = {"EMPTY": "null", "ZERO": "0", "LOW": "(0, .05]", "MID": "(.05, .20]", "HIGH": "(.20, 1]"}


def _git_info() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return commit, dirty
    except Exception:
        return None, None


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


def _collect_validated_b_runs(
    registry_path: Path,
    required_seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, tuple[str, Path]]:
    if not registry_path.exists():
        raise FileNotFoundError(f"Registry not found: {registry_path}")
    rows = _read_registry(registry_path)
    final_rows = [r for r in rows if r.get("suite_id") == "pytorch_final" and r.get("status") == "COMPLETE"]

    required_jobs = {f"{exp}_seed{s}" for exp in ("E06", "E07") for s in required_seeds}
    by_job: dict[str, list[dict[str, str]]] = {jid: [] for jid in required_jobs}
    for r in final_rows:
        jid = str(r["job_id"])
        if jid not in by_job:
            raise ValueError(f"Unexpected final job_id={jid!r} in {registry_path}")
        by_job[jid].append(r)

    missing = [jid for jid, grp in by_job.items() if len(grp) == 0]
    if missing:
        raise ValueError(f"Missing COMPLETE final jobs in {registry_path}: {sorted(missing)}")
    dups = [jid for jid, grp in by_job.items() if len(grp) > 1]
    if dups:
        raise ValueError(f"Duplicate COMPLETE entries for job_id={dups[0]!r} in {registry_path}")

    out: dict[str, tuple[str, Path]] = {}
    for jid, grp in by_job.items():
        r = grp[0]
        run_dir = Path(r["run_dir"])
        cfg = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
        if cfg.get("stage") != "final" or cfg.get("experiment_id") != r["experiment_id"] or int(cfg["seed"]) != int(r["seed"]):
            raise ValueError(f"Metadata mismatch for {jid} in {run_dir}")
        out[jid] = (str(r["run_id"]), run_dir)
    return out


def run_error_analysis(
    registry_path: Path,
    official_dir: Path,
    test_path: Path,
    train_full_path: Path,
    out_dir: Path,
    required_seeds: tuple[int, ...] = (42, 43, 44),
    e09_summary_path: Path = Path("outputs/runs/bucket_sweep/bucket_sweep_summary.json"),
    val_path: Path = Path("data/processed/validation.jsonl"),
) -> dict[str, Any]:
    gold_by_id = _load_jsonl_by_id(test_path)
    train_vocab = _build_train_vocab(train_full_path)
    b_runs = _collect_validated_b_runs(registry_path, required_seeds=required_seeds)

    pytorch_per_seed: dict[str, Any] = {}
    used_run_ids: list[str] = []
    sample_rows = []
    for seed in required_seeds:
        e06_rid, e06_dir = b_runs[f"E06_seed{seed}"]
        e07_rid, e07_dir = b_runs[f"E07_seed{seed}"]
        used_run_ids.extend([e06_rid, e07_rid])
        e06_preds = _load_preds_by_id(e06_dir / "predictions.csv", gold_by_id, expected_run_id=e06_rid)
        e07_preds = _load_preds_by_id(e07_dir / "predictions.csv", gold_by_id, expected_run_id=e07_rid)
        for sid, rec in sorted(gold_by_id.items()):
            y = int(rec["label"])
            pa, pb = e06_preds[sid], e07_preds[sid]
            tokens = str(rec["text"]).split()
            n_oov = sum(t not in train_vocab for t in tokens)
            rate = n_oov / len(tokens) if tokens else None
            group = ("both_right" if pb == y else "a_right_b_wrong") if pa == y else ("a_wrong_b_right" if pb == y else "both_wrong")
            sample_rows.append(dict(seed=seed, sample_id=sid, gold=y, pred_E06=pa, pred_E07=pb,
                correct_E06=pa == y, correct_E07=pb == y, group=group, lexical_token_count=len(tokens),
                oov_count=n_oov, oov_ratio=rate, length_bin=_length_bucket(len(tokens)),
                oov_bin=_oov_rate_bucket(rate), run_id_E06=e06_rid, run_id_E07=e07_rid))
        pytorch_per_seed[f"seed_{seed}"] = compare_pair_by_sample_id(
            gold_by_id,
            e06_preds,
            e07_preds,
            train_vocab=train_vocab,
            name_a="E06_unigram",
            name_b="E07_bigram",
        )

    official_seed42 = None
    cross_pytorch_vs_official_seed42 = {}
    e03_s42_csv = official_dir / "unigram_seed42" / "predictions.csv"
    e04_s42_csv = official_dir / "bigram_seed42" / "predictions.csv"
    if e03_s42_csv.exists() and e04_s42_csv.exists() and 42 in required_seeds:
        e03_run_id = json.loads((e03_s42_csv.parent / "run_metadata.json").read_text(encoding="utf-8"))["run_id"]
        e04_run_id = json.loads((e04_s42_csv.parent / "run_metadata.json").read_text(encoding="utf-8"))["run_id"]
        e03_preds = _load_preds_by_id(e03_s42_csv, gold_by_id, expected_run_id=e03_run_id)
        e04_preds = _load_preds_by_id(e04_s42_csv, gold_by_id, expected_run_id=e04_run_id)
        e06_rid_42, e06_dir_42 = b_runs["E06_seed42"]
        e07_rid_42, e07_dir_42 = b_runs["E07_seed42"]
        e06_preds_42 = _load_preds_by_id(e06_dir_42 / "predictions.csv", gold_by_id, expected_run_id=e06_rid_42)
        e07_preds_42 = _load_preds_by_id(e07_dir_42 / "predictions.csv", gold_by_id, expected_run_id=e07_rid_42)

        official_seed42 = compare_pair_by_sample_id(
            gold_by_id, e03_preds, e04_preds, train_vocab=train_vocab, name_a="E03_unigram", name_b="E04_bigram"
        )
        agree_uni = sum(1 for sid in gold_by_id if e06_preds_42[sid] == e03_preds[sid])
        agree_bi = sum(1 for sid in gold_by_id if e07_preds_42[sid] == e04_preds[sid])
        cross_pytorch_vs_official_seed42 = {
            "unigram_E06_vs_E03_agreement_count": agree_uni,
            "unigram_E06_vs_E03_agreement_pct": agree_uni / len(gold_by_id) * 100.0,
            "bigram_E07_vs_E04_agreement_count": agree_bi,
            "bigram_E07_vs_E04_agreement_pct": agree_bi / len(gold_by_id) * 100.0,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_sample_errors.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample_rows[0]))
        writer.writeheader()
        writer.writerows(sample_rows)
    for key, filename in (("by_class", "class"), ("by_length_bucket", "length"), ("by_oov_rate_bucket", "oov")):
        rows = [dict(seed=int(sk.split("_")[1]), stratum=bin_name, **counts)
                for sk, result in pytorch_per_seed.items() for bin_name, counts in result[key].items()]
        with (out_dir / f"errors_by_{filename}.csv").open("w", encoding="utf8", newline="") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    from evaluation.compare import _collect_e09_bucket_sweep
    e09 = _collect_e09_bucket_sweep(e09_summary_path, val_path) if val_path.exists() else None
    e09_status = "COMPLETE_EXPLORATORY_1SEED" if e09 else "MISSING_BUCKET_SWEEP_RESULTS"
    first_seed_key = f"seed_{required_seeds[0]}"

    ex_csv = out_dir / "error_examples.csv"
    ex_fields = [
        "seed", "run_id_E06", "run_id_E07",
        "group",
        "sample_id",
        "true_label",
        "true_class",
        "E06_unigram_pred",
        "E07_bigram_pred",
        "n_tokens",
        "n_oov_tokens",
        "oov_rate",
        "oov_sample",
        "text_truncated",
        "text_snippet",
        "full_text",
    ]
    with ex_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ex_fields)
        w.writeheader()
        for g in ("a_wrong_b_right", "a_right_b_wrong", "both_wrong"):
            for ex in pytorch_per_seed[first_seed_key]["examples_first_5_sorted"][g]:
                row_out = dict(ex, seed=required_seeds[0], run_id_E06=b_runs[f"E06_seed{required_seeds[0]}"][0], run_id_E07=b_runs[f"E07_seed{required_seeds[0]}"][0])
                row_out["oov_sample"] = "|".join(ex["oov_sample"])
                w.writerow(row_out)

    s_ref = pytorch_per_seed[first_seed_key]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    grp_names = ["E06 wrong\nE07 right", "E06 right\nE07 wrong", "Both wrong"]
    grp_vals = [s_ref["counts"]["a_wrong_b_right"], s_ref["counts"]["a_right_b_wrong"], s_ref["counts"]["both_wrong"]]
    axes[0].bar(grp_names, grp_vals, color=["#27ae60", "#e67e22", "#c0392b"], edgecolor="#2c3e50")
    axes[0].set_ylabel(f"Sample Count (out of {len(gold_by_id)})")
    axes[0].set_title(f"Paired Error Groups ({first_seed_key}: E06 vs E07)")
    axes[0].grid(axis="y", alpha=0.3)
    for i, v in enumerate(grp_vals):
        axes[0].text(i, v + max(1, max(grp_vals) * 0.02), str(v), ha="center", va="bottom", fontsize=9)

    cls_labels = [CLASS_NAMES[c] for c in range(4)]
    w_r = [s_ref["by_class"][str(c)].get("a_wrong_b_right", 0) for c in range(4)]
    r_w = [s_ref["by_class"][str(c)].get("a_right_b_wrong", 0) for c in range(4)]
    bw = [s_ref["by_class"][str(c)].get("both_wrong", 0) for c in range(4)]
    x = list(range(4))
    axes[1].bar([i - 0.25 for i in x], w_r, width=0.25, label="E06 wrong / E07 right", color="#27ae60")
    axes[1].bar(x, r_w, width=0.25, label="E06 right / E07 wrong", color="#e67e22")
    axes[1].bar([i + 0.25 for i in x], bw, width=0.25, label="Both wrong", color="#c0392b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cls_labels)
    axes[1].set_ylabel("Sample Count")
    axes[1].set_title(f"Error Groups by Class ({first_seed_key})")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    chart_path = out_dir / "error_breakdown.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    commit, dirty = _git_info()
    manifest = {
        "code_commit": commit,
        "dirty_state": dirty,
        "seed_set": list(required_seeds),
        "run_ids": used_run_ids,
        "length_bins_config": LENGTH_BINS_CONFIG,
        "oov_rate_bins_config": OOV_RATE_BINS_CONFIG,
        "inputs": {
            "registry_path": str(registry_path.as_posix()),
            "registry_sha256": sha256_file(registry_path),
            "test_path": str(test_path.as_posix()),
            "test_sha256": sha256_file(test_path),
            "train_full_path": str(train_full_path.as_posix()),
            "train_full_sha256": sha256_file(train_full_path),
        },
        "scope": {
            "pytorch_models": "COMPLETE",
            "official_seed42": "COMPLETE" if official_seed42 else "MISSING_OFFICIAL_RESULTS",
            "e09_bucket_collision": e09_status,
        },
        "reproduce_command": "python -m evaluation.error_analysis",
    }

    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "test_path": str(test_path.as_posix()),
        "total_test_samples": len(gold_by_id),
        "train_full_vocab_size": len(train_vocab),
        "manifest": manifest,
        "pytorch_unigram_vs_bigram": pytorch_per_seed,
        "official_unigram_vs_bigram_seed42": official_seed42,
        "cross_implementation_seed42": cross_pytorch_vs_official_seed42,
        "chart": str(chart_path.as_posix()),
    }
    (out_dir / "error_analysis.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        f"Paired Error Analysis Report — AG News Test ({len(gold_by_id)} samples)",
        f"Generated: {payload['generated_at']}",
        f"Vocab size (train_full lexical tokens, excl. EOS): {len(train_vocab)}",
        f"Length bins: {LENGTH_BINS_CONFIG}",
        f"OOV rate bins: {OOV_RATE_BINS_CONFIG}",
        "",
        "1. PyTorch (E06 Unigram vs E07 Bigram) across seeds:",
    ]
    for sk, d in pytorch_per_seed.items():
        c = d["counts"]
        lines.append(
            f"  {sk}: E06_wrong/E07_right={c['a_wrong_b_right']}, "
            f"E06_right/E07_wrong={c['a_right_b_wrong']}, "
            f"both_wrong={c['both_wrong']}, both_right={c['both_right']} "
            f"(net={d['net_gain_b_minus_a']:+d})"
        )
    lines += ["", f"2. OOV Rate Strata ({first_seed_key}):"]
    for bk, bv in pytorch_per_seed[first_seed_key]["by_oov_rate_bucket"].items():
        lines.append(
            f"  {bk}: total={bv['total']}, E06_err={bv['a_error_rate']*100:.2f}%, E07_err={bv['b_error_rate']*100:.2f}%"
        )
    if official_seed42:
        c = official_seed42["counts"]
        lines += [
            "",
            "3. Official C++ (E03 Unigram vs E04 Bigram, seed 42):",
            f"  E03_wrong/E04_right={c['a_wrong_b_right']}, E03_right/E04_wrong={c['a_right_b_wrong']}, "
            f"both_wrong={c['both_wrong']}, both_right={c['both_right']} (net={official_seed42['net_gain_b_minus_a']:+d})",
            f"  Cross-implementation agreement (seed 42): E06==E03 on {cross_pytorch_vs_official_seed42['unigram_E06_vs_E03_agreement_count']}/{len(gold_by_id)} "
            f"({cross_pytorch_vs_official_seed42['unigram_E06_vs_E03_agreement_pct']:.2f}%), "
            f"E07==E04 on {cross_pytorch_vs_official_seed42['bigram_E07_vs_E04_agreement_count']}/{len(gold_by_id)} "
            f"({cross_pytorch_vs_official_seed42['bigram_E07_vs_E04_agreement_pct']:.2f}%)",
        ]
    else:
        lines += ["", "3. Official cross-implementation: MISSING_OFFICIAL_RESULTS (official final predictions not present)."]
    lines += ["", f"4. E09 Bucket Collision {e09_status}. See comparison_report.txt for validated collision data."]
    (out_dir / "error_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired error analysis")
    parser.add_argument("--registry", default="outputs/pytorch_runs.csv")
    parser.add_argument("--official-dir", default="outputs/runs/official_final")
    parser.add_argument("--test", default="data/processed/test.jsonl")
    parser.add_argument("--train-full", default="data/processed/train_full.jsonl")
    parser.add_argument("--e09-summary", default="outputs/runs/bucket_sweep/bucket_sweep_summary.json")
    parser.add_argument("--val", default="data/processed/validation.jsonl")
    parser.add_argument("--out", default="outputs/error_analysis")
    args = parser.parse_args()

    res = run_error_analysis(
        e09_summary_path=Path(args.e09_summary), val_path=Path(args.val),
        registry_path=Path(args.registry),
        official_dir=Path(args.official_dir),
        test_path=Path(args.test),
        train_full_path=Path(args.train_full),
        out_dir=Path(args.out),
    )
    print(
        json.dumps(
            {
                "pytorch_seed42_counts": res["pytorch_unigram_vs_bigram"]["seed_42"]["counts"],
                "cross_implementation_seed42": res["cross_implementation_seed42"],
                "chart": res["chart"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
