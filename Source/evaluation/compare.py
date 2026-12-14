# -*- coding: utf-8 -*-
"""
Quantitative Comparison & Paper/Official Diff Summarizer.

Independently recomputes test metrics from predictions.csv for PyTorch models (E06, E07)
and baseline and official models (E01-E04), enforces strict registry/seed/metadata completeness,
computes mean ± sample std (ddof=1), paired E07-E06 deltas, absolute pp &
relative % diffs vs Paper Table 1 and Official C++ fastText, and writes
tables, manifest, and PNG charts.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.evaluate import evaluate_files
from experiments.run_grid import _read_registry
from minifasttext.fingerprint import sha256_file


PAPER_TABLE1_PCT = {
    "E03": 91.5,
    "E06": 91.5,
    "E04": 92.5,
    "E07": 92.5,
}

CLASS_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}


def compute_accuracy_diff(observed_pct: float, reference_pct: float) -> dict[str, float]:
    """
    Compute absolute diff in percentage points (pp) and relative diff (%).
    Example: 92.0 vs 92.5 -> abs_pp = -0.5, rel_pct = -0.54054054...
    """
    abs_pp = float(observed_pct) - float(reference_pct)
    rel_pct = (abs_pp / float(reference_pct)) * 100.0 if reference_pct != 0 else 0.0
    return {"abs_pp": abs_pp, "rel_pct": rel_pct}


def _sample_std(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))


def _git_info() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return commit, dirty
    except Exception:
        return None, None


def _collect_pytorch_runs(
    registry_path: Path,
    lock_path: Path,
    test_path: Path,
    required_seeds: tuple[int, ...] = (42, 43, 44),
) -> list[dict[str, Any]]:
    if not registry_path.exists():
        raise FileNotFoundError(f"Registry not found: {registry_path}")
    if not lock_path.exists():
        raise FileNotFoundError(f"Selection lock not found: {lock_path}")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("state") != "LOCKED":
        raise ValueError(f"Selection lock is not LOCKED: state={lock.get('state')!r}")

    rows = _read_registry(registry_path)
    final_rows = [r for r in rows if r.get("suite_id") == "pytorch_final" and r.get("status") == "COMPLETE"]

    required_pairs = {(exp_id, s) for exp_id in ("E06", "E07") for s in required_seeds}
    by_pair: dict[tuple[str, int], list[dict[str, str]]] = {pair: [] for pair in required_pairs}

    for r in final_rows:
        exp_id = str(r["experiment_id"])
        seed = int(r["seed"])
        pair = (exp_id, seed)
        if pair not in by_pair:
            raise ValueError(f"Unexpected final run pair {pair} in {registry_path}; expected {sorted(required_pairs)}")
        by_pair[pair].append(r)

    missing = [pair for pair, grp in by_pair.items() if len(grp) == 0]
    if missing:
        raise ValueError(f"Missing required COMPLETE final runs in {registry_path}: {sorted(missing)}")

    dups = [pair for pair, grp in by_pair.items() if len(grp) > 1]
    if dups:
        raise ValueError(f"Duplicate COMPLETE seed for {dups[0][0]} seed={dups[0][1]} in {registry_path}")

    runs: list[dict[str, Any]] = []
    for pair in sorted(required_pairs):
        r = by_pair[pair][0]
        exp_id, seed = pair
        sel = lock["selected"][exp_id]
        locked_lr = float(sel["lr"])
        if abs(float(r["lr"]) - locked_lr) > 1e-12:
            raise ValueError(f"Incompatible lr={r['lr']} != locked {locked_lr} for {r['run_id']}")

        run_dir = Path(r["run_dir"])
        cfg_path = run_dir / "resolved_config.json"
        prov_path = run_dir / "provenance.json"
        metrics_path = run_dir / "metrics.json"
        preds_path = run_dir / "predictions.csv"
        for req in (cfg_path, prov_path, metrics_path, preds_path):
            if not req.exists():
                raise FileNotFoundError(f"Missing artifact {req} for {r['run_id']}")

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        for key, expected in (("run_id", r["run_id"]), ("experiment_id", exp_id), ("seed", seed), ("stage", "final")):
            if prov.get(key) != expected:
                raise ValueError(f"Provenance {key} mismatch in {prov_path}")
        if prov.get("eval_file_sha256") != sha256_file(test_path):
            raise ValueError(f"Provenance test hash mismatch in {prov_path}")

        if cfg.get("stage") != "final" or cfg.get("train_split") != "train_full" or cfg.get("eval_split") != "test":
            raise ValueError(f"Incompatible stage/splits in {cfg_path}")
        if int(cfg["seed"]) != seed or abs(float(cfg["lr"]) - locked_lr) > 1e-12:
            raise ValueError(f"Config seed/lr mismatch in {cfg_path}")
        if "word_ngrams" in sel and int(cfg["word_ngrams"]) != int(sel["word_ngrams"]):
            raise ValueError(f"word_ngrams mismatch in {cfg_path}")
        if "bucket" in sel and int(cfg["bucket"]) != int(sel["bucket"]):
            raise ValueError(f"bucket mismatch in {cfg_path}")

        recomputed = evaluate_files(test_path, preds_path)
        stored_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        n_samples = int(recomputed["n_samples"])
        cm = recomputed["confusion_matrix"]
        if sum(sum(row) for row in cm) != n_samples:
            raise ValueError(f"Confusion matrix sum mismatch in {r['run_id']}")
        if any(abs(float(recomputed[k]) - float(stored_metrics[k])) > 1e-12 for k in ("accuracy", "macro_f1")) or recomputed["confusion_matrix"] != stored_metrics["confusion_matrix"]:
            raise ValueError(f"Accuracy mismatch vs metrics.json in {r['run_id']}")

        runs.append(
            {
                "part": "PyTorch",
                "experiment_id": exp_id,
                "label": f"{exp_id} PyTorch {'Unigram' if exp_id == 'E06' else 'Bigram 10M'}",
                "run_id": r["run_id"],
                "seed": seed,
                "n_samples": n_samples,
                "correct": int(sum(cm[i][i] for i in range(len(cm)))),
                "accuracy_pct": float(recomputed["accuracy"]) * 100.0,
                "macro_f1": float(recomputed["macro_f1"]),
                "per_class_f1": recomputed["per_class_f1"],
                "train_wall_sec": float(r["elapsed_wall_sec"]),
                "timing_boundary": "end-to-end subprocess wall (PyTorch CPU, WSL2, 1 thread)",
                "peak_rss_mb": float(r["peak_rss_mb"]),
                "run_dir": str(run_dir.as_posix()),
            }
        )
    return runs


def _collect_official_runs(official_summary_path: Path, test_path: Path) -> list[dict[str, Any]]:
    if not official_summary_path.exists():
        return []
    official_results = json.loads(official_summary_path.read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = []
    seen_exp_seed: set[tuple[str, int | None]] = set()

    labels = {
        "E01": "E01 Baseline (Count + LogReg)",
        "E02": "E02 Baseline (TF-IDF Bigram + LogReg)",
        "E03": "E03 Official C++ Unigram",
        "E04": "E04 Official C++ Bigram 10M",
    }

    for item in official_results.get("results", []):
        exp_id = str(item["experiment"])
        seed = item.get("seed")
        if (exp_id, seed) in seen_exp_seed:
            raise ValueError(f"Duplicate official entry for {exp_id} seed={seed}")
        seen_exp_seed.add((exp_id, seed))

        run_dir = Path(item["run_dir"])
        preds_path = run_dir / "predictions.csv"
        recomputed = evaluate_files(test_path, preds_path)
        n_samples = int(recomputed["n_samples"])
        cm = recomputed["confusion_matrix"]
        if sum(sum(row) for row in cm) != n_samples:
            raise ValueError(f"Confusion matrix sum mismatch in {item['run_id']}")

        timings = item.get("timings", {})
        if exp_id in ("E01", "E02"):
            train_sec = float(timings.get("vectorize_train", 0.0)) + float(timings.get("fit_classifier", 0.0))
            boundary = "vectorize_train + fit_classifier (scikit-learn, Windows)"
            peak_rss_mb = None
        else:
            sup = timings.get("supervised", {})
            train_sec = float(sup.get("seconds", 0.0))
            boundary = "C++ fasttext supervised CLI wall (Windows, 1 thread)"
            peak_rss_mb = round(float(sup.get("peak_memory_bytes", 0)) / (1024 * 1024), 2)

        runs.append(
            {
                "part": "Baseline" if exp_id in ("E01", "E02") else "Official C++",
                "experiment_id": exp_id,
                "label": labels.get(exp_id, exp_id),
                "run_id": item["run_id"],
                "seed": seed,
                "n_samples": n_samples,
                "correct": int(sum(cm[i][i] for i in range(len(cm)))),
                "accuracy_pct": float(recomputed["accuracy"]) * 100.0,
                "macro_f1": float(recomputed["macro_f1"]),
                "per_class_f1": recomputed["per_class_f1"],
                "train_wall_sec": train_sec,
                "timing_boundary": boundary,
                "peak_rss_mb": peak_rss_mb,
                "run_dir": str(run_dir.as_posix()),
            }
        )
    expected = {("E01", None), ("E02", None)} | {(e, s) for e in ("E03", "E04") for s in (42, 43, 44)}
    if seen_exp_seed != expected:
        raise ValueError("Incomplete baseline and official final run set")
    return runs


def _collect_e09_bucket_sweep(
    e09_summary_path: Path,
    val_path: Path,
) -> dict[str, Any] | None:
    if not e09_summary_path.exists():
        return None
    raw = json.loads(e09_summary_path.read_text(encoding="utf-8"))
    if raw.get("fit_split") != "train_fit" or raw.get("score_split") != "validation" or sorted(x["value"] for x in raw["results"]) != [100000, 1000000, 5000000, 10000000]:
        raise ValueError("Invalid E09 protocol")
    for row in raw["results"]:
        expected = 1 - row["occupied_buckets"] / raw["distinct_training_bigrams"]
        if abs(expected - row["collision_fraction"]) > 1e-12:
            raise ValueError("E09 collision mismatch")
    rows_out: list[dict[str, Any]] = []
    for item in raw.get("results", []):
        bucket_val = int(item["value"])
        run_dir = Path(item["run_dir"])
        preds_path = run_dir / "predictions.csv"
        recomputed = evaluate_files(val_path, preds_path)
        n_samples = int(recomputed["n_samples"])
        cm = recomputed["confusion_matrix"]
        correct = int(sum(cm[i][i] for i in range(len(cm))))
        if n_samples != int(item["n_samples"]) or correct != int(item["correct"]):
            raise ValueError(f"E09 recomputed mismatch for {item['run_id']}")
        art = item.get("artifact_sizes_bytes", {})
        sup = item.get("timings", {}).get("supervised", {})
        rows_out.append(
            {
                "run_id": item["run_id"],
                "experiment": item["experiment"],
                "bucket": bucket_val,
                "occupied_buckets": int(item["occupied_buckets"]),
                "collision_fraction": float(item["collision_fraction"]),
                "n_samples": n_samples,
                "correct": correct,
                "accuracy_pct": float(recomputed["accuracy"]) * 100.0,
                "macro_f1": float(recomputed["macro_f1"]),
                "accuracy_delta_pp": float(item["accuracy_delta_pp"]),
                "model_bin_mb": round(float(art.get("model.bin", 0)) / (1024 * 1024), 2),
                "bucket_embedding_mb": round(float(item.get("bucket_embedding_bytes", 0)) / (1024 * 1024), 2),
                "supervised_sec": float(sup.get("seconds", 0.0)),
                "peak_rss_mb": round(float(sup.get("peak_memory_bytes", 0)) / (1024 * 1024), 2),
            }
        )
    rows_out.sort(key=lambda r: r["bucket"])
    return {
        "fit_split": raw.get("fit_split"),
        "score_split": raw.get("score_split"),
        "seed": raw.get("seed"),
        "exploratory_note": "Single-seed (seed=42) exploratory sweep on validation (12,000 samples); only bucket varies.",
        "distinct_training_bigrams": int(raw["distinct_training_bigrams"]),
        "collision_definition": raw["collision_definition"],
        "rows": rows_out,
    }


def _generate_e09_chart(e09_data: dict[str, Any] | None, out_dir: Path) -> str | None:
    if not e09_data or not e09_data.get("rows"):
        return None
    rows = e09_data["rows"]
    labels = [f"{r['bucket']:,}" for r in rows]
    accs = [r["accuracy_pct"] for r in rows]
    cols = [r["collision_fraction"] * 100.0 for r in rows]
    sizes = [r["model_bin_mb"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = list(range(len(rows)))
    axes[0].plot(x, accs, marker="o", linewidth=2.0, color="#2980b9")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].set_xlabel("Bucket size (categorical spacing)")
    axes[0].set_ylim(min(accs) - .08, max(accs) + .12)
    axes[0].set_title("E09 Bucket Sweep — Validation Accuracy (seed=42)")
    axes[0].grid(alpha=0.3)
    for i, a in enumerate(accs):
        axes[0].text(i, a + 0.02, f"{a:.2f}%", ha="center", va="bottom", fontsize=8)

    ax2 = axes[1].twinx()
    bars = axes[1].bar(x, cols, width=0.45, color="#e67e22", alpha=0.8, label="Collision Fraction (%)")
    line = ax2.plot(x, sizes, marker="s", color="#8e44ad", linewidth=2.0, label="model.bin Size (MiB)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15)
    axes[1].set_ylabel("Collision Fraction (%)", color="#d35400")
    ax2.set_ylabel("model.bin Size (MiB)", color="#8e44ad")
    axes[1].set_xlabel("Bucket size (categorical spacing)")
    axes[1].set_title("E09 Collision Rate vs Model Size")
    axes[1].grid(axis="y", alpha=0.3)
    for b, c in zip(bars, cols):
        axes[1].text(b.get_x() + b.get_width() / 2.0, c + 1.5, f"{c:.1f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    png_path = out_dir / "bucket_sweep.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return str(png_path.as_posix())


def _generate_charts(aggregates: dict[str, dict[str, Any]], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    order = [k for k in ("E01", "E02", "E03", "E06", "E04", "E07") if k in aggregates]
    if not order:
        return []

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = list(range(len(order)))
    means = [aggregates[k]["accuracy_pct_mean"] for k in order]
    stds = [aggregates[k]["accuracy_pct_std_ddof1"] or 0.0 for k in order]
    colors = [
        "#7f8c8d" if k in ("E01", "E02") else ("#2980b9" if k in ("E03", "E04") else "#e67e22")
        for k in order
    ]
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="#2c3e50", linewidth=0.8)
    ax.axhline(91.5, color="#1f618d", linestyle="--", linewidth=1.0, label="Paper Table 1 Unigram (91.5%)")
    ax.axhline(92.5, color="#922b21", linestyle=":", linewidth=1.2, label="Paper Table 1 Bigram (92.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels([aggregates[k]["short_label"] for k in order], rotation=15, ha="right")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("AG News Test Accuracy (7,600 samples) — Baselines, Official C++ (A), PyTorch (B)")
    y_min = min(90.5, min(means) - 1.0)
    y_max = max(93.0, max(means) + 0.5)
    ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, m + 0.06, f"{m:.2f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    acc_png = out_dir / "accuracy_comparison.png"
    fig.savefig(acc_png, dpi=150)
    plt.close(fig)

    ft_order = [k for k in ("E03", "E06", "E04", "E07") if k in aggregates]
    created = [str(acc_png.as_posix())]
    if ft_order:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        width = 0.18
        cls_idx = [0, 1, 2, 3]
        for idx, k in enumerate(ft_order):
            vals = [aggregates[k]["per_class_f1_mean"][str(c)] * 100.0 for c in cls_idx]
            offsets = [c + (idx - (len(ft_order) - 1) / 2.0) * width for c in cls_idx]
            ax.bar(offsets, vals, width=width, label=k)
        ax.set_xticks(cls_idx)
        ax.set_xticklabels([f"{c}: {CLASS_NAMES[c]}" for c in cls_idx])
        ax.set_ylabel("F1 Score (%)")
        ax.set_title("Per-Class Test F1 (%) — Official C++ (E03/E04) vs PyTorch (E06/E07)")
        ax.set_ylim(min(85.0, ax.get_ylim()[0]), 100.0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        f1_png = out_dir / "per_class_f1.png"
        fig.savefig(f1_png, dpi=150)
        plt.close(fig)
        created.append(str(f1_png.as_posix()))

    return created


def run_compare(
    registry_path: Path,
    lock_path: Path,
    official_summary_path: Path,
    test_path: Path,
    out_dir: Path,
    data_manifest_path: Path = Path("data/processed/data_manifest.json"),
    e09_summary_path: Path = Path("outputs/runs/bucket_sweep/bucket_sweep_summary.json"),
    val_path: Path = Path("data/processed/validation.jsonl"),
    required_seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    runs_b = _collect_pytorch_runs(registry_path, lock_path, test_path, required_seeds=required_seeds)
    runs_a = _collect_official_runs(official_summary_path, test_path)
    e09_data = _collect_e09_bucket_sweep(e09_summary_path, val_path) if val_path.exists() else None
    all_runs = runs_a + runs_b

    dataset_name = "AG News (manifest not provided)"
    if data_manifest_path.exists():
        dm = json.loads(data_manifest_path.read_text(encoding="utf-8"))
        dataset_name = str(dm.get("dataset", dataset_name))

    short_labels = {
        "E01": "E01\nCount+LR",
        "E02": "E02\nTFIDF+LR",
        "E03": "E03\nC++ Uni",
        "E04": "E04\nC++ Bi",
        "E06": "E06\nPyTorch Uni",
        "E07": "E07\nPyTorch Bi",
    }

    aggregates: dict[str, dict[str, Any]] = {}
    for exp_id in ("E01", "E02", "E03", "E06", "E04", "E07"):
        exp_runs = [r for r in all_runs if r["experiment_id"] == exp_id]
        if not exp_runs:
            continue
        accs = [r["accuracy_pct"] for r in exp_runs]
        f1s = [r["macro_f1"] for r in exp_runs]
        walls = [r["train_wall_sec"] for r in exp_runs]
        rss_vals = [r["peak_rss_mb"] for r in exp_runs if r["peak_rss_mb"] is not None]
        mean_acc = sum(accs) / len(accs)
        mean_f1 = sum(f1s) / len(f1s)

        per_cls_mean = {}
        for c in ("0", "1", "2", "3"):
            per_cls_mean[c] = sum(float(r["per_class_f1"][c]) for r in exp_runs) / len(exp_runs)

        paper_ref = PAPER_TABLE1_PCT.get(exp_id)
        paper_diff = compute_accuracy_diff(mean_acc, paper_ref) if paper_ref is not None else None

        aggregates[exp_id] = {
            "experiment_id": exp_id,
            "part": exp_runs[0]["part"],
            "label": exp_runs[0]["label"],
            "short_label": short_labels[exp_id],
            "n_runs": len(exp_runs),
            "seeds": [r["seed"] for r in exp_runs],
            "run_ids": [r["run_id"] for r in exp_runs],
            "accuracy_pct_mean": mean_acc,
            "accuracy_pct_std_ddof1": _sample_std(accs),
            "macro_f1_mean": mean_f1,
            "macro_f1_std_ddof1": _sample_std(f1s),
            "per_class_f1_mean": per_cls_mean,
            "train_wall_sec_median": statistics.median(walls),
            "timing_boundary": exp_runs[0]["timing_boundary"],
            "peak_rss_mb_max": max(rss_vals) if rss_vals else None,
            "paper_table1_pct": paper_ref,
            "vs_paper": paper_diff,
        }

    # Paired delta E07 - E06 per seed (distinct from per-model std; n=3 seeds is descriptive only)
    e06_by_seed = {r["seed"]: r for r in runs_b if r["experiment_id"] == "E06"}
    e07_by_seed = {r["seed"]: r for r in runs_b if r["experiment_id"] == "E07"}
    paired_per_seed = []
    for s in required_seeds:
        delta_pp = e07_by_seed[s]["accuracy_pct"] - e06_by_seed[s]["accuracy_pct"]
        paired_per_seed.append(
            {
                "seed": s,
                "e06_accuracy_pct": e06_by_seed[s]["accuracy_pct"],
                "e07_accuracy_pct": e07_by_seed[s]["accuracy_pct"],
                "delta_e07_minus_e06_pp": delta_pp,
            }
        )
    deltas = [p["delta_e07_minus_e06_pp"] for p in paired_per_seed]
    paired_summary = {
        "per_seed": paired_per_seed,
        "mean_delta_pp": sum(deltas) / len(deltas),
        "sample_std_delta_pp_ddof1": _sample_std(deltas),
        "note": "Paired delta std (ddof=1) reflects seed-to-seed variance of (E07-E06), distinct from per-model std; n=3 seeds is descriptive and not a statistical significance test.",
    }

    pytorch_vs_official = {}
    if "E06" in aggregates and "E03" in aggregates:
        pytorch_vs_official["unigram_E06_vs_E03"] = compute_accuracy_diff(
            aggregates["E06"]["accuracy_pct_mean"], aggregates["E03"]["accuracy_pct_mean"]
        )
    if "E07" in aggregates and "E04" in aggregates:
        pytorch_vs_official["bigram_E07_vs_E04"] = compute_accuracy_diff(
            aggregates["E07"]["accuracy_pct_mean"], aggregates["E04"]["accuracy_pct_mean"]
        )

    paired_all = {}
    for u, b in (("E03", "E04"), ("E06", "E07")):
        us = {r["seed"]: r for r in all_runs if r["experiment_id"] == u}
        bs = {r["seed"]: r for r in all_runs if r["experiment_id"] == b}
        if us and bs:
            if us.keys() != bs.keys():
                raise ValueError("Paired seeds mismatch")
            pairs = [{"seed": seed, "delta_pp": bs[seed]["accuracy_pct"] - us[seed]["accuracy_pct"],
                      "delta_macro_f1": bs[seed]["macro_f1"] - us[seed]["macro_f1"]} for seed in sorted(us)]
            paired_all[b + "_minus_" + u] = {"per_seed": pairs, **{
                key: {"mean": sum(p[key] for p in pairs)/len(pairs), "std_ddof1": _sample_std([p[key] for p in pairs])}
                for key in ("delta_pp", "delta_macro_f1")}}
    for r in all_runs:
        ref = PAPER_TABLE1_PCT.get(r["experiment_id"])
        r["vs_paper"] = compute_accuracy_diff(r["accuracy_pct"], ref) if ref else None
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_deltas.json").write_text(json.dumps(paired_all, indent=2) + "\n", encoding="utf8")
    with (out_dir / "per_seed_metrics.csv").open("w", encoding="utf8", newline="") as f:
        fields = ["experiment_id", "run_id", "seed", "correct", "n_samples", "accuracy_pct", "macro_f1", "diff_pp", "relative_pct"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_runs:
            row = {k: r[k] for k in fields[:7]}
            row.update(diff_pp=(r["vs_paper"] or {}).get("abs_pp"), relative_pct=(r["vs_paper"] or {}).get("rel_pct"))
            w.writerow(row)
    charts = _generate_charts(aggregates, out_dir)
    e09_png = _generate_e09_chart(e09_data, out_dir)
    if e09_png:
        charts.append(e09_png)

    csv_path = out_dir / "comparison_table.csv"
    csv_fields = [
        "experiment_id",
        "part",
        "n_runs",
        "accuracy_pct_mean",
        "accuracy_pct_std_ddof1",
        "macro_f1_mean",
        "macro_f1_std_ddof1",
        "paper_table1_pct",
        "diff_vs_paper_pp",
        "diff_vs_paper_rel_pct",
        "train_wall_sec_median",
        "peak_rss_mb_max",
        "timing_boundary",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for exp_id, agg in aggregates.items():
            vp = agg["vs_paper"] or {}
            w.writerow(
                {
                    "experiment_id": exp_id,
                    "part": agg["part"],
                    "n_runs": agg["n_runs"],
                    "accuracy_pct_mean": f"{agg['accuracy_pct_mean']:.4f}",
                    "accuracy_pct_std_ddof1": f"{agg['accuracy_pct_std_ddof1']:.4f}" if agg["accuracy_pct_std_ddof1"] is not None else "",
                    "macro_f1_mean": f"{agg['macro_f1_mean']:.6f}",
                    "macro_f1_std_ddof1": f"{agg['macro_f1_std_ddof1']:.6f}" if agg["macro_f1_std_ddof1"] is not None else "",
                    "paper_table1_pct": f"{agg['paper_table1_pct']:.1f}" if agg["paper_table1_pct"] is not None else "",
                    "diff_vs_paper_pp": f"{vp['abs_pp']:+.4f}" if vp else "",
                    "diff_vs_paper_rel_pct": f"{vp['rel_pct']:+.4f}" if vp else "",
                    "train_wall_sec_median": f"{agg['train_wall_sec_median']:.2f}",
                    "peak_rss_mb_max": f"{agg['peak_rss_mb_max']:.2f}" if agg["peak_rss_mb_max"] is not None else "",
                    "timing_boundary": agg["timing_boundary"],
                }
            )

    commit, dirty = _git_info()
    manifest = {
        "code_commit": commit,
        "dirty_state": dirty,
        "seed_set": list(required_seeds),
        "dataset": dataset_name,
        "inputs": {
            "registry_path": str(registry_path.as_posix()),
            "registry_sha256": sha256_file(registry_path),
            "selection_lock_path": str(lock_path.as_posix()),
            "selection_lock_sha256": sha256_file(lock_path),
            "test_path": str(test_path.as_posix()),
            "test_sha256": sha256_file(test_path),
            "data_manifest_path": str(data_manifest_path.as_posix()) if data_manifest_path.exists() else None,
            "data_manifest_sha256": sha256_file(data_manifest_path) if data_manifest_path.exists() else None,
            "official_summary_path": str(official_summary_path.as_posix()) if official_summary_path.exists() else None,
            "official_summary_sha256": sha256_file(official_summary_path) if official_summary_path.exists() else None,
            "e09_summary_path": str(e09_summary_path.as_posix()) if e09_data else None,
            "e09_summary_sha256": sha256_file(e09_summary_path) if e09_data else None,
        },
        "run_ids": [r["run_id"] for r in all_runs],
        "scope": {
            "pytorch_models": "COMPLETE",
            "baselines_and_official_models": "COMPLETE" if runs_a else "MISSING_OFFICIAL_RESULTS",
            "bucket_sweep": "COMPLETE_EXPLORATORY_1SEED" if e09_data else "MISSING_BUCKET_SWEEP_RESULTS",
        },
        "reproduce_command": "python -m evaluation.compare",
    }

    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "test_path": str(test_path.as_posix()),
        "manifest": manifest,
        "per_run": all_runs,
        "aggregates": aggregates,
        "paired_e07_minus_e06": paired_summary,
        "paired_contrasts": paired_all,
        "pytorch_vs_official": pytorch_vs_official,
        "e09_bucket_sweep": e09_data,
        "charts": charts,
        "notes": {
            "baselines": "E01 and E02 are classical linear baselines on separate rows; not fastText.",
            "timing_boundaries": "Official C++ timing measures supervised CLI seconds on Windows host; PyTorch measures full Python subprocess wall seconds in WSL2. Report timings separately by measurement boundary.",
        },
    }
    (out_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        f"Quantitative Comparison Report — {dataset_name} ({all_runs[0]['n_samples']} test samples)",
        f"Generated: {payload['generated_at']}",
        "",
        "1. Aggregated Test Accuracy & Macro-F1:",
    ]
    for exp_id, agg in aggregates.items():
        std_str = f" ± {agg['accuracy_pct_std_ddof1']:.4f}%" if agg["accuracy_pct_std_ddof1"] is not None else " (1 run)"
        vp = agg["vs_paper"]
        vp_str = f" | vs Paper {agg['paper_table1_pct']:.1f}%: {vp['abs_pp']:+.4f} pp ({vp['rel_pct']:+.4f}% rel)" if vp else ""
        lines.append(
            f"  {exp_id} [{agg['part']}]: acc={agg['accuracy_pct_mean']:.4f}%{std_str}, "
            f"macro_f1={agg['macro_f1_mean']:.6f}, median_wall={agg['train_wall_sec_median']:.2f}s ({agg['timing_boundary']}){vp_str}"
        )

    lines += [
        "",
        "2. Paired Delta (E07 Bigram - E06 Unigram, per seed):",
    ]
    for p in paired_per_seed:
        lines.append(
            f"  seed={p['seed']}: E07={p['e07_accuracy_pct']:.4f}% - E06={p['e06_accuracy_pct']:.4f}% = {p['delta_e07_minus_e06_pp']:+.4f} pp"
        )
    std_d = paired_summary["sample_std_delta_pp_ddof1"]
    std_d_str = f" ± {std_d:.4f} pp" if std_d is not None else ""
    lines.append(
        f"  Paired mean delta = {paired_summary['mean_delta_pp']:+.4f} pp{std_d_str} (descriptive over {len(required_seeds)} seeds; not a significance test)."
    )

    lines += ["", "3. Direct PyTorch vs Official C++:"]
    if pytorch_vs_official:
        for k, d in pytorch_vs_official.items():
            lines.append(f"  {k}: {d['abs_pp']:+.4f} pp ({d['rel_pct']:+.4f}% rel)")
    else:
        lines.append("  Official results not provided (MISSING_OFFICIAL_RESULTS).")

    lines += ["", "Paired contrasts (accuracy pp and Macro-F1 on 0-1 scale)", json.dumps(paired_all, indent=2), "Both models were tuned separately. Learning rate differs between unigram and bigram."]
    lines += [
        "",
        "4. E09 Bucket Sweep / Collision:",
    ]
    if e09_data:
        lines.append(f"  {e09_data['exploratory_note']}")
        lines.append(f"  Distinct training bigrams: {e09_data['distinct_training_bigrams']:,}; collision_definition: {e09_data['collision_definition']}")
        for er in e09_data["rows"]:
            lines.append(
                f"  bucket={er['bucket']:,}: occupied={er['occupied_buckets']:,}, collision={er['collision_fraction']*100:.2f}%, "
                f"val_acc={er['accuracy_pct']:.4f}% ({er['accuracy_delta_pp']:+.4f} pp vs 10M), model.bin={er['model_bin_mb']:.2f} MiB"
            )
    else:
        lines.append("  Status: MISSING_BUCKET_SWEEP_RESULTS (bucket sweep artifacts not provided; no collision claims made).")
    lines += [
        "",
        "5. Observations, Hypotheses, and Uncontrolled Factors:",
        f"  - Observed: Dataset is {dataset_name}; all metrics recomputed from predictions.csv with confusion matrix sums matching sample counts.",
        "  - Hypothesis: Minor differences vs Paper Table 1 (91.5% / 92.5%) may stem from preprocessing/tokenization choices and single-thread deterministic SGD vs multi-thread Hogwild!.",
        "  - Uncontrolled factors: Official C++ ran on Windows host and PyTorch ran in WSL2; wall-clock ratios reflect both language/framework and OS/measurement-boundary differences.",
    ]
    (out_dir / "comparison_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantitative comparison across official and PyTorch models")
    parser.add_argument("--registry", default="outputs/pytorch_runs.csv")
    parser.add_argument("--selection-lock", default="configs/pytorch_selection.json")
    parser.add_argument("--official-summary", default="outputs/runs/official_final/final_summary.json")
    parser.add_argument("--e09-summary", default="outputs/runs/bucket_sweep/bucket_sweep_summary.json")
    parser.add_argument("--test", default="data/processed/test.jsonl")
    parser.add_argument("--val", default="data/processed/validation.jsonl")
    parser.add_argument("--data-manifest", default="data/processed/data_manifest.json")
    parser.add_argument("--out", default="outputs/summary")
    args = parser.parse_args()

    res = run_compare(
        registry_path=Path(args.registry),
        lock_path=Path(args.selection_lock),
        official_summary_path=Path(args.official_summary),
        test_path=Path(args.test),
        out_dir=Path(args.out),
        data_manifest_path=Path(args.data_manifest),
        e09_summary_path=Path(args.e09_summary),
        val_path=Path(args.val),
    )
    print(json.dumps({"experiments": list(res["aggregates"].keys()), "paired": res["paired_e07_minus_e06"], "pytorch_vs_official": res["pytorch_vs_official"], "charts": res["charts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
