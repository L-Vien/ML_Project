"""Refit the locked E01-E04 configurations on train_full and score test."""

import argparse
from statistics import mean, stdev

import sklearn

from evaluation.evaluate import evaluate_files
from experiments.export_fasttext_oracle import build_fasttext
from experiments.run_baseline import (
    DATA, ROOT, RUNS, build_estimators, fit_and_predict, load_verified_data,
    log, read_json, sha256, write_json, write_results,
)
from experiments.run_fasttext import CONFIG as FASTTEXT_CONFIG, check_fasttext_inputs, run_pilot
from experiments.tune_day4 import GRID, SCORE_FIELDS, select_candidates


CONFIG = ROOT / "configs/day5_final.json"
FIT_SPLIT = "train_full"
SCORE_SPLIT = "test"
GOLD = DATA / f"{SCORE_SPLIT}.jsonl"
OUT = RUNS / "day5"


def load_locked_selection(path):
    if path.name == "final_models.json":
        return read_json(path)["selected"]
    lock = read_json(path)
    summary = read_json(ROOT / lock["summary"])
    grid = read_json(GRID)
    results = summary["results"]
    expected = {(name.upper(), spec["parameter"], value)
                for name, spec in grid.items() for value in spec["values"]}
    actual = {(row["experiment"], row["parameter"], row["value"]) for row in results}
    if (
        lock["fit_split"] != "train_fit"
        or lock["score_split"] != "validation"
        or summary["split"] != "validation"
        or actual != expected
        or len(results) != len(expected)
        or lock["selected"] != select_candidates(results)
    ):
        raise ValueError("Day 4 selection lock does not match the complete validation grid")
    return lock["selected"]


def prepare_jobs(selected, seeds, lock_path, jsonl_hashes, fasttext_hashes, rows, reference, binary_hash):
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(seed) is not int for seed in seeds):
        raise ValueError("Day 5 requires three distinct integer seeds for E03/E04")
    fasttext_config = read_json(FASTTEXT_CONFIG)
    for experiment, selection in sorted(selected.items()):
        name = experiment.lower()
        baseline = experiment in ("E01", "E02")
        source = selection.get("source_metadata") or read_json(ROOT / selection["run_dir"] / "run_metadata.json")
        common = {
            "experiment": experiment,
            "fit_split": FIT_SPLIT,
            "score_split": SCORE_SPLIT,
            "selected_on_validation": {
                "parameter": selection["parameter"],
                "value": selection["value"],
                "run_id": selection["run_id"],
                "lock_path": lock_path.relative_to(ROOT).as_posix(),
            },
            "rows": rows,
        }
        if baseline:
            _, _, settings = build_estimators(name, selection["value"])
            if settings != selection["configuration"]:
                raise ValueError(f"{experiment}: baseline settings or scikit-learn differ from the selected run")
            yield f"{name}-final", {
                **common, **settings, "scikit_learn_version": sklearn.__version__, "data_sha256": jsonl_hashes,
            }
        else:
            options = selection["configuration"]["options"]
            expected = {**fasttext_config["common"], **fasttext_config["experiments"][name], "lr": selection["value"]}
            if (
                options != expected
                or source["fasttext_commit"] != reference["commit"]
                or (not selection.get("source_metadata") and source["fasttext_binary_sha256"] != binary_hash)
            ):
                raise ValueError(f"{experiment}: fastText settings or executable differ from the selected run")
            for seed in seeds:
                yield f"{name}-final-seed{seed}", {
                    **common,
                    "options": {**options, "seed": seed},
                    "fasttext_tag": reference["tag"],
                    "fasttext_commit": reference["commit"],
                    "fasttext_binary_sha256": binary_hash,
                    "input_sha256": {"jsonl": jsonl_hashes, "fasttext": fasttext_hashes},
                }


def verified_result(out, expected):
    metadata = read_json(out / "run_metadata.json")
    if metadata.get("run_id") != out.name or any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{out.name}: existing output has a different configuration or input")

    saved = read_json(out / "metrics.json")
    scores = evaluate_files(GOLD, out / "predictions.csv", expected_split=SCORE_SPLIT)
    if scores["run_id"] != out.name or any(saved[key] != scores[key] for key in SCORE_FIELDS):
        raise ValueError(f"{out.name}: existing output differs from re-evaluation")
    for name, size in metadata.get("artifact_sizes_bytes", {}).items():
        if (out / name).stat().st_size != size:
            raise ValueError(f"{out.name}: size mismatch for {name}")
    return {
        "run_id": out.name,
        "run_dir": out.relative_to(ROOT).as_posix(),
        "experiment": metadata["experiment"],
        "seed": metadata.get("options", {}).get("seed"),
        "selected_on_validation": metadata["selected_on_validation"],
        **{key: scores[key] for key in SCORE_FIELDS},
        "timings": metadata.get("timing_seconds", metadata.get("timings_and_memory")),
        "convergence_warnings": metadata.get("convergence_warnings", []),
    }


def aggregate(results):
    summary = {}
    for experiment in sorted({row["experiment"] for row in results}):
        runs = [row for row in results if row["experiment"] == experiment]
        stats = {"runs": len(runs)}
        for metric in ("accuracy", "macro_f1"):
            values = [row[metric] for row in runs]
            stats[f"{metric}_mean"] = mean(values)
            stats[f"{metric}_sample_std"] = stdev(values) if len(values) > 1 else None
        summary[experiment] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Verify inputs and list jobs without fitting (default)")
    mode.add_argument("--run", action="store_true", help="Refit pending models and evaluate on test")
    args = parser.parse_args()

    config = read_json(CONFIG)
    lock_path = ROOT / config["selection_lock"]
    selected = load_locked_selection(lock_path)
    data, jsonl_hashes = load_verified_data(FIT_SPLIT, SCORE_SPLIT)
    fasttext_hashes = check_fasttext_inputs(data, read_json(DATA / "data_manifest.json"))
    rows = {split: len(records) for split, records in data.items()}
    reference = read_json(ROOT / "manifests/official_reference.json")
    binary = build_fasttext(reference)
    jobs = list(prepare_jobs(
        selected, config["fasttext_seeds"], lock_path, jsonl_hashes, fasttext_hashes,
        rows, reference, sha256(binary),
    ))

    existing = {}
    for run_id, expected in jobs:
        out = OUT / run_id
        if out.exists():
            existing[run_id] = verified_result(out, expected)
        choice = expected["selected_on_validation"]
        seed = expected.get("options", {}).get("seed")
        log(f"[{'Verified result' if run_id in existing else 'Pending'}] "
            f"{run_id} | {choice['parameter']}={choice['value']:g}"
            + (f" | seed={seed}" if seed is not None else ""))

    if not args.run:
        log(f"Plan verified. {len(jobs) - len(existing)} pending fits. No fitting performed.")
        return

    results = []
    for run_id, expected in jobs:
        if run_id in existing:
            results.append(existing[run_id])
            continue
        out = OUT / run_id
        log(f"Running {run_id} on {FIT_SPLIT} -> {SCORE_SPLIT}...")
        if "classifier" in expected:
            vectorizer, classifier, _ = build_estimators(expected["experiment"].lower(), expected["classifier"]["C"])
            predictions, stats = fit_and_predict(
                vectorizer, classifier, data[FIT_SPLIT], data[SCORE_SPLIT],
                fit_split=FIT_SPLIT, score_split=SCORE_SPLIT,
            )
            write_results(out, run_id, data[SCORE_SPLIT], predictions, GOLD,
                          {**expected, "run_id": run_id, **stats}, expected_split=SCORE_SPLIT)
        else:
            run_pilot(binary, expected["options"], DATA / f"{FIT_SPLIT}.fasttext.txt",
                      DATA / f"{SCORE_SPLIT}.fasttext.txt", GOLD, data[SCORE_SPLIT],
                      out, expected, score_split=SCORE_SPLIT)
        result = verified_result(out, expected)
        results.append(result)
        log(f"  Test accuracy: {result['accuracy']:.4%} | Macro-F1: {result['macro_f1']:.6f}")
        for warning in result["convergence_warnings"]:
            log(f"  Convergence warning: {warning}")

    summary = OUT / "final_summary.json"
    grouped = aggregate(results)
    write_json(summary, {"fit_split": FIT_SPLIT, "score_split": SCORE_SPLIT, "results": results, "summary": grouped})
    for experiment, stats in grouped.items():
        deviation = stats["accuracy_sample_std"]
        spread = "" if deviation is None else f" +/- {deviation * 100:.4f} percentage points"
        log(f"{experiment}: test accuracy {stats['accuracy_mean']:.4%}{spread}, runs={stats['runs']}")
    log(f"Final summary: {summary}")


if __name__ == "__main__":
    main()
