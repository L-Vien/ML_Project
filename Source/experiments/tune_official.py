"""Verify or run the official validation grid for E01 through E04."""

import argparse
import subprocess
import sys

import sklearn

from evaluation.evaluate import evaluate_files
from experiments.export_fasttext_oracle import build_fasttext
from experiments.run_baseline import (
    CONFIG as BASELINE_CONFIG,
    DATA,
    ROOT,
    RUNS,
    MODEL_OUTPUT_NAMES,
    build_estimators,
    load_pilot_data,
    log,
    read_json,
    sha256,
    write_json,
)
from experiments.run_official import CONFIG as FASTTEXT_CONFIG, check_fasttext_inputs


GRID = ROOT / "configs/official_tuning.json"
VALIDATION_RUNS = RUNS / "official_validation"
GOLD = DATA / "validation.jsonl"
SCORE_FIELDS = ("n_samples", "accuracy", "macro_f1", "per_class_f1", "confusion_matrix")


def candidate_result(path, expected, parameter, value, source):
    metadata = read_json(path / "run_metadata.json")
    for key, expected_value in expected.items():
        if metadata.get(key) != expected_value:
            raise ValueError(f"{path.name}: metadata field {key!r} differs from the tuning configuration")

    saved = read_json(path / "metrics.json")
    scores = evaluate_files(GOLD, path / "predictions.csv", expected_split="validation")
    if (
        scores["run_id"] != metadata["run_id"]
        or scores["n_samples"] != expected["rows"]["validation"]
        or any(scores[field] != saved[field] for field in SCORE_FIELDS)
    ):
        raise ValueError(f"{path.name}: saved metrics or run ID differs from re-evaluation")

    warnings = metadata.get("convergence_warnings", [])
    return {
        "experiment": expected["experiment"],
        "parameter": parameter,
        "value": value,
        "source": source,
        "run_id": scores["run_id"],
        "run_dir": path.relative_to(ROOT).as_posix(),
        "n_samples": scores["n_samples"],
        "correct": sum(row[i] for i, row in enumerate(scores["confusion_matrix"])),
        "accuracy": scores["accuracy"],
        "macro_f1": scores["macro_f1"],
        "eligible": not warnings,
        "convergence_warnings": warnings,
        "configuration": {key: metadata[key] for key in
                          ("classifier", "vectorizer", "vectorizer_options", "options") if key in metadata},
        "timings": metadata.get("timing_seconds", metadata.get("timings_and_memory")),
        "artifact_sizes_bytes": metadata.get("artifact_sizes_bytes", {}),
    }


def select_candidates(results):
    selected = {}
    for experiment in dict.fromkeys(row["experiment"] for row in results):
        eligible = [row for row in results if row["experiment"] == experiment and row["eligible"]]
        if not eligible:
            raise ValueError(f"{experiment}: no eligible result. Inspect convergence warnings in tuning_summary.json.")
        selected[experiment] = max(
            eligible, key=lambda row: (row["correct"], row["macro_f1"], -row["value"])
        )
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Verify inputs and list jobs without fitting (default)")
    mode.add_argument("--run", action="store_true", help="Train pending jobs and write the selection lock")
    args = parser.parse_args()

    data, jsonl_hashes = load_pilot_data()
    manifest = read_json(DATA / "data_manifest.json")
    fasttext_hashes = check_fasttext_inputs(data, manifest)
    rows = {split: len(records) for split, records in data.items()}
    del data
    reference = read_json(ROOT / "manifests/official_reference.json")
    binary_hash = sha256(build_fasttext(reference))
    baseline_config, fasttext_config = read_json(BASELINE_CONFIG), read_json(FASTTEXT_CONFIG)
    results = []
    pending = 0

    for experiment, spec in read_json(GRID).items():
        parameter = spec["parameter"]
        is_baseline = parameter == "C"
        module = "experiments.run_baseline" if is_baseline else "experiments.run_official"
        default = baseline_config["classifier"]["C"] if is_baseline else fasttext_config["common"]["lr"]
        for value in spec["values"]:
            expected = {"experiment": experiment.upper(), "rows": rows}
            if is_baseline:
                _, _, settings = build_estimators(experiment, value)
                expected.update(settings, scikit_learn_version=sklearn.__version__, data_sha256=jsonl_hashes)
            else:
                expected.update(
                    options={**fasttext_config["common"], **fasttext_config["experiments"][experiment], "lr": value},
                    fasttext_commit=reference["commit"],
                    fasttext_binary_sha256=binary_hash,
                    input_sha256={"jsonl": jsonl_hashes, "fasttext": fasttext_hashes},
                )

            name = f"{MODEL_OUTPUT_NAMES[experiment]}_{parameter.lower()}_{value:g}".replace(".", "p")
            out = VALIDATION_RUNS / name
            pilot = RUNS / f"{'' if is_baseline else 'official_'}{MODEL_OUTPUT_NAMES[experiment]}_validation"
            if out.exists():
                results.append(candidate_result(out, expected, parameter, value, "completed_tuning_run"))
                log(f"[Reuse verified run] {name}")
                continue
            if value == default and pilot.is_dir():
                try:
                    results.append(candidate_result(pilot, expected, parameter, value, "pilot"))
                except (OSError, ValueError, KeyError) as exc:
                    log(f"[Pilot not reusable] {pilot.name} ({exc})")
                else:
                    log(f"[Reuse verified pilot] {name}")
                    continue

            command = ["-m", module, experiment, f"--{parameter.lower()}", str(value),
                       "--output-dir", out.relative_to(ROOT).as_posix()]
            pending += 1
            log(f"[{'Run' if args.run else 'Pending'}] python {' '.join(command)}")
            if args.run:
                subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
                results.append(candidate_result(out, expected, parameter, value, "tuning_run"))

    if not args.run:
        log(f"Plan verified. {len(results)} reusable results, {pending} pending fits. No fitting performed.")
        return

    VALIDATION_RUNS.mkdir(parents=True, exist_ok=True)
    summary = VALIDATION_RUNS / "tuning_summary.json"
    lock = VALIDATION_RUNS / "selection_lock.json"
    write_json(summary, {"split": "validation", "results": results})
    selected = select_candidates(results)
    write_json(lock, {
        "fit_split": "train_fit",
        "score_split": "validation",
        "selection_rule": "Exclude convergence warnings, then rank by correct count, macro-F1 and smaller parameter.",
        "summary": summary.relative_to(ROOT).as_posix(),
        "selected": selected,
    })
    for experiment, row in selected.items():
        log(f"Selected {experiment}: {row['parameter']}={row['value']:g} (accuracy {row['accuracy']:.4%})")
    log(f"Selection lock: {lock}")


if __name__ == "__main__":
    main()
