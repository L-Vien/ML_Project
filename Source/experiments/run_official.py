"""Run an E03/E04 official fastText pilot on AG News train_fit and validation."""

import argparse
import math
import os
import subprocess
from contextlib import nullcontext
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil

from evaluation.evaluate import LABELS
from experiments.export_fasttext_oracle import build_fasttext
from experiments.run_baseline import (
    DATA, ROOT, RUNS, MODEL_OUTPUT_NAMES, load_pilot_data, log, read_json, report_progress, sha256,
    write_results,
)


CONFIG = ROOT / "configs/official_models.json"
MEMORY_SAMPLE_SECONDS = 0.05
LABEL_PREFIXES = {f"__label__{label}": label for label in LABELS}


def check_fasttext_inputs(data, manifest):
    """Verify the fastText serialization and its exact row order against JSONL."""
    hashes = {}
    for split, records in data.items():
        path = DATA / f"{split}.fasttext.txt"
        expected_hash = manifest["splits"][split]["files"][path.relative_to(ROOT).as_posix()]
        hashes[split] = sha256(path)
        if hashes[split] != expected_hash:
            raise ValueError(f"Checksum mismatch for {path}. Rebuild the prepared data.")

        with path.open(encoding="utf-8") as stream:
            for index, (row, line) in enumerate(zip_longest(records, stream), 1):
                if row is None or line != f"__label__{row['label']} {row['text']}\n":
                    raise ValueError(f"FastText/JSONL row alignment mismatch in {path}:{index}")
        log(f"  {path.name}: {len(records):,} lines aligned with JSONL.")
    return hashes


def run_measured(command, directory, stdout_path, stderr_path=None):
    """Run fastText and measure elapsed time and the child's observed peak RAM."""
    start = perf_counter()
    peak_bytes = 0
    stderr_stream = stderr_path.open("wb") if stderr_path else nullcontext(subprocess.STDOUT)
    with stdout_path.open("wb") as stdout:
        with stderr_stream as stderr:
            with subprocess.Popen(
                list(map(str, command)), cwd=directory, stdout=stdout,
                stderr=stderr,
            ) as process:
                try:
                    try:
                        child = psutil.Process(process.pid)
                    except psutil.NoSuchProcess:
                        child = None
                    while True:
                        if child is not None:
                            try:
                                memory = child.memory_info()
                                peak_bytes = max(peak_bytes, getattr(memory, "peak_wset", memory.rss))
                            except psutil.Error:
                                child = None
                        try:
                            process.wait(timeout=MEMORY_SAMPLE_SECONDS)
                            break
                        except subprocess.TimeoutExpired:
                            pass
                except BaseException:
                    process.kill()
                    raise

    if process.returncode:
        log_path = stderr_path or stdout_path
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:].strip()
        raise RuntimeError(f"fastText exited with code {process.returncode}\n{tail}")
    return {"seconds": perf_counter() - start, "peak_memory_bytes": peak_bytes or None}


def read_predictions(path, expected_rows):
    labels = path.read_text(encoding="utf-8").splitlines()
    if len(labels) != expected_rows:
        raise ValueError(f"Expected {expected_rows} predictions, got {len(labels)}")
    predictions = []
    for index, label in enumerate(labels, 1):
        if label.strip() not in LABEL_PREFIXES:
            raise ValueError(f"Invalid fastText label on prediction line {index}: {label!r}")
        predictions.append(LABEL_PREFIXES[label.strip()])
    return predictions


def run_pilot(
    binary, options, train_path, score_path, gold_path, score_rows, out, metadata,
    *, score_split="validation",
):
    if out.exists():
        raise FileExistsError(f"Output path already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-fasttext-", dir=out.parent) as directory:
        work = Path(directory)
        train_log = work / "train.log"
        prediction_log = work / "predict.log"
        raw_predictions = work / "predictions.fasttext.txt"
        train_command = [str(binary), "supervised", "-input", str(train_path), "-output", "model"]
        for key, value in options.items():
            train_command.extend([f"-{key}", str(value)])
        predict_command = [str(binary), "predict", "model.bin", str(score_path), "1"]

        with report_progress("Training official fastText"):
            train = run_measured(train_command, work, train_log)
        log(f"  fastText supervised finished in {train['seconds']:.2f}s.")
        if train["peak_memory_bytes"] is not None:
            log(f"  Training process peak observed memory: {train['peak_memory_bytes'] / (1024 ** 2):.1f} MiB.")
        with report_progress(f"Predicting {score_split} labels"):
            predict = run_measured(predict_command, work, raw_predictions, prediction_log)
        predictions = read_predictions(raw_predictions, len(score_rows))
        log(f"  {len(predictions):,} predictions in {predict['seconds']:.2f}s.")

        model = work / "model.bin"
        vectors = work / "model.vec"
        return write_results(out, out.name, score_rows, predictions, gold_path, {
            **metadata,
            "run_id": out.name,
            "options": options,
            "commands": {"supervised": train_command, "predict": predict_command},
            "timings_and_memory": {"supervised": train, "predict": predict},
            "peak_memory_method": (
                "Windows peak working set queried while process is live"
                if os.name == "nt" else "maximum sampled process RSS"
            ),
            "memory_poll_seconds": MEMORY_SAMPLE_SECONDS,
            "artifact_sizes_bytes": {file.name: file.stat().st_size for file in (model, vectors)},
        }, extra_artifacts=(model, vectors, train_log, prediction_log, raw_predictions),
            expected_split=score_split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    config = read_json(CONFIG)
    parser.add_argument("experiment", choices=config["experiments"])
    parser.add_argument("--lr", type=float, help="Override the initial learning rate for this run")
    parser.add_argument("--check-data", action="store_true", help="Verify inputs and build the binary without training")
    parser.add_argument("--output-dir", type=Path, help="New directory for output artifacts")
    args = parser.parse_args()
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be a positive finite number")
    out = (args.output_dir or RUNS / f"official_{MODEL_OUTPUT_NAMES[args.experiment]}_validation").resolve()
    if not args.check_data and out.exists():
        parser.error(f"Output directory already exists: {out}. Use --output-dir for a new run.")

    options = {**config["common"], **config["experiments"][args.experiment]}
    if args.lr is not None:
        options["lr"] = args.lr
    log(f"{args.experiment.upper()}: official fastText | {options}")
    data, jsonl_hashes = load_pilot_data()
    manifest = read_json(DATA / "data_manifest.json")
    fasttext_hashes = check_fasttext_inputs(data, manifest)
    reference = read_json(ROOT / "manifests/official_reference.json")
    binary = build_fasttext(reference)
    log(f"Verified fastText {reference['tag']} checkout and built CLI at {binary}.")
    if args.check_data:
        log("AG News inputs and official CLI are ready. No fitting performed.")
        return

    metrics = run_pilot(
        binary, options, DATA / "train_fit.fasttext.txt", DATA / "validation.fasttext.txt",
        DATA / "validation.jsonl", data["validation"], out, {
            "experiment": args.experiment.upper(),
            "fasttext_tag": reference["tag"],
            "fasttext_commit": reference["commit"],
            "fasttext_binary_sha256": sha256(binary),
            "input_sha256": {"jsonl": jsonl_hashes, "fasttext": fasttext_hashes},
            "rows": {split: len(records) for split, records in data.items()},
        },
    )
    log(f"Validation accuracy: {metrics['accuracy_pct']}% | macro-F1: {metrics['macro_f1']:.6f}")
    log(f"Artifacts: {out}")


if __name__ == "__main__":
    main()
