"""Run an E01/E02 pilot on the prepared AG News train_fit and validation splits."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
import warnings

import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evaluation.evaluate import LABELS, evaluate_files


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
CONFIG = ROOT / "configs/baselines.json"
RUNS = ROOT / "outputs/runs"
MODEL_OUTPUT_NAMES = {"e01": "count_logreg", "e02": "tfidf_logreg", "e03": "unigram", "e04": "bigram"}

VECTORIZERS = {"e01": CountVectorizer, "e02": TfidfVectorizer}


def log(message):
    print(message, flush=True)


@contextmanager
def report_progress(stage, interval_seconds=30):
    start = perf_counter()
    finished = Event()
    log(f"{stage}...")

    def report_elapsed():
        while not finished.wait(interval_seconds):
            log(f"  Still running: {stage} ({perf_counter() - start:.0f}s elapsed)")

    reporter = Thread(target=report_elapsed, daemon=True)
    reporter.start()
    try:
        yield
    finally:
        finished.set()
        reporter.join()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
        return digest.hexdigest()


def load_split(path, split, expected_rows, expected_classes):
    rows = []
    seen_ids = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            sample_id = row["sample_id"]
            if (
                not isinstance(sample_id, str)
                or not sample_id
                or sample_id != sample_id.strip()
                or sample_id in seen_ids
                or row["split"] != split
                or not isinstance(row["text"], str)
                or type(row["label"]) is not int
                or row["label"] not in LABELS
            ):
                raise ValueError(f"Invalid or duplicate record in {path}:{line_number}")
            seen_ids.add(sample_id)
            rows.append(row)

    counts = Counter(str(row["label"]) for row in rows)
    if len(rows) != expected_rows or counts != expected_classes:
        raise ValueError(f"Unexpected row counts or class distribution in {path}")
    return rows


def load_verified_data(fit_split, score_split):
    contract = read_json(ROOT / "manifests/contract_v1.json")
    manifest = read_json(DATA / "data_manifest.json")
    label_map = read_json(DATA / "label_map.json")
    protocol = contract["split_protocol"]
    if (
        manifest["dataset"] != contract["dataset"]
        or manifest["preprocessing_version"] != contract["preprocessing_version"]
        or manifest["split"]["method"] != protocol["method"]
        or manifest["split"]["seed"] != protocol["split_seed"]
        or manifest["split"]["validation_fraction"] != protocol["validation_fraction"]
        or label_map != contract["label_map"]
        or label_map != manifest["label_map"]
    ):
        raise ValueError("Dataset manifest or label mapping differs from the dataset contract")

    data = {}
    hashes = {}
    for split in (fit_split, score_split):
        path = DATA / f"{split}.jsonl"
        info = manifest["splits"][split]
        log(f"Checking {path.name} against the manifest...")
        hashes[split] = sha256(path)
        if hashes[split] != info["files"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Checksum mismatch for {path}. Rebuild the prepared data.")
        data[split] = load_split(path, split, protocol[f"{split}_rows"], info["class_counts"])
        log(f"  {split}: {len(data[split]):,} records verified.")

    if {row["sample_id"] for row in data[fit_split]}.intersection(
        row["sample_id"] for row in data[score_split]
    ):
        raise ValueError(f"{fit_split} and {score_split} contain overlapping sample IDs")
    return data, hashes


def load_pilot_data():
    return load_verified_data("train_fit", "validation")


def build_estimators(experiment, c=None):
    config = read_json(CONFIG)
    vectorizer_options = config["vectorizers"][experiment]
    recorded_options = dict(
        vectorizer_options, tokenizer="str.split", token_pattern=None, lowercase=False
    )
    vectorizer = VECTORIZERS[experiment](
        **dict(recorded_options, tokenizer=str.split, ngram_range=tuple(vectorizer_options["ngram_range"]))
    )
    classifier_options = config["classifier"].copy()
    if c is not None:
        classifier_options["C"] = c
    classifier = LogisticRegression(**classifier_options)
    settings = {"vectorizer": type(vectorizer).__name__, "vectorizer_options": recorded_options,
                "classifier": classifier_options}
    return vectorizer, classifier, settings


def fit_and_predict(
    vectorizer, classifier, train, score_rows, *, fit_split="train_fit", score_split="validation"
):
    with report_progress(f"Vectorizing {fit_split}"):
        start = perf_counter()
        train_features = vectorizer.fit_transform(row["text"] for row in train)
        vectorize_train_seconds = perf_counter() - start
    feature_count = train_features.shape[1]
    log(f"  {len(train):,} rows, {feature_count:,} features in {vectorize_train_seconds:.2f}s.")
    train_labels = [row["label"] for row in train]

    with report_progress("Training Logistic Regression"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        classifier.fit(train_features, train_labels)
        fit_seconds = perf_counter() - start
    iterations = classifier.n_iter_.tolist()
    log(f"  Fit finished in {fit_seconds:.2f}s. Solver iterations: {iterations}.")
    del train_features

    with report_progress(f"Vectorizing {score_split} with the training vocabulary"):
        start = perf_counter()
        score_features = vectorizer.transform(row["text"] for row in score_rows)
        vectorize_score_seconds = perf_counter() - start
    log(f"  {len(score_rows):,} rows in {vectorize_score_seconds:.2f}s.")
    log(f"Predicting {score_split} labels...")
    start = perf_counter()
    predictions = classifier.predict(score_features)
    predict_seconds = perf_counter() - start
    log(f"  {len(predictions):,} predictions in {predict_seconds:.2f}s.")
    convergence = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    for item in caught:
        if not issubclass(item.category, ConvergenceWarning):
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)

    return predictions, {
        "features": feature_count,
        "n_iter": iterations,
        "convergence_warnings": convergence,
        "timing_seconds": {
            "vectorize_train": vectorize_train_seconds,
            "fit_classifier": fit_seconds,
            f"vectorize_{score_split}": vectorize_score_seconds,
            "predict": predict_seconds,
        },
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def write_results(
    out, run_id, score_rows, predictions, gold_path, metadata, extra_artifacts=(),
    *, expected_split="validation",
):
    if len(predictions) != len(score_rows):
        raise ValueError(f"Prediction count differs from the {expected_split} size")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as directory:
        pending = Path(directory)
        pred_path = pending / "predictions.csv"
        log(f"Writing {len(predictions):,} predictions to CSV...")
        with pred_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run_id", "sample_id", "y_true", "y_pred"])
            for record, prediction in zip(score_rows, predictions):
                writer.writerow([run_id, record["sample_id"], record["label"], int(prediction)])

        log("Scoring predictions with the shared evaluator...")
        metrics = evaluate_files(gold_path, pred_path, expected_split=expected_split)
        metrics["pred_path"] = str(out / pred_path.name)
        write_json(pending / "metrics.json", metrics)
        write_json(pending / "run_metadata.json", metadata)
        for artifact in extra_artifacts:
            move(artifact, pending / artifact.name)
        pending.rename(out)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=VECTORIZERS)
    parser.add_argument("--c", type=float, help="Override Logistic Regression C for this run")
    parser.add_argument("--check-data", action="store_true", help="Validate inputs and configuration without fitting")
    parser.add_argument("--output-dir", type=Path, help="New directory for output artifacts")
    args = parser.parse_args()
    if args.c is not None and (not math.isfinite(args.c) or args.c <= 0):
        parser.error("--c must be a positive finite number")
    out = (args.output_dir or RUNS / f"{MODEL_OUTPUT_NAMES[args.experiment]}_validation").resolve()
    if not args.check_data and out.exists():
        parser.error(f"Output directory already exists: {out}. Use --output-dir for a new run.")

    started = perf_counter()
    vectorizer, classifier, settings = build_estimators(args.experiment, args.c)
    log(f"{args.experiment.upper()}: {settings['vectorizer']} + Logistic Regression (C={classifier.C}).")
    data, hashes = load_pilot_data()
    train, validation = data["train_fit"], data["validation"]
    if args.check_data:
        log("Checksums, schema, labels, split membership and configuration verified. No fitting performed.")
        return

    predictions, stats = fit_and_predict(vectorizer, classifier, train, validation)
    run_id = out.name
    metrics = write_results(out, run_id, validation, predictions, DATA / "validation.jsonl", {
        "run_id": run_id,
        "experiment": args.experiment.upper(),
        "scikit_learn_version": sklearn.__version__,
        "data_sha256": hashes,
        "rows": {"train_fit": len(train), "validation": len(validation)},
        **settings,
        **stats,
    })
    for warning in stats["convergence_warnings"]:
        log(f"Convergence warning: {warning}")
    log(f"Validation accuracy: {metrics['accuracy_pct']}% | macro-F1: {metrics['macro_f1']:.6f}")
    log(f"Total elapsed: {perf_counter() - started:.2f}s")
    log(f"Artifacts: {out}")


if __name__ == "__main__":
    main()
