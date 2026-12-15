"""Verify the data contract and run a small official fastText smoke test."""

import csv
import json
import subprocess
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from prepare_ag_news import PROCESSED, RAW, ROOT, normalize, sha256


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_data():
    manifest = json.loads((PROCESSED / "data_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["raw_sha256"].items():
        check(sha256(ROOT / name) == expected, f"Raw checksum mismatch: {name}")
    check(sha256(PROCESSED / "label_map.json") == manifest["label_map_sha256"], "Label map checksum mismatch")

    memberships = {}
    expected_per_class = {"train_full": 30000, "train_fit": 27000, "validation": 3000, "test": 1900}
    check(set(manifest["splits"]) == set(expected_per_class), "Unexpected splits")
    for split, info in manifest["splits"].items():
        for name, expected in info["files"].items():
            check(sha256(ROOT / name) == expected, f"Processed checksum mismatch: {name}")
        counts = Counter()
        order = []
        with (
            (PROCESSED / f"{split}.jsonl").open(encoding="utf-8") as records,
            (PROCESSED / f"{split}.ids.txt").open(encoding="utf-8") as ids,
            (PROCESSED / f"{split}.fasttext.txt").open(encoding="utf-8") as lines,
        ):
            for record, sample_id, line in zip_longest(records, ids, lines):
                check(None not in (record, sample_id, line), f"Different file lengths: {split}")
                row = json.loads(record)
                check(row["sample_id"] + "\n" == sample_id and row["split"] == split, f"ID or split mismatch: {row}")
                check(line == f"__label__{row['label']} {row['text']}\n", f"Text or label mismatch: {sample_id}")
                order.append(row["sample_id"])
                counts[row["label"]] += 1
        check(counts == {label: expected_per_class[split] for label in range(4)}, f"Unexpected class counts: {counts}")
        check(len(order) == len(set(order)) == info["rows"], f"Invalid row count or duplicate IDs: {split}")
        memberships[split] = set(order)
        if split == "test":
            check(order == [f"ag_test_{i:06d}" for i in range(7600)], "Test order differs from source order")
            with (RAW / "test.csv").open(encoding="utf-8-sig", newline="") as raw, (PROCESSED / "test.jsonl").open(encoding="utf-8") as records:
                for source, record in zip_longest(csv.reader(raw), records):
                    check(None not in (source, record), "Test raw and JSONL have different lengths")
                    label, title, description = source
                    row = json.loads(record)
                    check(row["label"] == int(label) - 1 and row["text"] == normalize(title, description), "Test differs from source")
        print(f"{split}: {len(order)} rows, aligned JSONL/fastText/IDs, counts={dict(sorted(counts.items()))}")
    check(memberships["train_fit"].isdisjoint(memberships["validation"]), "Training and validation overlap by ID")
    check(memberships["train_fit"] | memberships["validation"] == memberships["train_full"], "Split does not partition original train")
    check(memberships["train_full"].isdisjoint(memberships["test"]), "Train and test overlap by ID")
    print(f"Distinct normalized text overlap: {manifest['exact_normalized_text_overlap']}")


def run_smoke():
    fixture = Path("data/fixtures/classification_smoke")
    out = ROOT / "artifacts" / "classification_smoke"
    out.mkdir(parents=True, exist_ok=True)
    from experiments.export_fasttext_oracle import build_fasttext
    reference = json.loads((ROOT / "manifests/official_reference.json").read_text(encoding="utf8"))
    executable = str(build_fasttext(reference))
    model = "artifacts/classification_smoke/smoke"
    held_out = fixture / "test.fasttext.txt"

    def run(name, *args):
        command = [executable, *map(str, args)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", check=False)
        (out / f"{name}.log").write_text(
            f"$ {subprocess.list2cmdline(command)}\nexit={result.returncode}\n"
            f"[stdout]\n{result.stdout}\n[stderr]\n{result.stderr}", encoding="utf-8",
        )
        result.check_returncode()
        return result.stdout

    run("train", "supervised", "-input", fixture / "train.fasttext.txt", "-output", model,
        "-dim", 10, "-epoch", 40, "-lr", 0.5, "-wordNgrams", 2, "-bucket", 1000,
        "-minCount", 1, "-minn", 0, "-maxn", 0, "-loss", "softmax", "-thread", 1, "-seed", 42)
    check((ROOT / f"{model}.bin").stat().st_size > 0, "Missing or empty smoke model")
    predictions = run("predict", "predict", f"{model}.bin", held_out).splitlines()
    truths = [line.split()[0] for line in (ROOT / held_out).read_text(encoding="utf-8").splitlines()]
    check(len(predictions) == len(truths) == 8, "Unexpected number of smoke predictions")
    label_ids = {f"__label__{label}": label for label in range(4)}
    check(all(label in label_ids for label in predictions), "Smoke prediction outside the label domain")
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run_id", "sample_id", "y_true", "y_pred"])
        for index, (truth, prediction) in enumerate(zip(truths, predictions)):
            writer.writerow(["classification-smoke", f"smoke_test_{index:02d}", label_ids[truth], label_ids[prediction]])
    correct = sum(truth == prediction for truth, prediction in zip(truths, predictions))
    check(correct > 0, "Smoke model did not predict any fixture item correctly")
    print(f"Smoke test: {len(predictions)} predictions, {correct}/{len(truths)} correct on synthetic fixture")


if __name__ == "__main__":
    verify_data()
    run_smoke()
