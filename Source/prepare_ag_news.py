"""Prepare the project's stratified AG News split from the original CSV archive."""

import csv
import hashlib
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import sklearn
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARCHIVE = RAW / "ag_news_csv.tar.gz"
SOURCE = "https://drive.usercontent.google.com/download?id=0Bz8a_Dbh9QhbUDNpeUdjb0wxRms&export=download&confirm=t"
LABELS = ["World", "Sports", "Business", "Sci/Tech"]
SEED = 42


def sha256(path):
    with path.open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
        return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_rows(archive, source_split):
    name = f"{source_split}.csv"
    path = RAW / name
    with archive.extractfile(f"ag_news_csv/{name}") as source:
        raw = source.read()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing raw file differs from archive: {path}")
    else:
        path.write_bytes(raw)

    rows = []
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        for index, (raw_label, title, description) in enumerate(csv.reader(stream, strict=True)):
            label = int(raw_label) - 1
            if label not in range(len(LABELS)):
                raise ValueError(f"Unexpected label at {name}, record {index}: {raw_label}")
            text = normalize(title, description)
            rows.append({"sample_id": f"ag_{source_split}_{index:06d}", "text": text, "label": label})
    return rows


def normalize(title, description):
    text = f"{title} {description}".lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = " ".join(text.replace("\x00", " ").split())
    # fastText treats this prefix as a label and </s> as an end-of-line token.
    return " ".join(
        f"text_{token}" if token.startswith("__label__") or token == "</s>" else token
        for token in text.split()
    )


def export(split, rows, expected_per_class):
    counts = Counter(row["label"] for row in rows)
    if counts != {label: expected_per_class for label in range(len(LABELS))}:
        raise ValueError(f"Unexpected class counts for {split}: {counts}")
    paths = [PROCESSED / f"{split}.{suffix}" for suffix in ("jsonl", "fasttext.txt", "ids.txt")]
    with (
        paths[0].open("w", encoding="utf-8", newline="\n") as records,
        paths[1].open("w", encoding="utf-8", newline="\n") as fasttext,
        paths[2].open("w", encoding="utf-8", newline="\n") as ids,
    ):
        for row in rows:
            records.write(json.dumps({**row, "split": split}, ensure_ascii=False) + "\n")
            fasttext.write(f"__label__{row['label']} {row['text']}\n")
            ids.write(f"{row['sample_id']}\n")
    return {
        "rows": len(rows),
        "class_counts": dict(sorted(counts.items())),
        "empty_texts": sum(not row["text"] for row in rows),
        "files": {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths},
    }


def main():
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        train = load_rows(archive, "train")
        test = load_rows(archive, "test")

    fit, validation = train_test_split(
        range(len(train)), test_size=0.1, random_state=SEED,
        stratify=[row["label"] for row in train],
    )
    if set(fit) & set(validation) or len(fit) + len(validation) != len(train):
        raise ValueError("Training split membership is invalid")

    # Preserve source row order inside each split after choosing membership.
    train_fit = [train[index] for index in sorted(fit)]
    validation = [train[index] for index in sorted(validation)]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    label_map = {label: name for label, name in enumerate(LABELS)}
    write_json(PROCESSED / "label_map.json", label_map)
    splits = {
        "train_full": export("train_full", train, 30000),
        "train_fit": export("train_fit", train_fit, 27000),
        "validation": export("validation", validation, 3000),
        "test": export("test", test, 1900),
    }
    write_json(PROCESSED / "data_manifest.json", {
        "dataset": "AG News CSV (Xiang Zhang)",
        "source_url": SOURCE,
        "source_reference": "https://github.com/facebookresearch/fastText/blob/v0.9.2/classification-results.sh",
        "raw_sha256": {f"data/raw/{name}": sha256(RAW / name) for name in (ARCHIVE.name, "train.csv", "test.csv")},
        "preprocessing_version": "1",
        "preprocessing": "Join title and description; lowercase; replace HTML br tags and NUL with spaces; collapse whitespace; retain punctuation; escape reserved fastText tokens.",
        "label_map": label_map,
        "label_map_sha256": sha256(PROCESSED / "label_map.json"),
        "sample_id": "Source split plus zero-based CSV record index before split.",
        "split": {"method": "stratified train_test_split", "validation_fraction": 0.1, "seed": SEED,
                  "scikit_learn_version": sklearn.__version__, "output_order": "original source record order"},
        "exact_normalized_text_overlap": {
            "train_fit_vs_validation": len({r["text"] for r in train_fit} & {r["text"] for r in validation}),
            "train_full_vs_test": len({r["text"] for r in train} & {r["text"] for r in test}),
        },
        "splits": splits,
    })
    for split, stats in splits.items():
        print(f"{split}: {stats['rows']:,} records; class counts = {stats['class_counts']}")


if __name__ == "__main__":
    main()
