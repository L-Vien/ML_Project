# -*- coding: utf-8 -*-
"""
Integration tests for real AG News data contract (B07 - data profile).

Verifies raw/processed SHA-256 against data/processed/data_manifest.json,
split disjointness & union, line-by-line alignment across JSONL/fastText/IDs,
and strict vocab-fit-only-on-train_fit (no validation leakage).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from minifasttext.features import encode_features
from minifasttext.vocab import build_vocab

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"


def _manifest_path() -> Path:
    override = os.environ.get("FASTTEXT_QA_MANIFEST")
    return Path(override) if override else (PROCESSED / "data_manifest.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_b07_manifest_checksums_and_label_map():
    manifest_path = _manifest_path()
    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("raw_sha256", "label_map_sha256", "splits"):
        assert key in manifest, f"Manifest missing required key {key!r}: {manifest_path}"

    for rel_path, expected_hash in manifest["raw_sha256"].items():
        p = ROOT / rel_path
        assert p.exists(), f"Missing raw file: {p}"
        assert _sha256(p) == expected_hash, f"Raw checksum mismatch: {rel_path}"

    label_map_path = PROCESSED / "label_map.json"
    assert label_map_path.exists()
    assert _sha256(label_map_path) == manifest["label_map_sha256"]
    assert json.loads(label_map_path.read_text(encoding="utf-8")) == {
        "0": "World",
        "1": "Sports",
        "2": "Business",
        "3": "Sci/Tech",
    }

    for split_name, info in manifest["splits"].items():
        for rel_path, expected_hash in info["files"].items():
            p = ROOT / rel_path
            assert p.exists(), f"Missing processed file for {split_name}: {p}"
            assert _sha256(p) == expected_hash, f"Processed checksum mismatch: {rel_path}"


def test_b07_splits_disjoint_aligned_and_test_order_preserved():
    manifest_path = _manifest_path()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "splits" in manifest, f"Manifest missing 'splits': {manifest_path}"
    expected_per_class = {
        "train_full": 30000,
        "train_fit": 27000,
        "validation": 3000,
        "test": 1900,
    }
    assert set(manifest["splits"].keys()) == set(expected_per_class.keys())

    memberships: dict[str, set[str]] = {}
    for split, info in manifest["splits"].items():
        counts: Counter[int] = Counter()
        ids_order: list[str] = []

        with (
            (PROCESSED / f"{split}.jsonl").open("r", encoding="utf-8") as f_json,
            (PROCESSED / f"{split}.ids.txt").open("r", encoding="utf-8") as f_ids,
            (PROCESSED / f"{split}.fasttext.txt").open("r", encoding="utf-8") as f_ft,
        ):
            for rec_line, id_line, ft_line in zip_longest(f_json, f_ids, f_ft):
                assert None not in (rec_line, id_line, ft_line), f"Line count mismatch in {split}"
                row = json.loads(rec_line)
                sid = row["sample_id"]
                assert f"{sid}\n" == id_line
                assert row["split"] == split
                assert ft_line == f"__label__{row['label']} {row['text']}\n"
                ids_order.append(sid)
                counts[int(row["label"])] += 1

        assert len(ids_order) == len(set(ids_order)) == info["rows"]
        assert counts == {lbl: expected_per_class[split] for lbl in range(4)}
        memberships[split] = set(ids_order)

        if split == "test":
            assert ids_order == [f"ag_test_{i:06d}" for i in range(7600)]

    assert memberships["train_fit"].isdisjoint(memberships["validation"])
    assert (memberships["train_fit"] | memberships["validation"]) == memberships["train_full"]
    assert memberships["train_full"].isdisjoint(memberships["test"])


def test_b07_vocab_fit_strictly_on_train_fit_no_validation_leakage():
    train_fit_path = PROCESSED / "train_fit.jsonl"
    texts = []
    with train_fit_path.open("r", encoding="utf-8") as f:
        for line in f:
            texts.append(json.loads(line)["text"])

    vocab = build_vocab(texts, min_count=1)
    cksum_before = vocab.checksum
    nwords_before = vocab.nwords

    sentinel = "__sentinel_only_in_val_b07__"
    assert vocab.get_id(sentinel) == -1

    feats = encode_features(f"{sentinel} world", vocab, word_ngrams=1, bucket=0)
    assert vocab.get_id(sentinel) == -1
    assert vocab.nwords == nwords_before
    assert vocab.checksum == cksum_before
    assert len(feats) == 2  # 'world' + '</s>'
