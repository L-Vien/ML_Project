# -*- coding: utf-8 -*-
"""
Integration tests against official fastText v0.9.2 C++ feature oracle (B07 - Q05).

Verifies bit-for-bit parity of token_hashes_u32, tokens_kept,
tokens_used_for_word_ngrams, and ordered feature_ids (with repetitions)
across all probes in manifests/a_oracle.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from minifasttext.features import encode_features
from minifasttext.hashing import fnv1a_32_fasttext
from minifasttext.vocab import EOS_TOKEN, Vocabulary, compute_vocab_checksum, tokenize_canonical

ROOT = Path(__file__).resolve().parents[2]


def _oracle_path() -> Path:
    override = os.environ.get("FASTTEXT_QA_ORACLE")
    return Path(override) if override else (ROOT / "manifests" / "a_oracle.jsonl")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_b07_oracle_fixture_checksums_and_bit_for_bit_feature_parity():
    oracle_path = _oracle_path()
    assert oracle_path.exists(), f"Missing oracle file: {oracle_path}"
    rows = [
        json.loads(line)
        for line in oracle_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 9

    for row in rows:
        train_path = ROOT / row["train_fixture"]
        probe_path = ROOT / row["probe_fixture"]
        assert _sha256(train_path) == row["train_sha256"]
        assert _sha256(probe_path) == row["probe_sha256"]

        word_to_id = {str(k): int(v) for k, v in row["vocab_mapping"].items()}
        min_count = int(row["min_count"])
        vocab = Vocabulary(
            word_to_id=word_to_id,
            min_count=min_count,
            eos_token=EOS_TOKEN,
            checksum=compute_vocab_checksum(word_to_id, min_count, EOS_TOKEN),
        )
        assert vocab.nwords == int(row["nwords"])

        text = str(row["text"])
        ngram_tokens = tokenize_canonical(text, eos_token=EOS_TOKEN)
        kept_tokens = [tok for tok in ngram_tokens if vocab.get_id(tok) >= 0]
        hashes_u32 = [fnv1a_32_fasttext(tok) for tok in ngram_tokens]
        feature_ids = encode_features(
            text=text,
            vocab=vocab,
            word_ngrams=int(row["word_ngrams"]),
            bucket=int(row["bucket"]),
        )

        sid = row["sample_id"]
        assert kept_tokens == row["tokens_kept"], f"tokens_kept mismatch at {sid}"
        assert ngram_tokens == row["tokens_used_for_word_ngrams"], (
            f"tokens_used_for_word_ngrams mismatch at {sid}"
        )
        assert hashes_u32 == row["token_hashes_u32"], (
            f"token_hashes_u32 mismatch at {sid}"
        )
        assert feature_ids == row["feature_ids"], (
            f"feature_ids mismatch at {sid}: got {feature_ids}, expected {row['feature_ids']}"
        )
