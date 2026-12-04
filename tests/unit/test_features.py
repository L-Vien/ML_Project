# -*- coding: utf-8 -*-
"""
Unit tests for vocab and feature extraction (Q03 & Q04).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from minifasttext.features import encode_features
from minifasttext.vocab import EOS_TOKEN, Vocabulary, build_vocab


def test_q03_vocab_fit_only_on_train_and_inference_immutable(tmp_path: Path):
    """Q03: Validation/test sentinel words must never enter vocab or change checksum."""
    train_texts = ["world peace summit", "sports match goal"]
    val_texts = ["sentinel_only_in_val_xyz world"]

    vocab = build_vocab(train_texts, min_count=1)
    orig_nwords = vocab.nwords
    orig_checksum = vocab.checksum

    assert vocab.get_id(EOS_TOKEN) == 0
    assert vocab.get_id("world") >= 1
    assert vocab.get_id("sentinel_only_in_val_xyz") == -1

    # Encode validation text containing sentinel OOV token
    feats = encode_features(val_texts[0], vocab, word_ngrams=1, bucket=0)
    assert feats == [vocab.get_id("world"), 0]  # sentinel skipped, EOS (0) kept
    assert vocab.nwords == orig_nwords
    assert vocab.checksum == orig_checksum

    # Save & reload preserves mapping and verifies checksum
    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    loaded = Vocabulary.load(vocab_path)
    assert loaded.word_to_id == vocab.word_to_id
    assert loaded.checksum == orig_checksum


def test_q04_id0_valid_repeated_words_and_empty_policy():
    """Q04: ID 0 is preserved, repeated words repeat in bag, empty text keeps EOS."""
    vocab = build_vocab(["win match", "win"], min_count=1)
    assert vocab.get_id(EOS_TOKEN) == 0

    feats_rep = encode_features("win win win match", vocab, word_ngrams=1, bucket=0)
    win_id = vocab.get_id("win")
    match_id = vocab.get_id("match")
    assert feats_rep.count(win_id) == 3
    assert feats_rep.count(match_id) == 1
    assert feats_rep[-1] == 0  # EOS ID 0 is NOT dropped

    feats_empty = encode_features("", vocab, word_ngrams=1, bucket=0)
    assert feats_empty == [0]


def test_q04_order_invariance_unigram_vs_bigram_and_h2_fixture():
    """Q04: 'a b a' vs 'a a b' differ in bigram; 'a b a c a' vs 'a c a b a' match in both."""
    vocab = build_vocab(["a b c"], min_count=1)

    # Pair 1: 'a b a' vs 'a a b'
    u1 = encode_features("a b a", vocab, word_ngrams=1, bucket=0)
    u2 = encode_features("a a b", vocab, word_ngrams=1, bucket=0)
    assert Counter(u1) == Counter(u2)

    b1 = encode_features("a b a", vocab, word_ngrams=2, bucket=10000)
    b2 = encode_features("a a b", vocab, word_ngrams=2, bucket=10000)
    assert Counter(b1) != Counter(b2)

    # Pair 2 (H2 fixture): 'a b a c a' vs 'a c a b a' have identical unigram + bigram + EOS multisets
    h2_u1 = encode_features("a b a c a", vocab, word_ngrams=1, bucket=0)
    h2_u2 = encode_features("a c a b a", vocab, word_ngrams=1, bucket=0)
    assert Counter(h2_u1) == Counter(h2_u2)

    h2_b1 = encode_features("a b a c a", vocab, word_ngrams=2, bucket=10000)
    h2_b2 = encode_features("a c a b a", vocab, word_ngrams=2, bucket=10000)
    assert Counter(h2_b1) == Counter(h2_b2)


def test_q04_bucket_guards():
    """Unigram must not allocate buckets; bigram requires positive bucket."""
    vocab = build_vocab(["hello world"], min_count=1)
    with pytest.raises(ValueError, match="bucket must be 0"):
        encode_features("hello world", vocab, word_ngrams=1, bucket=10_000_000)
    with pytest.raises(ValueError, match="bucket must be > 0"):
        encode_features("hello world", vocab, word_ngrams=2, bucket=0)
