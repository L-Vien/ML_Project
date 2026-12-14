# -*- coding: utf-8 -*-
"""
Unit tests for fastText v0.9.2 compatible hashing and collision measurement (Q05).
"""
from __future__ import annotations

from minifasttext.features import encode_features
from minifasttext.hashing import (
    add_word_ngrams,
    fnv1a_32_fasttext,
    measure_bigram_collisions,
    to_int32,
)
from minifasttext.vocab import build_vocab


def test_q05_fnv1a_32_signed_byte_utf8_matches_cpp_semantics():
    """Q05: Verify exact 32-bit FNV-1a with int8_t sign extension on UTF-8 bytes >= 128."""
    # Empty string returns FNV offset basis
    assert fnv1a_32_fasttext("") == 2166136261

    # ASCII 'a' (byte 97): ((2166136261 ^ 97) * 16777619) & 0xFFFFFFFF
    expected_a = ((2166136261 ^ 97) * 16777619) & 0xFFFFFFFF
    assert fnv1a_32_fasttext("a") == expected_a
    assert fnv1a_32_fasttext("a") == 0xE40C292C

    # Non-ASCII UTF-8 'à' (0xC3, 0xA0): C++ char is signed int8_t -> sign-extended to uint32_t
    h = 2166136261
    for b in "à".encode("utf-8"):
        assert b >= 128
        h = ((h ^ (0xFFFFFF00 | b)) * 16777619) & 0xFFFFFFFF
    assert fnv1a_32_fasttext("à") == h
    # Must differ from unsigned byte XOR
    h_unsigned = 2166136261
    for b in "à".encode("utf-8"):
        h_unsigned = ((h_unsigned ^ b) * 16777619) & 0xFFFFFFFF
    assert fnv1a_32_fasttext("à") != h_unsigned


def test_q05_ngram_namespace_separation_and_oov_handling():
    """
    Q05: Bigram IDs live strictly in [nwords, nwords + bucket - 1];
    OOV tokens are omitted from unigrams but retained for word n-gram hashing (v0.9.2).
    """
    vocab = build_vocab(["cà phê ngon"], min_count=1)
    bucket = 1000
    feats = encode_features("cà oov_word phê", vocab, word_ngrams=2, bucket=bucket)

    # Unigrams kept: ['cà', 'phê', '</s>'] -> 3 unigrams
    # N-gram stream: ['cà', 'oov_word', 'phê', '</s>'] -> 3 bigrams
    assert len(feats) == 6
    unigram_part = feats[:3]
    bigram_part = feats[3:]
    assert all(0 <= uid < vocab.nwords for uid in unigram_part)
    assert all(vocab.nwords <= bid < vocab.nwords + bucket for bid in bigram_part)

    # Verify exact C++ int32->uint64 combination for ('cà', 'oov_word')
    h_ca = fnv1a_32_fasttext("cà")
    h_oov = fnv1a_32_fasttext("oov_word")
    h_phe = fnv1a_32_fasttext("phê")
    expected_bg0 = vocab.nwords + (
        ((to_int32(h_ca) & 0xFFFFFFFFFFFFFFFF) * 116049371 + (to_int32(h_oov) & 0xFFFFFFFFFFFFFFFF))
        & 0xFFFFFFFFFFFFFFFF
    ) % bucket
    assert bigram_part[0] == expected_bg0

    assert add_word_ngrams([h_ca, h_phe], nwords=vocab.nwords, word_ngrams=1, bucket=0) == []


def test_q05_measure_bigram_collisions_type_level():
    """Q05: Type-level collision rate 1 - U/M excludes unigrams and increases when bucket shrinks."""
    texts = [
        "alpha beta gamma delta",
        "alpha beta epsilon zeta",
        "theta iota kappa lambda",
    ]
    vocab = build_vocab(texts, min_count=1)

    res_large = measure_bigram_collisions(texts, vocab, bucket=1_000_000)
    res_tiny = measure_bigram_collisions(texts, vocab, bucket=2)

    # Distinct bigrams (including token-></s>)
    assert res_large["distinct_bigrams_M"] == res_tiny["distinct_bigrams_M"]
    assert res_large["distinct_bigrams_M"] == 11
    assert res_tiny["occupied_buckets_U"] <= 2
    assert res_tiny["collision_rate"] > res_large["collision_rate"]
    assert res_tiny["collision_rate"] == 1.0 - (res_tiny["occupied_buckets_U"] / 11)
