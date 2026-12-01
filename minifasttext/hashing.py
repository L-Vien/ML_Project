# -*- coding: utf-8 -*-
"""
fastText v0.9.2 compatible hashing utilities (B03).

Matches facebookresearch/fastText v0.9.2 src/dictionary.cc:
- Dictionary::hash(str): 32-bit FNV-1a over UTF-8 bytes cast via signed int8_t -> uint32_t.
- Dictionary::addWordNgrams: 64-bit unsigned polynomial combination over int32_t hashes:
    uint64_t h = int32_t(hashes[i]);
    for j in range(i + 1, min(len(hashes), i + word_ngrams)):
        h = h * 116049371 + int32_t(hashes[j])
        feature_id = nwords + (h % bucket)
"""
from __future__ import annotations

from typing import Iterable

from minifasttext.vocab import Vocabulary, tokenize_canonical

_FNV_OFFSET_BASIS = 2166136261
_FNV_PRIME = 16777619
_NGRAM_MUL = 116049371
_MASK_32 = 0xFFFFFFFF
_MASK_64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_32_fasttext(text: str) -> int:
    """
    Compute fastText v0.9.2 Dictionary::hash(str) on UTF-8 bytes.
    Each C++ `char` is signed int8_t, sign-extended to uint32_t before XOR.
    Returns unsigned 32-bit integer in [0, 2^32 - 1].
    """
    h = _FNV_OFFSET_BASIS
    for b in text.encode("utf-8"):
        # int8_t sign-extension to uint32_t: bytes >= 128 become 0xFFFFFF00 | b
        signed_ext = (b | 0xFFFFFF00) if b >= 128 else b
        h = ((h ^ signed_ext) * _FNV_PRIME) & _MASK_32
    return h


def to_int32(u32: int) -> int:
    """Convert unsigned 32-bit int to signed 32-bit int (matching C++ int32_t)."""
    u32 &= _MASK_32
    return u32 - 0x100000000 if u32 >= 0x80000000 else u32


def _int32_to_uint64(i32: int) -> int:
    """Sign-extend signed int32_t to unsigned uint64_t (matching C++ uint64_t(int32_t))."""
    return i32 & _MASK_64


def add_word_ngrams(
    token_hashes_u32: list[int],
    nwords: int,
    word_ngrams: int,
    bucket: int,
) -> list[int]:
    """
    Generate hashed n-gram feature IDs in [nwords, nwords + bucket - 1]
    matching Dictionary::addWordNgrams in fastText v0.9.2.
    """
    if word_ngrams <= 1:
        return []
    if bucket <= 0:
        raise ValueError(f"bucket must be > 0 when word_ngrams={word_ngrams}, got {bucket}")

    hashes_i32 = [to_int32(h) for h in token_hashes_u32]
    ngram_ids: list[int] = []
    n_tok = len(hashes_i32)

    for i in range(n_tok):
        h = _int32_to_uint64(hashes_i32[i])
        upper = min(n_tok, i + word_ngrams)
        for j in range(i + 1, upper):
            h = (h * _NGRAM_MUL + _int32_to_uint64(hashes_i32[j])) & _MASK_64
            ngram_ids.append(nwords + (h % bucket))

    return ngram_ids


def measure_bigram_collisions(
    texts: Iterable[str],
    vocab: Vocabulary,
    bucket: int,
) -> dict[str, float | int]:
    """
    Measure type-level word-bigram collision rate on a corpus (e.g., train_full for E09).
    Excludes unigrams; counts distinct bigrams M before modulo and distinct occupied
    buckets U after modulo: collision_rate = 1 - U / M (if M > 0).
    """
    if bucket <= 0:
        raise ValueError(f"bucket must be > 0, got {bucket}")

    distinct_bigrams: set[tuple[str, str]] = set()
    occupied_buckets: set[int] = set()

    for text in texts:
        kept_tokens: list[str] = []
        kept_hashes: list[int] = []
        for tok in tokenize_canonical(text, eos_token=vocab.eos_token):
            if vocab.get_id(tok) >= 0:
                kept_tokens.append(tok)
                kept_hashes.append(fnv1a_32_fasttext(tok))

        for i in range(len(kept_tokens) - 1):
            bg = (kept_tokens[i], kept_tokens[i + 1])
            distinct_bigrams.add(bg)
            h0 = _int32_to_uint64(to_int32(kept_hashes[i]))
            h1 = _int32_to_uint64(to_int32(kept_hashes[i + 1]))
            combined = (h0 * _NGRAM_MUL + h1) & _MASK_64
            occupied_buckets.add(combined % bucket)

    m_distinct = len(distinct_bigrams)
    u_occupied = len(occupied_buckets)
    collision_rate = (1.0 - (u_occupied / m_distinct)) if m_distinct > 0 else 0.0

    return {
        "bucket": bucket,
        "distinct_bigrams_M": m_distinct,
        "occupied_buckets_U": u_occupied,
        "collision_rate": collision_rate,
    }
