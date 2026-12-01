# -*- coding: utf-8 -*-
"""
Feature extraction for MiniFastText (B03).

- Preserves token order until n-grams are generated; returns a bag (list with repetition).
- Unigrams occupy [0, vocab.nwords - 1].
- Word n-grams (order 2..word_ngrams) occupy [vocab.nwords, vocab.nwords + bucket - 1].
- When word_ngrams == 1, bucket must be 0 (never allocates unused 10M buckets).
"""
from __future__ import annotations

from minifasttext.hashing import add_word_ngrams, fnv1a_32_fasttext
from minifasttext.vocab import Vocabulary, tokenize_canonical


def encode_features(
    text: str,
    vocab: Vocabulary,
    word_ngrams: int = 1,
    bucket: int = 0,
) -> list[int]:
    """
    Encode canonical text into a bag of feature IDs (with repetition).
    Matches fastText Dictionary::getLine supervised path:
      1. Tokenize canonical text + append EOS.
      2. Skip OOV tokens (wid < 0).
      3. Record word IDs (and word hashes if word_ngrams > 1).
      4. Append hashed n-gram IDs in [vocab.nwords, vocab.nwords + bucket - 1].
    """
    if word_ngrams < 1:
        raise ValueError(f"word_ngrams must be >= 1, got {word_ngrams}")
    if word_ngrams == 1 and bucket != 0:
        raise ValueError(
            f"For unigram (word_ngrams=1), bucket must be 0 to avoid unused allocation; got {bucket}"
        )
    if word_ngrams > 1 and bucket <= 0:
        raise ValueError(
            f"For word_ngrams={word_ngrams}, bucket must be > 0; got {bucket}"
        )

    word_ids: list[int] = []
    word_hashes: list[int] = []

    for tok in tokenize_canonical(text, eos_token=vocab.eos_token):
        wid = vocab.get_id(tok)
        if wid < 0:
            continue
        word_ids.append(wid)
        if word_ngrams > 1:
            word_hashes.append(fnv1a_32_fasttext(tok))

    if word_ngrams > 1:
        ngram_ids = add_word_ngrams(
            word_hashes,
            nwords=vocab.nwords,
            word_ngrams=word_ngrams,
            bucket=bucket,
        )
        word_ids.extend(ngram_ids)

    return word_ids
