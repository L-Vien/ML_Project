# -*- coding: utf-8 -*-
"""
Vocabulary builder and lookup for MiniFastText (B03).

Matches fastText supervised dictionary rules:
- Fit ONLY on allowed training split (train_fit or train_full).
- Inference / validation only performs lookup (never mutates vocab).
- ID 0 is a valid feature (reserved for EOS token '</s>' by default), NEVER padding.
- Tracks deterministic SHA-256 checksum for provenance.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


EOS_TOKEN = "</s>"


def tokenize_canonical(text: str, eos_token: str = EOS_TOKEN) -> list[str]:
    """Split pre-normalized canonical text on whitespace and append EOS."""
    tokens = text.split()
    tokens.append(eos_token)
    return tokens


@dataclass(frozen=True)
class Vocabulary:
    word_to_id: dict[str, int]
    min_count: int
    eos_token: str
    checksum: str

    @property
    def nwords(self) -> int:
        return len(self.word_to_id)

    def get_id(self, token: str) -> int:
        """Return non-negative word ID if known, else -1 (OOV)."""
        return self.word_to_id.get(token, -1)

    def save(self, path: Path) -> None:
        payload = {
            "min_count": self.min_count,
            "eos_token": self.eos_token,
            "nwords": self.nwords,
            "checksum": self.checksum,
            "word_to_id": self.word_to_id,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        data = json.loads(path.read_text(encoding="utf-8"))
        vocab = cls(
            word_to_id=dict(data["word_to_id"]),
            min_count=int(data["min_count"]),
            eos_token=str(data["eos_token"]),
            checksum=str(data["checksum"]),
        )
        expected = compute_vocab_checksum(vocab.word_to_id, vocab.min_count, vocab.eos_token)
        if vocab.checksum != expected:
            raise ValueError(
                f"Vocabulary checksum mismatch in {path}: {vocab.checksum} != {expected}"
            )
        return vocab


def compute_vocab_checksum(
    word_to_id: dict[str, int], min_count: int, eos_token: str
) -> str:
    canonical = json.dumps(
        {
            "min_count": min_count,
            "eos_token": eos_token,
            "items": sorted(word_to_id.items(), key=lambda kv: kv[1]),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_vocab(
    texts: Iterable[str],
    min_count: int = 1,
    eos_token: str = EOS_TOKEN,
) -> Vocabulary:
    """
    Build vocabulary strictly from training texts.
    EOS token is placed at ID 0 (always present, never treated as padding),
    followed by words meeting min_count sorted by (-freq, token) for determinism.
    """
    if min_count < 1:
        raise ValueError(f"min_count must be >= 1, got {min_count}")

    counts: Counter[str] = Counter()
    for text in texts:
        for tok in tokenize_canonical(text, eos_token=eos_token):
            if tok != eos_token:
                counts[tok] += 1

    word_to_id: dict[str, int] = {eos_token: 0}
    sorted_words = sorted(
        ((tok, cnt) for tok, cnt in counts.items() if cnt >= min_count),
        key=lambda x: (-x[1], x[0]),
    )
    for tok, _ in sorted_words:
        word_to_id[tok] = len(word_to_id)

    checksum = compute_vocab_checksum(word_to_id, min_count, eos_token)
    return Vocabulary(
        word_to_id=word_to_id,
        min_count=min_count,
        eos_token=eos_token,
        checksum=checksum,
    )
