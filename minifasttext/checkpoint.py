# -*- coding: utf-8 -*-
"""
Checkpoint save/load for MiniFastText (B05).

Stores model weights, architecture config, vocabulary mapping + checksum,
label map, feature version, and training provenance.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from minifasttext.model import MiniFastText
from minifasttext.vocab import Vocabulary, compute_vocab_checksum

FEATURE_VERSION = "fasttext_v0.9.2_fnv1a_int8"
DEFAULT_LABEL_MAP = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


def save_checkpoint(
    path: Path,
    model: MiniFastText,
    vocab: Vocabulary,
    word_ngrams: int,
    bucket: int,
    provenance: dict[str, Any],
    label_map: dict[int, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "num_features": model.num_features,
            "dim": model.dim,
            "num_classes": model.num_classes,
            "word_ngrams": word_ngrams,
            "bucket": bucket,
            "dtype": str(model.fc.weight.dtype),
        },
        "vocab": {
            "word_to_id": vocab.word_to_id,
            "min_count": vocab.min_count,
            "eos_token": vocab.eos_token,
            "checksum": vocab.checksum,
        },
        "label_map": label_map or DEFAULT_LABEL_MAP,
        "feature_version": FEATURE_VERSION,
        "training_provenance": provenance,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path) -> tuple[MiniFastText, Vocabulary, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)

    vdata = payload["vocab"]
    vocab = Vocabulary(
        word_to_id=dict(vdata["word_to_id"]),
        min_count=int(vdata["min_count"]),
        eos_token=str(vdata["eos_token"]),
        checksum=str(vdata["checksum"]),
    )
    expected_cksum = compute_vocab_checksum(
        vocab.word_to_id, vocab.min_count, vocab.eos_token
    )
    if vocab.checksum != expected_cksum:
        raise ValueError(
            f"Checkpoint vocab checksum mismatch in {path}: {vocab.checksum} != {expected_cksum}"
        )

    mcfg = payload["model_config"]
    model = MiniFastText(
        num_features=int(mcfg["num_features"]),
        dim=int(mcfg["dim"]),
        num_classes=int(mcfg["num_classes"]),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    meta = {
        "model_config": mcfg,
        "label_map": payload["label_map"],
        "feature_version": payload["feature_version"],
        "training_provenance": payload["training_provenance"],
    }
    return model, vocab, meta
