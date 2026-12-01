# -*- coding: utf-8 -*-
"""
Strict configuration schema and validation for MiniFastText (B05).

Rejects unknown keys and invalid parameter combinations instead of silently
ignoring them. Computes deterministic SHA-256 config_hash.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VALID_STAGES = {"debug", "pilot", "tuning", "final"}
VALID_LR_SCHEDULES = {"linear_tokens", "constant"}
VALID_OPTIMIZERS = {"SGD"}

REQUIRED_FIELDS = {
    "schema_version",
    "stage",
    "experiment_id",
    "data_manifest",
    "train_split",
    "eval_split",
    "word_ngrams",
    "bucket",
    "dim",
    "epochs",
    "lr",
    "batch_size",
    "seed",
    "threads",
    "optimizer",
    "weight_decay",
    "momentum",
    "min_count",
    "character_subwords",
    "shuffle",
    "lr_schedule",
}
OPTIONAL_FIELDS = {"max_updates", "num_classes"}
ALL_ALLOWED_FIELDS = REQUIRED_FIELDS | OPTIONAL_FIELDS


@dataclass(frozen=True)
class TrainConfig:
    schema_version: str
    stage: str
    experiment_id: str
    data_manifest: str
    train_split: str
    eval_split: str
    word_ngrams: int
    bucket: int
    dim: int
    epochs: int
    lr: float
    batch_size: int
    seed: int
    threads: int
    optimizer: str
    weight_decay: float
    momentum: float
    min_count: int
    character_subwords: bool
    shuffle: bool
    lr_schedule: str
    max_updates: int | None = None
    num_classes: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_config_dict(raw: dict[str, Any]) -> TrainConfig:
    if not isinstance(raw, dict):
        raise ValueError("Config must be a JSON object")

    unknown = sorted(set(raw.keys()) - ALL_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"Unknown config key(s) rejected: {unknown}")

    missing = sorted(REQUIRED_FIELDS - set(raw.keys()))
    if missing:
        raise ValueError(f"Missing required config key(s): {missing}")

    stage = str(raw["stage"])
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage={stage!r}; expected one of {sorted(VALID_STAGES)}")

    word_ngrams = int(raw["word_ngrams"])
    bucket = int(raw["bucket"])
    if word_ngrams < 1:
        raise ValueError(f"word_ngrams must be >= 1, got {word_ngrams}")
    if word_ngrams == 1 and bucket != 0:
        raise ValueError(f"word_ngrams=1 requires bucket=0, got bucket={bucket}")
    if word_ngrams > 1 and bucket <= 0:
        raise ValueError(f"word_ngrams={word_ngrams} requires bucket > 0, got bucket={bucket}")

    dim = int(raw["dim"])
    epochs = int(raw["epochs"])
    batch_size = int(raw["batch_size"])
    threads = int(raw["threads"])
    min_count = int(raw["min_count"])
    num_classes = int(raw.get("num_classes", 4))
    if dim <= 0 or epochs <= 0 or batch_size <= 0 or threads <= 0 or min_count <= 0 or num_classes <= 1:
        raise ValueError("dim, epochs, batch_size, threads, min_count must be > 0 and num_classes > 1")

    lr = float(raw["lr"])
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}")

    optimizer = str(raw["optimizer"])
    if optimizer not in VALID_OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer={optimizer!r}; expected {sorted(VALID_OPTIMIZERS)}")

    weight_decay = float(raw["weight_decay"])
    momentum = float(raw["momentum"])
    if weight_decay != 0.0 or momentum != 0.0:
        raise ValueError(
            f"Core config requires weight_decay=0 and momentum=0; got weight_decay={weight_decay}, momentum={momentum}"
        )

    character_subwords = bool(raw["character_subwords"])
    if character_subwords:
        raise ValueError("character_subwords must be false in core MiniFastText config")

    lr_schedule = str(raw["lr_schedule"])
    if lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(f"Invalid lr_schedule={lr_schedule!r}; expected {sorted(VALID_LR_SCHEDULES)}")

    max_updates = raw.get("max_updates", None)
    if max_updates is not None:
        max_updates = int(max_updates)
        if max_updates <= 0:
            raise ValueError(f"max_updates must be > 0 when set, got {max_updates}")

    return TrainConfig(
        schema_version=str(raw["schema_version"]),
        stage=stage,
        experiment_id=str(raw["experiment_id"]),
        data_manifest=str(raw["data_manifest"]),
        train_split=str(raw["train_split"]),
        eval_split=str(raw["eval_split"]),
        word_ngrams=word_ngrams,
        bucket=bucket,
        dim=dim,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        seed=int(raw["seed"]),
        threads=threads,
        optimizer=optimizer,
        weight_decay=weight_decay,
        momentum=momentum,
        min_count=min_count,
        character_subwords=character_subwords,
        shuffle=bool(raw["shuffle"]),
        lr_schedule=lr_schedule,
        max_updates=max_updates,
        num_classes=num_classes,
    )


def load_config(path: Path) -> TrainConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return validate_config_dict(raw)
