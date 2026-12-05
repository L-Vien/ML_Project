# -*- coding: utf-8 -*-
"""
Strict configuration schema and validation for MiniFastText (B05).

Rejects unknown keys and invalid parameter combinations instead of silently
ignoring them. Computes deterministic SHA-256 config_hash.
"""
from __future__ import annotations

import hashlib
import json
import math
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


def _require_strict_int(raw: dict[str, Any], key: str) -> int:
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Config field {key!r} must be an integer, got {type(val).__name__}: {val!r}")
    return val


def _require_strict_bool(raw: dict[str, Any], key: str) -> bool:
    val = raw[key]
    if not isinstance(val, bool):
        raise ValueError(f"Config field {key!r} must be a boolean, got {type(val).__name__}: {val!r}")
    return val


def _require_strict_float(raw: dict[str, Any], key: str) -> float:
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Config field {key!r} must be a number, got {type(val).__name__}: {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Config field {key!r} must be finite, got {val!r}")
    return fval


def validate_config_dict(raw: dict[str, Any]) -> TrainConfig:
    if not isinstance(raw, dict):
        raise ValueError("Config must be a JSON object")

    unknown = sorted(set(raw.keys()) - ALL_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"Unknown config key(s) rejected: {unknown}")

    missing = sorted(REQUIRED_FIELDS - set(raw.keys()))
    if missing:
        raise ValueError(f"Missing required config key(s): {missing}")

    stage = raw["stage"]
    if not isinstance(stage, str) or stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage={stage!r}; expected one of {sorted(VALID_STAGES)}")

    word_ngrams = _require_strict_int(raw, "word_ngrams")
    bucket = _require_strict_int(raw, "bucket")
    if word_ngrams < 1:
        raise ValueError(f"word_ngrams must be >= 1, got {word_ngrams}")
    if word_ngrams == 1 and bucket != 0:
        raise ValueError(f"word_ngrams=1 requires bucket=0, got bucket={bucket}")
    if word_ngrams > 1 and bucket <= 0:
        raise ValueError(f"word_ngrams={word_ngrams} requires bucket > 0, got bucket={bucket}")

    dim = _require_strict_int(raw, "dim")
    epochs = _require_strict_int(raw, "epochs")
    batch_size = _require_strict_int(raw, "batch_size")
    seed = _require_strict_int(raw, "seed")
    threads = _require_strict_int(raw, "threads")
    min_count = _require_strict_int(raw, "min_count")
    num_classes = _require_strict_int(raw, "num_classes") if "num_classes" in raw else 4
    if dim <= 0 or epochs <= 0 or batch_size <= 0 or threads <= 0 or min_count <= 0:
        raise ValueError("dim, epochs, batch_size, threads, min_count must be > 0")
    if num_classes != 4:
        raise ValueError(f"num_classes must be fixed to 4 for AG News, got {num_classes}")

    lr = _require_strict_float(raw, "lr")
    if lr <= 0.0:
        raise ValueError(f"lr must be a finite number > 0, got {lr}")

    optimizer = raw["optimizer"]
    if not isinstance(optimizer, str) or optimizer not in VALID_OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer={optimizer!r}; expected {sorted(VALID_OPTIMIZERS)}")

    weight_decay = _require_strict_float(raw, "weight_decay")
    momentum = _require_strict_float(raw, "momentum")
    if weight_decay != 0.0 or momentum != 0.0:
        raise ValueError(
            f"Core config requires finite weight_decay=0 and momentum=0; got weight_decay={weight_decay}, momentum={momentum}"
        )

    character_subwords = _require_strict_bool(raw, "character_subwords")
    if character_subwords:
        raise ValueError("character_subwords must be false in core MiniFastText config")
    shuffle = _require_strict_bool(raw, "shuffle")

    lr_schedule = raw["lr_schedule"]
    if not isinstance(lr_schedule, str) or lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(f"Invalid lr_schedule={lr_schedule!r}; expected {sorted(VALID_LR_SCHEDULES)}")

    max_updates = raw.get("max_updates", None)
    if max_updates is not None:
        if isinstance(max_updates, bool) or not isinstance(max_updates, int):
            raise ValueError(f"max_updates must be an integer or null, got {max_updates!r}")
        if max_updates <= 0:
            raise ValueError(f"max_updates must be > 0 when set, got {max_updates}")

    train_split = raw["train_split"]
    eval_split = raw["eval_split"]
    if not isinstance(train_split, str) or not isinstance(eval_split, str):
        raise ValueError("train_split and eval_split must be strings")

    # Stage-specific protocol enforcement
    if stage == "tuning":
        if train_split != "train_fit" or eval_split != "validation":
            raise ValueError(
                f"stage='tuning' requires train_split='train_fit' and eval_split='validation', got {train_split!r}/{eval_split!r}"
            )
        if max_updates is not None:
            raise ValueError("stage='tuning' must not set max_updates")
    elif stage == "final":
        if train_split != "train_full" or eval_split != "test":
            raise ValueError(
                f"stage='final' requires train_split='train_full' and eval_split='test', got {train_split!r}/{eval_split!r}"
            )
        if max_updates is not None:
            raise ValueError("stage='final' must not set max_updates")

    return TrainConfig(
        schema_version=str(raw["schema_version"]),
        stage=stage,
        experiment_id=str(raw["experiment_id"]),
        data_manifest=str(raw["data_manifest"]),
        train_split=train_split,
        eval_split=eval_split,
        word_ngrams=word_ngrams,
        bucket=bucket,
        dim=dim,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        threads=threads,
        optimizer=optimizer,
        weight_decay=weight_decay,
        momentum=momentum,
        min_count=min_count,
        character_subwords=character_subwords,
        shuffle=shuffle,
        lr_schedule=lr_schedule,
        max_updates=max_updates,
        num_classes=num_classes,
    )


def load_config(path: Path) -> TrainConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return validate_config_dict(raw)
