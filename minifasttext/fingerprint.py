# -*- coding: utf-8 -*-
"""
Source, dependency, and artifact fingerprinting for provenance & run identity (F05).

Hashes ONLY relevant executable source files and dependency lockfiles — never
hashes outputs/, logs, registries, or selection_lock.json to avoid circularity.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

TRAIN_SOURCE_FILES = [
    "minifasttext/__init__.py",
    "minifasttext/config.py",
    "minifasttext/vocab.py",
    "minifasttext/hashing.py",
    "minifasttext/features.py",
    "minifasttext/model.py",
    "minifasttext/checkpoint.py",
    "minifasttext/predict.py",
    "minifasttext/train.py",
    "minifasttext/fingerprint.py",
]

EVAL_SOURCE_FILES = [
    "evaluation/__init__.py",
    "evaluation/evaluate.py",
]


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_files(root: Path, rel_paths: list[str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(rel_paths):
        p = root / rel
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        if p.exists() and p.is_file():
            h.update(p.read_bytes())
        else:
            h.update(b"<MISSING>")
        h.update(b"\x00")
    return h.hexdigest()


def get_train_source_fingerprint(root: Path) -> str:
    return fingerprint_files(root, TRAIN_SOURCE_FILES)


def get_eval_source_fingerprint(root: Path) -> str:
    return fingerprint_files(root, EVAL_SOURCE_FILES)


def get_dependency_lock_sha256(root: Path) -> str | None:
    for candidate in ("docs/requirements_b_wsl2.lock.txt", "requirements.txt"):
        digest = sha256_file(root / candidate)
        if digest is not None:
            return digest
    return None
