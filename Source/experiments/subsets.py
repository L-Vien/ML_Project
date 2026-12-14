# -*- coding: utf-8 -*-
"""
Deterministic pilot subset builder and membership verifier (B08).

Creates stratified subsets from train_fit and validation (NEVER train_full or test)
with subset_seed=42, preserving source file order, and records parent hashes,
sample IDs, and class counts in data/pilots/pilot_manifest.json.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from minifasttext.fingerprint import sha256_file

SUBSET_SPECS = {
    "pilot_train_small": {"parent": "train_fit", "per_class": 500, "total": 2000},
    "pilot_val_small": {"parent": "validation", "per_class": 100, "total": 400},
    "pilot_train_scale": {"parent": "train_fit", "per_class": 2500, "total": 10000},
    "pilot_val_scale": {"parent": "validation", "per_class": 500, "total": 2000},
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _stratified_sample_preserve_order(
    rows: list[dict[str, Any]], per_class: int, seed: int
) -> list[dict[str, Any]]:
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_label[int(row["label"])].append(idx)

    rng = random.Random(seed)
    chosen_indices: list[int] = []
    for label in sorted(by_label.keys()):
        pool = by_label[label]
        if len(pool) < per_class:
            raise ValueError(f"Class {label} has {len(pool)} < {per_class} samples")
        picked = rng.sample(pool, per_class)
        chosen_indices.extend(picked)

    # Preserve original source record order
    chosen_indices.sort()
    return [rows[i] for i in chosen_indices]


def build_pilot_subsets(
    processed_dir: Path = Path("data/processed"),
    out_dir: Path = Path("data/pilots"),
    subset_seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "pilot_manifest.json"

    parent_cache: dict[str, list[dict[str, Any]]] = {}
    parent_hashes: dict[str, str | None] = {}
    for parent_name in ("train_fit", "validation"):
        p_path = processed_dir / f"{parent_name}.jsonl"
        if not p_path.exists():
            raise FileNotFoundError(f"Missing parent split: {p_path}")
        parent_cache[parent_name] = _load_jsonl(p_path)
        parent_hashes[parent_name] = sha256_file(p_path)

    # Build scale first, then derive small as a deterministic stratified subset of scale
    scale_rows: dict[str, list[dict[str, Any]]] = {}
    subsets_meta: dict[str, Any] = {}

    for name in ("pilot_train_scale", "pilot_val_scale", "pilot_train_small", "pilot_val_small"):
        spec = SUBSET_SPECS[name]
        parent_name = spec["parent"]
        per_class = spec["per_class"]

        if name.endswith("_scale"):
            sampled = _stratified_sample_preserve_order(
                parent_cache[parent_name], per_class=per_class, seed=subset_seed
            )
            scale_rows[parent_name] = sampled
            derived_from = parent_name
        else:
            sampled = _stratified_sample_preserve_order(
                scale_rows[parent_name], per_class=per_class, seed=subset_seed + 1
            )
            derived_from = f"{parent_name}_scale"

        out_path = out_dir / f"{name}.jsonl"
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for row in sampled:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        ids_path = out_dir / f"{name}.ids.txt"
        ids_path.write_text(
            "".join(f"{r['sample_id']}\n" for r in sampled), encoding="utf-8", newline="\n"
        )

        counts = Counter(int(r["label"]) for r in sampled)
        subsets_meta[name] = {
            "path": out_path.as_posix(),
            "ids_path": ids_path.as_posix(),
            "sha256": sha256_file(out_path),
            "ids_sha256": sha256_file(ids_path),
            "parent_split": parent_name,
            "parent_sha256": parent_hashes[parent_name],
            "derived_from": derived_from,
            "rows": len(sampled),
            "class_counts": {str(k): counts[k] for k in sorted(counts)},
        }

    manifest = {
        "schema_version": "1.0",
        "subset_seed": subset_seed,
        "small_is_subset_of_scale": True,
        "subsets": subsets_meta,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def verify_pilot_subset_membership(
    subset_path: Path,
    parent_path: Path,
    expected_parent_split: str,
) -> dict[str, Any]:
    """Verify every record in subset_path exists identically in parent_path."""
    parent_rows = {str(r["sample_id"]): r for r in _load_jsonl(parent_path)}
    subset_rows = _load_jsonl(subset_path)
    if not subset_rows:
        raise ValueError(f"Pilot subset is empty: {subset_path}")

    seen: set[str] = set()
    for r in subset_rows:
        sid = str(r["sample_id"])
        if sid in seen:
            raise ValueError(f"Duplicate sample_id={sid!r} in pilot subset {subset_path}")
        seen.add(sid)
        if sid not in parent_rows:
            raise ValueError(f"Pilot sample_id={sid!r} not found in parent {parent_path}")
        pr = parent_rows[sid]
        if r["text"] != pr["text"] or int(r["label"]) != int(pr["label"]) or pr["split"] != expected_parent_split:
            raise ValueError(f"Pilot record mismatch against parent at sample_id={sid!r}")

    return {"rows": len(subset_rows), "sha256": sha256_file(subset_path)}
