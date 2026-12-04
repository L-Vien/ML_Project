# -*- coding: utf-8 -*-
"""
Inference / prediction CLI and library helpers for MiniFastText (B05).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch

from minifasttext.checkpoint import load_checkpoint
from minifasttext.features import encode_features
from minifasttext.model import MiniFastText, collate_feature_bags
from minifasttext.vocab import Vocabulary


def load_jsonl_records(path: Path, expected_split: str | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            if expected_split is not None and obj.get("split") != expected_split:
                continue
            records.append(obj)
    if not records:
        raise ValueError(f"No records loaded from {path} (expected_split={expected_split})")
    return records


@torch.no_grad()
def predict_records(
    model: MiniFastText,
    records: list[dict[str, Any]],
    vocab: Vocabulary,
    word_ngrams: int,
    bucket: int,
    run_id: str,
    batch_size: int = 64,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """
    Run deterministic inference without mutating model weights, vocab, or optimizer.
    Returns (prediction_rows, raw_logits_tensor).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    was_training = model.training
    model.eval()
    try:
        bags = [
            encode_features(str(rec["text"]), vocab, word_ngrams=word_ngrams, bucket=bucket)
            for rec in records
        ]
        all_logits: list[torch.Tensor] = []
        rows: list[dict[str, Any]] = []

        for start in range(0, len(records), batch_size):
            end = min(len(records), start + batch_size)
            flat_ids, offsets = collate_feature_bags(bags[start:end])
            logits = model(flat_ids, offsets)
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            all_logits.append(logits.detach().clone())

            for i in range(end - start):
                rec = records[start + i]
                p_vec = probs[i].tolist()
                rows.append(
                    {
                        "run_id": run_id,
                        "sample_id": str(rec["sample_id"]),
                        "y_true": int(rec["label"]),
                        "y_pred": int(preds[i].item()),
                        "p0": f"{p_vec[0]:.8f}",
                        "p1": f"{p_vec[1]:.8f}",
                        "p2": f"{p_vec[2]:.8f}",
                        "p3": f"{p_vec[3]:.8f}",
                    }
                )

        return rows, torch.cat(all_logits, dim=0)
    finally:
        if was_training:
            model.train()


def write_predictions_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["run_id", "sample_id", "y_true", "y_pred", "p0", "p1", "p2", "p3"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MiniFastText Predict CLI (B05)")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint.pt")
    parser.add_argument("--input", required=True, help="Path to input JSONL")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--run-id", required=True, help="Run ID to record in CSV")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size")
    parser.add_argument("--split", default=None, help="Optional split filter")
    args = parser.parse_args(argv)

    model, vocab, meta = load_checkpoint(Path(args.checkpoint))
    mcfg = meta["model_config"]
    records = load_jsonl_records(Path(args.input), expected_split=args.split)
    rows, _ = predict_records(
        model=model,
        records=records,
        vocab=vocab,
        word_ngrams=int(mcfg["word_ngrams"]),
        bucket=int(mcfg["bucket"]),
        run_id=args.run_id,
        batch_size=args.batch_size,
    )
    write_predictions_csv(Path(args.out), rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
