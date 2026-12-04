# -*- coding: utf-8 -*-
"""
Integration smoke test (B06):
Runs toy train -> save -> reload -> predict -> evaluate end-to-end via CLI/API
without downloading AG News.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from evaluation.evaluate import evaluate_files

ROOT = Path(__file__).resolve().parents[2]
TOY_DATA = ROOT / "tests" / "fixtures" / "toy_separable.jsonl"
DEBUG_CFG = ROOT / "configs" / "b_debug.json"


def test_smoke_toy_train_save_reload_predict_evaluate(tmp_path: Path):
    out_runs = tmp_path / "runs"
    train_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "minifasttext.train",
            "--config",
            str(DEBUG_CFG),
            "--train",
            str(TOY_DATA),
            "--eval",
            str(TOY_DATA),
            "--run-id",
            "smoke_toy_01",
            "--out-root",
            str(out_runs),
            "--filter-splits",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert train_proc.returncode == 0, train_proc.stderr

    run_dir = out_runs / "smoke_toy_01"
    ckpt = run_dir / "checkpoint.pt"
    assert ckpt.exists()

    reloaded_csv = tmp_path / "reloaded_pred.csv"
    pred_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "minifasttext.predict",
            "--checkpoint",
            str(ckpt),
            "--input",
            str(TOY_DATA),
            "--out",
            str(reloaded_csv),
            "--run-id",
            "smoke_toy_reload",
            "--batch-size",
            "4",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert pred_proc.returncode == 0, pred_proc.stderr

    metrics = evaluate_files(TOY_DATA, reloaded_csv)
    assert metrics["accuracy"] >= 0.98

    orig_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert orig_metrics["accuracy"] == metrics["accuracy"]
