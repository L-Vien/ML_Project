# -*- coding: utf-8 -*-
"""
Unit tests for B09 selection rules, lock_selection validation, idempotency,
and tuning protocol constraints (QA10-QA15).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.lock_selection import lock_selection, select_best_candidate


def test_selection_tie_breaking_qa10():
    # 1. Higher correct_count wins
    cands = [
        {"lr": 0.1, "correct_count": 100, "macro_f1": 0.90},
        {"lr": 0.25, "correct_count": 101, "macro_f1": 0.85},
    ]
    assert select_best_candidate(cands)["lr"] == 0.25

    # 2. Equal correct_count -> higher macro_f1 (diff > 1e-12) wins
    cands2 = [
        {"lr": 0.1, "correct_count": 100, "macro_f1": 0.8500},
        {"lr": 0.25, "correct_count": 100, "macro_f1": 0.8501},
    ]
    assert select_best_candidate(cands2)["lr"] == 0.25

    # 3. Equal correct_count & macro_f1 within 1e-12 -> smaller lr wins
    cands3 = [
        {"lr": 0.5, "correct_count": 100, "macro_f1": 0.85},
        {"lr": 0.05, "correct_count": 100, "macro_f1": 0.85 + 1e-13},
        {"lr": 0.1, "correct_count": 100, "macro_f1": 0.85},
    ]
    assert select_best_candidate(cands3)["lr"] == 0.05


def test_b_tune_config_protocol_qa14_qa15():
    cfg = json.loads(Path("configs/b_tune.json").read_text(encoding="utf-8"))
    assert cfg["stage"] == "tuning"
    assert cfg["train_split"] == "train_fit"
    assert cfg["eval_split"] == "validation"
    assert "test.jsonl" not in cfg["train_path"]
    assert "test.jsonl" not in cfg["eval_path"]
    assert cfg["fixed_config"]["max_updates"] is None
    assert set(cfg["experiments"].keys()) == {"E06", "E07"}
    assert cfg["lr_values"] == [0.05, 0.1, 0.25, 0.5]


def test_lock_selection_rejects_missing_candidates_qa11(tmp_path: Path):
    reg = tmp_path / "reg.csv"
    reg.write_text("run_id,suite_id,job_id,status\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing or invalid tuning candidates"):
        lock_selection(
            registry_path=reg,
            grid_path=Path("configs/b_tune.json"),
            out_lock_path=tmp_path / "lock.json",
            summary_dir=tmp_path / "summary",
        )
