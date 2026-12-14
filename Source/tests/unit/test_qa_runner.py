# -*- coding: utf-8 -*-
"""
Negative control tests for the QA runner itself (Q14).
All destructive/broken test cases run strictly inside tmp_path.
"""
from __future__ import annotations

import json
from pathlib import Path

from qa.run import run_qa_profile


def test_q14_failing_test_returns_fail_exit_1(tmp_path: Path):
    bad_test = tmp_path / "test_fail_case.py"
    bad_test.write_text("def test_always_fails():\n    assert 1 == 2\n", encoding="utf-8")

    out_root = tmp_path / "qa_out"
    report = run_qa_profile(
        profile="quick",
        out_root=out_root,
        test_paths_override=[str(bad_test)],
    )
    assert report["status"] == "FAIL"
    assert report["exit_code"] == 1
    assert report["pytest_exit_code"] == 1
    assert Path(report["junit_xml"]).exists()


def test_q14_zero_tests_collected_returns_incomplete_exit_3(tmp_path: Path):
    empty_test = tmp_path / "test_empty_case.py"
    empty_test.write_text("# no test functions here\n", encoding="utf-8")

    out_root = tmp_path / "qa_out"
    report = run_qa_profile(
        profile="quick",
        out_root=out_root,
        test_paths_override=[str(empty_test)],
    )
    assert report["status"] == "INCOMPLETE"
    assert report["exit_code"] == 3
    assert report["pytest_exit_code"] == 5


def test_q14_missing_oracle_or_manifest_returns_needs_a_exit_2(tmp_path: Path):
    out_root = tmp_path / "qa_out"

    oracle_report = run_qa_profile(
        profile="oracle",
        out_root=out_root,
        oracle=tmp_path / "nonexistent_oracle.jsonl",
    )
    assert oracle_report["status"] == "NEEDS_A"
    assert oracle_report["exit_code"] == 2

    data_report = run_qa_profile(
        profile="data",
        out_root=out_root,
        manifest=tmp_path / "nonexistent_manifest.json",
    )
    assert data_report["status"] == "NEEDS_A"
    assert data_report["exit_code"] == 2


def test_q14_timeout_returns_incomplete_exit_3_and_logs(tmp_path: Path):
    slow_test = tmp_path / "test_slow_case.py"
    slow_test.write_text(
        "import time\ndef test_hangs():\n    time.sleep(5)\n", encoding="utf-8"
    )

    out_root = tmp_path / "qa_out"
    report = run_qa_profile(
        profile="quick",
        out_root=out_root,
        timeout_sec=1,
        test_paths_override=[str(slow_test)],
    )
    assert report["status"] == "INCOMPLETE"
    assert report["exit_code"] == 3

    cmd_log = Path(report["commands_log"]).read_text(encoding="utf-8").strip()
    logged = json.loads(cmd_log)
    assert logged["timed_out"] is True


def test_q14_fail_plus_skip_returns_fail_exit_1_not_incomplete(tmp_path: Path):
    mixed_test = tmp_path / "test_fail_and_skip.py"
    mixed_test.write_text(
        "import pytest\n"
        "def test_one_fails():\n"
        "    assert 1 == 2\n"
        "@pytest.mark.skip(reason='optional')\n"
        "def test_one_skips():\n"
        "    assert True\n",
        encoding="utf-8",
    )

    out_root = tmp_path / "qa_out"
    report = run_qa_profile(
        profile="quick",
        out_root=out_root,
        test_paths_override=[str(mixed_test)],
    )
    assert report["status"] == "FAIL"
    assert report["exit_code"] == 1


def test_q14_invalid_manifest_and_malformed_oracle_fail(tmp_path: Path):
    out_root = tmp_path / "qa_out"

    empty_manifest = tmp_path / "empty_manifest.json"
    empty_manifest.write_text("{}", encoding="utf-8")
    data_report = run_qa_profile(
        profile="data",
        out_root=out_root,
        manifest=empty_manifest,
    )
    assert data_report["status"] == "FAIL"
    assert data_report["exit_code"] == 1

    bad_oracle = tmp_path / "bad_oracle.jsonl"
    bad_oracle.write_text("{not valid json\n", encoding="utf-8")
    oracle_report = run_qa_profile(
        profile="oracle",
        out_root=out_root,
        oracle=bad_oracle,
    )
    assert oracle_report["status"] == "FAIL"
    assert oracle_report["exit_code"] == 1
