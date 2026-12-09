# -*- coding: utf-8 -*-
"""
Automated QA orchestrator (B06).

Runs pytest profiles (quick, smoke, data, oracle, release) with timeouts,
captures env.json, commands.jsonl, junit.xml, and qa_report.json, and maps
outcomes strictly to:
  0 = PASS
  1 = FAIL
  2 = NEEDS_A
  3 = INCOMPLETE
  4 = ENV_ERROR
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from qa.doctor import check_dependencies, collect_system_info

STATUS_EXIT_CODES = {
    "PASS": 0,
    "FAIL": 1,
    "NEEDS_A": 2,
    "INCOMPLETE": 3,
    "ENV_ERROR": 4,
}

PROFILE_TEST_PATHS = {
    "quick": [
        "tests/unit/test_evaluator.py",
        "tests/unit/test_features.py",
        "tests/unit/test_hashing.py",
        "tests/unit/test_model_math.py",
        "tests/unit/test_gradients.py",
        "tests/unit/test_training.py",
        "tests/unit/test_run_identity.py",
        "tests/unit/test_selection.py",
        "tests/unit/test_b11_compare_and_errors.py",
    ],
    "smoke": [
        "tests/integration/test_smoke.py",
        "tests/unit/test_qa_runner.py",
    ],
    "data": [
        "tests/integration/test_data_contract.py",
    ],
    "oracle": [
        "tests/integration/test_oracle.py",
    ],
    "b08": [
        "tests/unit/test_run_identity.py",
        "tests/integration/test_b08_pilot.py",
    ],
    "b09": [
        "tests/unit/test_selection.py",
        "tests/integration/test_b09_tuning.py",
    ],
    "b11": [
        "tests/unit/test_b11_compare_and_errors.py",
        "tests/integration/test_b11_report.py",
    ],
    "release": [
        "tests/integration/test_release.py",
    ],
}


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info(cwd: Path) -> tuple[str | None, bool | None]:
    try:
        commit_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if commit_proc.returncode != 0:
            return None, None
        commit = commit_proc.stdout.strip()
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
        )
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return commit, dirty
    except Exception:
        return None, None


def _parse_junit_summary(junit_path: Path) -> dict[str, int]:
    if not junit_path.exists():
        return {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    tree = ET.parse(junit_path)
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        for k in totals:
            totals[k] += int(suite.attrib.get(k, 0))
    return totals


def run_qa_profile(
    profile: str,
    out_root: Path,
    manifest: Path | None = None,
    oracle: Path | None = None,
    registry: Path | None = None,
    selection_lock: Path | None = None,
    timeout_sec: int = 180,
    test_paths_override: list[str] | None = None,
) -> dict[str, Any]:
    ts = datetime.datetime.now().astimezone()
    qa_run_id = f"{profile}_{ts.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = out_root / qa_run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    cwd = Path.cwd()
    versions, dep_errors = check_dependencies()
    sys_info = collect_system_info()
    commit, dirty = _git_info(cwd)

    env_payload = {
        "qa_run_id": qa_run_id,
        "timestamp": ts.isoformat(),
        "code_commit": commit,
        "dirty_state": dirty,
        "dependencies": versions,
        "dependency_errors": dep_errors,
        "system": sys_info,
    }
    (run_dir / "env.json").write_text(
        json.dumps(env_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    commands_log_path = run_dir / "commands.jsonl"
    junit_path = run_dir / "junit.xml"
    checks: list[dict[str, Any]] = []
    input_checksums: dict[str, str | None] = {}

    if dep_errors:
        status = "ENV_ERROR"
        exit_code = STATUS_EXIT_CODES[status]
        report = {
            "qa_run_id": qa_run_id,
            "profile": profile,
            "status": status,
            "exit_code": exit_code,
            "timestamp": ts.isoformat(),
            "code_commit": commit,
            "dirty_state": dirty,
            "python_version": sys.version,
            "dependencies": versions,
            "input_checksums": input_checksums,
            "checks": [
                {
                    "check_id": "env_dependencies",
                    "status": "ENV_ERROR",
                    "detail": "; ".join(dep_errors),
                    "skipped_reason": None,
                }
            ],
            "elapsed_sec": 0.0,
            "commands_log": str(commands_log_path),
            "junit_xml": None,
        }
        (run_dir / "qa_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return report

    # Check required external artifacts for data / oracle / release profiles
    missing_artifacts: list[tuple[str, Path]] = []
    sub_env = os.environ.copy()
    if profile == "data":
        m_path = manifest or Path("data/processed/data_manifest.json")
        input_checksums[str(m_path)] = _sha256_file(m_path)
        sub_env["FASTTEXT_QA_MANIFEST"] = str(m_path.resolve())
        if not m_path.exists():
            missing_artifacts.append(("data_manifest", m_path))
    elif profile == "oracle":
        o_path = oracle or Path("manifests/a_oracle.jsonl")
        input_checksums[str(o_path)] = _sha256_file(o_path)
        sub_env["FASTTEXT_QA_ORACLE"] = str(o_path.resolve())
        if not o_path.exists():
            missing_artifacts.append(("a_oracle", o_path))
    elif profile == "b08":
        r_path = registry or Path("outputs/run_registry_b.csv")
        b_path = Path("outputs/summary/b08_budget.json")
        input_checksums[str(r_path)] = _sha256_file(r_path)
        input_checksums[str(b_path)] = _sha256_file(b_path)
        sub_env["FASTTEXT_QA_REGISTRY"] = str(r_path.resolve())
        if not r_path.exists():
            missing_artifacts.append(("run_registry_b", r_path))
        if not b_path.exists():
            missing_artifacts.append(("b08_budget", b_path))
    elif profile == "b09":
        r_path = registry or Path("outputs/run_registry_b.csv")
        l_path = selection_lock or Path("configs/selection_lock.json")
        s_path = Path("outputs/summary/b09_tuning_summary.json")
        input_checksums[str(r_path)] = _sha256_file(r_path)
        input_checksums[str(l_path)] = _sha256_file(l_path)
        input_checksums[str(s_path)] = _sha256_file(s_path)
        sub_env["FASTTEXT_QA_REGISTRY"] = str(r_path.resolve())
        sub_env["FASTTEXT_QA_SELECTION_LOCK"] = str(l_path.resolve())
        if not r_path.exists():
            missing_artifacts.append(("run_registry_b", r_path))
        if not l_path.exists():
            missing_artifacts.append(("selection_lock", l_path))
        if not s_path.exists():
            missing_artifacts.append(("b09_tuning_summary", s_path))
    elif profile == "release":
        r_path = registry or Path("outputs/run_registry.csv")
        l_path = selection_lock or Path("configs/selection_lock.json")
        input_checksums[str(r_path)] = _sha256_file(r_path)
        input_checksums[str(l_path)] = _sha256_file(l_path)
        sub_env["FASTTEXT_QA_REGISTRY"] = str(r_path.resolve())
        sub_env["FASTTEXT_QA_SELECTION_LOCK"] = str(l_path.resolve())
        if not r_path.exists():
            missing_artifacts.append(("run_registry", r_path))
        if not l_path.exists():
            missing_artifacts.append(("selection_lock", l_path))

    if missing_artifacts:
        for name, p in missing_artifacts:
            checks.append(
                {
                    "check_id": name,
                    "status": "NEEDS_A",
                    "detail": f"Missing required artifact: {p}",
                    "skipped_reason": f"Missing required artifact {p}",
                }
            )
        status = "NEEDS_A"
        exit_code = STATUS_EXIT_CODES[status]
        report = {
            "qa_run_id": qa_run_id,
            "profile": profile,
            "status": status,
            "exit_code": exit_code,
            "timestamp": ts.isoformat(),
            "code_commit": commit,
            "dirty_state": dirty,
            "python_version": sys.version,
            "dependencies": versions,
            "input_checksums": input_checksums,
            "checks": checks,
            "elapsed_sec": 0.0,
            "commands_log": str(commands_log_path),
            "junit_xml": None,
        }
        (run_dir / "qa_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return report

    target_paths = test_paths_override if test_paths_override is not None else PROFILE_TEST_PATHS[profile]
    missing_test_files = [p for p in target_paths if not Path(p).exists()]
    if missing_test_files:
        for p in missing_test_files:
            checks.append(
                {
                    "check_id": f"missing_test:{p}",
                    "status": "INCOMPLETE",
                    "detail": f"Required test file not found: {p}",
                    "skipped_reason": f"Test file missing: {p}",
                }
            )
        status = "INCOMPLETE"
        exit_code = STATUS_EXIT_CODES[status]
        report = {
            "qa_run_id": qa_run_id,
            "profile": profile,
            "status": status,
            "exit_code": exit_code,
            "timestamp": ts.isoformat(),
            "code_commit": commit,
            "dirty_state": dirty,
            "python_version": sys.version,
            "dependencies": versions,
            "input_checksums": input_checksums,
            "checks": checks,
            "elapsed_sec": 0.0,
            "commands_log": str(commands_log_path),
            "junit_xml": None,
        }
        (run_dir / "qa_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return report

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *target_paths,
        f"--junitxml={junit_path}",
        "-v",
    ]
    t0 = time.perf_counter()
    timed_out = False
    pytest_rc: int | None = None
    stdout_txt = ""
    stderr_txt = ""

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        pytest_rc = proc.returncode
        stdout_txt = proc.stdout
        stderr_txt = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")

    elapsed = time.perf_counter() - t0
    cmd_record = {
        "command": cmd,
        "cwd": str(cwd),
        "timeout_sec": timeout_sec,
        "timed_out": timed_out,
        "pytest_exit_code": pytest_rc,
        "elapsed_sec": elapsed,
        "stdout_tail": stdout_txt[-4000:],
        "stderr_tail": stderr_txt[-2000:],
    }
    commands_log_path.write_text(json.dumps(cmd_record, ensure_ascii=False) + "\n", encoding="utf-8")

    junit_summary = _parse_junit_summary(junit_path) if not timed_out else {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}

    if timed_out:
        status = "INCOMPLETE"
        detail = f"pytest timed out after {timeout_sec}s"
    elif junit_summary["failures"] > 0 or junit_summary["errors"] > 0 or pytest_rc in (1, 2):
        # Failures/errors take precedence over skipped tests so FAIL is never masked
        status = "FAIL"
        detail = f"Test failures/errors detected: pytest_rc={pytest_rc}, summary={junit_summary}"
    elif pytest_rc == 5 or junit_summary["tests"] == 0 or junit_summary["skipped"] > 0:
        # pytest exit code 5 = no tests collected; skipped mandatory checks cannot PASS
        status = "INCOMPLETE"
        detail = f"Incomplete suite: pytest_rc={pytest_rc}, summary={junit_summary}"
    elif pytest_rc == 0 and junit_summary["tests"] > 0:
        status = "PASS"
        detail = f"{junit_summary['tests']} tests passed"
    else:
        status = "INCOMPLETE"
        detail = f"Unexpected pytest exit code {pytest_rc}, summary={junit_summary}"

    checks.append(
        {
            "check_id": f"pytest_{profile}",
            "status": status,
            "pytest_exit_code": pytest_rc,
            "junit_summary": junit_summary,
            "detail": detail,
            "skipped_reason": None if status != "INCOMPLETE" else detail,
        }
    )

    exit_code = STATUS_EXIT_CODES[status]
    report = {
        "qa_run_id": qa_run_id,
        "profile": profile,
        "status": status,
        "exit_code": exit_code,
        "pytest_exit_code": pytest_rc,
        "timestamp": ts.isoformat(),
        "code_commit": commit,
        "dirty_state": dirty,
        "python_version": sys.version,
        "dependencies": versions,
        "input_checksums": input_checksums,
        "checks": checks,
        "elapsed_sec": round(elapsed, 4),
        "commands_log": str(commands_log_path),
        "junit_xml": str(junit_path) if junit_path.exists() else None,
    }
    (run_dir / "qa_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MiniFastText Automated QA Runner (B06)")
    parser.add_argument(
        "--profile",
        required=True,
        choices=sorted(PROFILE_TEST_PATHS.keys()),
        help="QA profile to run",
    )
    parser.add_argument("--out-root", default="outputs/qa", help="Root directory for QA reports")
    parser.add_argument("--manifest", default=None, help="Path to data_manifest.json (data profile)")
    parser.add_argument("--oracle", default=None, help="Path to a_oracle.jsonl (oracle profile)")
    parser.add_argument("--registry", default=None, help="Path to run_registry.csv (release profile)")
    parser.add_argument("--selection-lock", default=None, help="Path to selection_lock.json (release profile)")
    parser.add_argument("--timeout", type=int, default=180, help="Subprocess timeout in seconds")
    args = parser.parse_args(argv)

    report = run_qa_profile(
        profile=args.profile,
        out_root=Path(args.out_root),
        manifest=Path(args.manifest) if args.manifest else None,
        oracle=Path(args.oracle) if args.oracle else None,
        registry=Path(args.registry) if args.registry else None,
        selection_lock=Path(args.selection_lock) if args.selection_lock else None,
        timeout_sec=args.timeout,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
