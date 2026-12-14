# -*- coding: utf-8 -*-
"""
B00 Environment & Path Doctor.
Verifies Python executable, core ML dependencies, UTF-8 + spaces-in-path I/O,
and logs OS/CPU/RAM/disk/C++ build tool availability.
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("pytest", "pytest"),
    ("psutil", "psutil"),
    ("matplotlib", "matplotlib"),
]


def check_dependencies() -> tuple[dict[str, str], list[str]]:
    versions: dict[str, str] = {}
    errors: list[str] = []
    for mod_name, pkg_label in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            versions[pkg_label] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # pragma: no cover
            errors.append(f"Failed to import {pkg_label} ({mod_name}): {exc}")
    return versions, errors


def check_utf8_and_spaces(out_dir: Path) -> tuple[bool, str]:
    probe_file = out_dir / "utf8 probe kiểm tra.txt"
    payload = "Tiếng Việt UTF-8 kiểm tra đường dẫn có khoảng trắng — fastText B00\n"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        probe_file.write_text(payload, encoding="utf-8")
        read_back = probe_file.read_text(encoding="utf-8")
        probe_file.unlink(missing_ok=True)
        if read_back != payload:
            return False, "UTF-8 round-trip mismatch"
        return True, f"UTF-8 write/read OK at path with spaces: {out_dir}"
    except Exception as exc:
        return False, f"UTF-8/path write failed: {exc}"


def collect_system_info() -> dict:
    info: dict = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "cwd": os.getcwd(),
        "cpu_logical": os.cpu_count(),
        "cpp_tools": {
            "g++": shutil.which("g++"),
            "clang++": shutil.which("clang++"),
            "cmake": shutil.which("cmake"),
            "cl": shutil.which("cl"),
            "fasttext": shutil.which("fasttext"),
        },
    }
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        info["cpu_physical"] = psutil.cpu_count(logical=False)
        info["ram_total_gb"] = round(vm.total / (1024**3), 2)
        info["ram_available_gb"] = round(vm.available / (1024**3), 2)
    except Exception:
        pass

    disk = shutil.disk_usage(os.getcwd())
    info["disk_free_gb"] = round(disk.free / (1024**3), 2)
    info["disk_total_gb"] = round(disk.total / (1024**3), 2)
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="B00 Environment Doctor")
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/qa/doctor",
        help="Output directory for doctor_report.json",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    utf8_ok, utf8_msg = check_utf8_and_spaces(out_dir)
    versions, dep_errors = check_dependencies()
    sys_info = collect_system_info()

    status = "PASS" if (utf8_ok and not dep_errors) else "ENV_ERROR"
    exit_code = 0 if status == "PASS" else 4

    report = {
        "step": "B00",
        "status": status,
        "exit_code": exit_code,
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "dependencies": versions,
        "dependency_errors": dep_errors,
        "utf8_and_space_path_check": {"ok": utf8_ok, "detail": utf8_msg},
        "system": sys_info,
    }

    report_path = out_dir / "doctor_report.json"
    if utf8_ok:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
