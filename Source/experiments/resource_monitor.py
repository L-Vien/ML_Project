# -*- coding: utf-8 -*-
"""
Child-process runner with monotonic timing, RSS polling, and resource budgets (B08).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil


def compute_rss_budget_bytes(
    total_ram_bytes: int, available_ram_bytes: int, min_reserve_bytes: int = 1024**3
) -> int:
    """Default budget: min(70% total WSL RAM, available RAM before job - 1 GiB)."""
    cap_total = int(0.70 * total_ram_bytes)
    cap_avail = available_ram_bytes - min_reserve_bytes
    return min(cap_total, cap_avail)


def _sample_process_tree_rss(proc_obj: psutil.Process) -> int:
    total = 0
    try:
        total += proc_obj.memory_info().rss
        for child in proc_obj.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total


def run_monitored_subprocess(
    cmd: list[str],
    cwd: Path,
    run_dir: Path,
    timeout_sec: float,
    poll_interval_sec: float = 0.15,
    min_required_ram_bytes: int = 256 * 1024 * 1024,
) -> dict[str, Any]:
    """
    Execute cmd in a child process while polling RSS and enforcing timeout & RAM budget.
    Writes resource.json and command_stdout.log / command_stderr.log into run_dir
    after the child exits so the child can create run_dir itself without FileExistsError.
    """
    vm_before = psutil.virtual_memory()
    disk_before = shutil.disk_usage(cwd)
    rss_budget = compute_rss_budget_bytes(vm_before.total, vm_before.available)

    if rss_budget <= 0 or vm_before.available < min_required_ram_bytes:
        run_dir.mkdir(parents=True, exist_ok=True)
        res = {
            "status": "FAILED_RESOURCE",
            "reason": f"Insufficient available RAM before job: available={vm_before.available}, rss_budget={rss_budget}",
            "pre_available_ram_bytes": vm_before.available,
            "total_ram_bytes": vm_before.total,
            "rss_budget_bytes": rss_budget,
            "peak_rss_bytes": 0,
            "elapsed_wall_sec": 0.0,
            "disk_free_bytes": disk_before.free,
            "polling_interval_sec": poll_interval_sec,
            "method": "psutil process-tree RSS polling (sampled estimate)",
            "exit_code": None,
        }
        (run_dir / "resource.json").write_text(
            json.dumps(res, indent=2) + "\n", encoding="utf-8"
        )
        return res

    t0 = time.monotonic()
    peak_rss = 0
    samples = 0
    status = "COMPLETE"
    reason = "ok"
    exit_code: int | None = None

    with tempfile.TemporaryDirectory(prefix="ft_mon_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        stdout_path = tmp_path / "command_stdout.log"
        stderr_path = tmp_path / "command_stderr.log"

        with stdout_path.open("w", encoding="utf-8") as out_f, stderr_path.open("w", encoding="utf-8") as err_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdout=out_f,
                stderr=err_f,
                text=True,
            )
            try:
                ps_proc = psutil.Process(proc.pid)
            except psutil.NoSuchProcess:
                ps_proc = None

            while True:
                ret = proc.poll()
                if ps_proc is not None:
                    rss = _sample_process_tree_rss(ps_proc)
                    if rss > 0:
                        samples += 1
                        if rss > peak_rss:
                            peak_rss = rss
                    if peak_rss > rss_budget:
                        status = "FAILED_RESOURCE"
                        reason = f"Peak RSS {peak_rss} exceeded rss_budget {rss_budget}"
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        exit_code = proc.returncode
                        break

                elapsed = time.monotonic() - t0
                if elapsed > timeout_sec and ret is None:
                    status = "CANCELLED"
                    reason = f"Timeout exceeded ({elapsed:.2f}s > {timeout_sec:.2f}s)"
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    exit_code = proc.returncode
                    break

                if ret is not None:
                    exit_code = ret
                    if ret != 0:
                        status = "FAILED"
                        reason = f"Subprocess exited with code {ret}"
                    break

                time.sleep(poll_interval_sec)

        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stdout_path, run_dir / "command_stdout.log")
        shutil.copy2(stderr_path, run_dir / "command_stderr.log")

    elapsed_wall = time.monotonic() - t0
    disk_after = shutil.disk_usage(cwd)
    artifact_bytes = sum(
        p.stat().st_size for p in run_dir.rglob("*") if p.is_file()
    )

    res = {
        "status": status,
        "reason": reason,
        "exit_code": exit_code,
        "command": cmd,
        "pre_available_ram_bytes": vm_before.available,
        "total_ram_bytes": vm_before.total,
        "rss_budget_bytes": rss_budget,
        "peak_rss_bytes": peak_rss,
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
        "rss_samples": samples,
        "polling_interval_sec": poll_interval_sec,
        "method": "psutil process-tree RSS polling (sampled estimate; num_workers=0)",
        "elapsed_wall_sec": round(elapsed_wall, 4),
        "disk_free_bytes": disk_after.free,
        "artifact_size_bytes": artifact_bytes,
    }
    (run_dir / "resource.json").write_text(
        json.dumps(res, indent=2) + "\n", encoding="utf-8"
    )
    return res
