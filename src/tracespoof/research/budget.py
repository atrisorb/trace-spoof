"""Cumulative active-time budget (336h), disk (160 GiB / >=40 GiB free), and GPU mutex guards."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from tracespoof.research import (
    HARD_STOP_NEW_EXPERIMENTS_HOURS,
    MAX_ADDITIONAL_DISK_GIB,
    MAX_BUDGET_HOURS,
    MIN_FREE_DISK_GIB,
)
from tracespoof.research.db import ResearchDB


class BudgetExceededError(RuntimeError):
    """Raised when the 336-hour cumulative active compute budget is exhausted."""


class DiskSpaceError(RuntimeError):
    """Raised when disk free space drops below 40 GiB or v2 usage exceeds 160 GiB."""


class GpuMutexError(RuntimeError):
    """Raised when another GPU workload holds the single-GPU lock."""


@dataclass(frozen=True)
class ResourceSnapshot:
    gpu_name: str
    vram_total_mib: float
    vram_used_mib: float
    vram_free_mib: float
    disk_free_gib: float
    v2_disk_used_gib: float


def query_gpu_info() -> tuple[str, float, float, float]:
    """Query GPU name, total/used/free VRAM in MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return parts[0], float(parts[1]), float(parts[2]), float(parts[3])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return "CPU/Unknown", 0.0, 0.0, 0.0


def dir_size_bytes(path: Path) -> int:
    """Recursively measure directory size in bytes."""
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                continue
    return total


def measure_resources(project_root: Path) -> ResourceSnapshot:
    """Capture current GPU VRAM and disk space metrics."""
    gpu_name, total_mib, used_mib, free_mib = query_gpu_info()
    usage = shutil.disk_usage(project_root)
    disk_free_gib = usage.free / (1024**3)
    v2_dir = project_root / "data" / "v2"
    v2_used_gib = dir_size_bytes(v2_dir) / (1024**3)
    return ResourceSnapshot(
        gpu_name=gpu_name,
        vram_total_mib=round(total_mib, 1),
        vram_used_mib=round(used_mib, 1),
        vram_free_mib=round(free_mib, 1),
        disk_free_gib=round(disk_free_gib, 2),
        v2_disk_used_gib=round(v2_used_gib, 3),
    )


def merge_intervals_seconds(intervals: list[tuple[float, float]]) -> float:
    """Compute union length of [start, end] intervals so simultaneous processes are never double-counted."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return 0.0
    valid.sort(key=lambda x: x[0])
    merged_start, merged_end = valid[0]
    total = 0.0
    for s, e in valid[1:]:
        if s <= merged_end:
            merged_end = max(merged_end, e)
        else:
            total += merged_end - merged_start
            merged_start, merged_end = s, e
    total += merged_end - merged_start
    return total


def get_cumulative_active_seconds(db: ResearchDB) -> float:
    """Return non-overlapping cumulative active compute seconds recorded in `resource_usage`."""
    rows = db.conn.execute(
        "SELECT interval_start_ts, interval_end_ts FROM resource_usage WHERE active_seconds > 0"
    ).fetchall()
    return merge_intervals_seconds([(float(r[0]), float(r[1])) for r in rows])


def get_budget_status(
    db: ResearchDB,
    project_root: Path,
    budget_hours: float = MAX_BUDGET_HOURS,
) -> dict[str, Any]:
    """Compute complete active-time budget and disk/VRAM headroom status."""
    active_s = get_cumulative_active_seconds(db)
    active_h = active_s / 3600.0
    remaining_h = max(0.0, budget_hours - active_h)
    snap = measure_resources(project_root)

    # Milestone checkpoints from PLAN_V2.md §6
    checkpoints = [
        {"name": "D0 Exhaustion (Phase 1)", "limit_h": 52.0},
        {"name": "Mid-Phase 2 Re-estimate", "limit_h": 120.0},
        {"name": "Safeguard Phase 3", "limit_h": 200.0},
        {"name": "D2 Confirmation Complete", "limit_h": 226.0},
        {"name": "D3/D4 Validation Complete", "limit_h": 278.0},
        {"name": "Finalization Target", "limit_h": 294.0},
        {"name": "No New Large Experiments", "limit_h": HARD_STOP_NEW_EXPERIMENTS_HOURS},
        {"name": "Hard Stop", "limit_h": budget_hours},
    ]

    return {
        "budget_hours": budget_hours,
        "reserve_hours": 42.0,
        "active_seconds": round(active_s, 2),
        "active_hours": round(active_h, 4),
        "remaining_hours": round(remaining_h, 4),
        "can_start_large_experiment": active_h < HARD_STOP_NEW_EXPERIMENTS_HOURS,
        "hard_stopped": active_h >= budget_hours,
        "disk_free_gib": snap.disk_free_gib,
        "min_free_disk_gib": MIN_FREE_DISK_GIB,
        "disk_free_ok": snap.disk_free_gib >= MIN_FREE_DISK_GIB,
        "v2_disk_used_gib": snap.v2_disk_used_gib,
        "max_additional_disk_gib": MAX_ADDITIONAL_DISK_GIB,
        "v2_disk_ok": snap.v2_disk_used_gib <= MAX_ADDITIONAL_DISK_GIB,
        "gpu_name": snap.gpu_name,
        "vram_total_mib": snap.vram_total_mib,
        "vram_used_mib": snap.vram_used_mib,
        "vram_free_mib": snap.vram_free_mib,
        "checkpoints": checkpoints,
    }


def check_preflight_guards(
    db: ResearchDB,
    project_root: Path,
    *,
    budget_hours: float = MAX_BUDGET_HOURS,
    is_large_experiment: bool = False,
) -> dict[str, Any]:
    """Verify budget, pause flag, and disk headroom before starting a batch."""
    paused = db.get_control("paused", {"paused": False})
    if paused and paused.get("paused"):
        raise RuntimeError(f"Research execution is PAUSED: {paused.get('reason')}. Run `tracespoof research resume`.")

    status = get_budget_status(db, project_root, budget_hours=budget_hours)
    if status["hard_stopped"]:
        raise BudgetExceededError(
            f"Cumulative active time ({status['active_hours']:.2f} h) reached hard limit ({budget_hours:.1f} h)."
        )
    if is_large_experiment and not status["can_start_large_experiment"]:
        raise BudgetExceededError(
            f"Cumulative active time ({status['active_hours']:.2f} h) >= {HARD_STOP_NEW_EXPERIMENTS_HOURS:.1f} h; "
            "no new large experiments permitted."
        )
    if not status["disk_free_ok"]:
        raise DiskSpaceError(
            f"Free disk space ({status['disk_free_gib']:.2f} GiB) is below minimum {MIN_FREE_DISK_GIB:.1f} GiB."
        )
    if not status["v2_disk_ok"]:
        raise DiskSpaceError(
            f"v2 additional disk usage ({status['v2_disk_used_gib']:.2f} GiB) exceeds cap {MAX_ADDITIONAL_DISK_GIB:.1f} GiB."
        )
    return status


class BudgetTracker:
    """Context manager recording active wall-clock intervals with 60-second heartbeat flushing."""

    def __init__(
        self,
        db: ResearchDB,
        project_root: Path,
        *,
        run_id: str,
        pipeline_id: str,
        heartbeat_interval_s: float = 60.0,
        budget_hours: float = MAX_BUDGET_HOURS,
    ) -> None:
        self.db = db
        self.project_root = Path(project_root)
        self.run_id = run_id
        self.pipeline_id = pipeline_id
        self.heartbeat_interval_s = heartbeat_interval_s
        self.budget_hours = budget_hours
        self._segment_start: float = 0.0
        self._total_active_s: float = 0.0

    @property
    def total_active_seconds(self) -> float:
        return self._total_active_s

    def __enter__(self) -> Self:
        check_preflight_guards(self.db, self.project_root, budget_hours=self.budget_hours)
        self._segment_start = time.time()
        return self

    def heartbeat(self, event_kind: str = "heartbeat", notes: str = "", force: bool = False) -> float:
        """Flush elapsed active time to `resource_usage` every 60s (or immediately if `force=True`)."""
        now = time.time()
        elapsed = now - self._segment_start
        if not force and elapsed < self.heartbeat_interval_s:
            return self._total_active_s
        if elapsed > 0.0:
            snap = measure_resources(self.project_root)
            self.db.conn.execute(
                """
                INSERT INTO resource_usage (
                    usage_id, run_id, pipeline_id, event_kind,
                    interval_start_ts, interval_end_ts, active_seconds,
                    gpu_name, vram_used_mib, vram_free_mib, disk_free_gib, v2_disk_used_gib, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    f"ru_{uuid.uuid4().hex[:16]}",
                    self.run_id,
                    self.pipeline_id,
                    event_kind,
                    self._segment_start,
                    now,
                    elapsed,
                    snap.gpu_name,
                    snap.vram_used_mib,
                    snap.vram_free_mib,
                    snap.disk_free_gib,
                    snap.v2_disk_used_gib,
                    notes,
                ],
            )
            self._total_active_s += elapsed
            self._segment_start = now
        # Verify remaining budget after flush
        status = get_budget_status(self.db, self.project_root, budget_hours=self.budget_hours)
        if status["hard_stopped"]:
            raise BudgetExceededError(
                f"Budget hard stop reached during {self.pipeline_id}: {status['active_hours']:.2f} h."
            )
        if not status["disk_free_ok"]:
            raise DiskSpaceError(
                f"Free disk space dropped to {status['disk_free_gib']:.2f} GiB (< {MIN_FREE_DISK_GIB} GiB)."
            )
        return self._total_active_s

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        kind = "failure" if exc_type is not None else "completion"
        try:
            self.heartbeat(event_kind=kind, notes=str(exc_val) if exc_val else "", force=True)
        except (BudgetExceededError, DiskSpaceError):
            if exc_type is None:
                raise


def _pid_is_alive(pid: int) -> bool:
    """Cross-platform check whether a process ID is currently alive (safe on Windows)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class GpuMutex:
    """File-based single-GPU-load mutex (`data/v2/.gpu.lock`) with stale-PID detection."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path)

    def __enter__(self) -> Self:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            content = self.lock_path.read_text(encoding="utf-8").strip()
            try:
                pid = int(content.split(":")[0])
            except ValueError:
                pid = -1
            if _pid_is_alive(pid):
                raise GpuMutexError(
                    f"Single-GPU mutex is currently held by PID {pid} ({self.lock_path}). "
                    "Only one GPU load is permitted at a time."
                )
            # Stale lock
            self.lock_path.unlink(missing_ok=True)
        self.lock_path.write_text(f"{os.getpid()}:{time.time():.0f}", encoding="utf-8")
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.lock_path.unlink(missing_ok=True)
