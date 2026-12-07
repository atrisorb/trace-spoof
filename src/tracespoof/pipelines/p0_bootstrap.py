"""Pipeline P0: Environment verification, DB bootstrap, and VoiceStudio MCP handshake."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tracespoof.config import TraceSpoofConfig, load_configs
from tracespoof.db import ManifestDB
from tracespoof.mcp_client import VoiceStudioMCPClient

MIN_FREE_DISK_GB = 25.0


@dataclass(frozen=True)
class P0Result:
    passed: bool
    run_id: str
    metrics: dict[str, Any]
    failures: list[str]


def _run_cmd(cmd: list[str], timeout_s: int = 15) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()
    except FileNotFoundError:
        return 127, f"Command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, f"Command timed out: {' '.join(cmd)}"


def check_cuda_and_gpu() -> dict[str, Any]:
    """Check PyTorch CUDA availability and query nvidia-smi metadata."""
    import torch

    cuda_available = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "NONE"

    driver_version = "UNKNOWN"
    free_vram_mib: int | None = None
    rc, out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.free",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc == 0 and out:
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            if not cuda_available:
                gpu_name = parts[0]
            driver_version = parts[1]
            try:
                free_vram_mib = int(float(parts[2]))
            except ValueError:
                free_vram_mib = None

    return {
        "cuda_available": cuda_available,
        "torch_version": torch.__version__,
        "gpu_name": gpu_name,
        "driver_version": driver_version,
        "free_vram_mib": free_vram_mib,
    }


def check_ffmpeg() -> dict[str, Any]:
    """Verify ffmpeg binary, libopus encoder/decoder, and libsoxr resampler support."""
    rc_v, out_v = _run_cmd(["ffmpeg", "-version"])
    version_line = out_v.splitlines()[0] if rc_v == 0 and out_v else "MISSING"

    rc_c, out_c = _run_cmd(["ffmpeg", "-codecs"])
    has_libopus = rc_c == 0 and "libopus" in out_c

    rc_f, out_f = _run_cmd(["ffmpeg", "-filters"])
    has_soxr = (rc_v == 0 and "--enable-libsoxr" in out_v) or (rc_f == 0 and "soxr" in out_f)

    return {
        "ffmpeg_ok": rc_v == 0,
        "ffmpeg_version": version_line,
        "has_libopus": has_libopus,
        "has_soxr": has_soxr,
    }


def check_disk_space(root: Path) -> dict[str, Any]:
    """Return free disk space in GB on the workspace volume."""
    usage = shutil.disk_usage(root)
    free_gb = round(usage.free / (1024**3), 2)
    return {
        "path": str(root.resolve()),
        "free_disk_gb": free_gb,
        "min_required_gb": MIN_FREE_DISK_GB,
    }


def check_voicestudio(cfg: TraceSpoofConfig) -> dict[str, Any]:
    """Perform MCP Streamable HTTP handshake and check_health against VoiceStudio."""
    vs = cfg.experiment.voicestudio
    try:
        with VoiceStudioMCPClient(
            mcp_url=vs.mcp_url,
            client_id=vs.client_id_header,
            timeout_s=min(vs.request_timeout_s, 30),
        ) as client:
            health = client.health_check()
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "status": "unreachable",
            "engine": "UNKNOWN",
            "version": "UNKNOWN",
            "error": str(exc),
        }

    status = str(health.get("status", "unknown")).lower()
    engine = str(
        health.get("engine")
        or health.get("active_engine")
        or health.get("tts_engine")
        or "UNKNOWN"
    )
    version = str(health.get("version") or health.get("app_version") or "UNKNOWN")
    return {
        "reachable": True,
        "status": status,
        "engine": engine,
        "version": version,
        "raw": health,
    }


def run_p0(
    project_root: Path | None = None,
    experiment_config: Path | None = None,
    *,
    skip_voicestudio: bool = False,
) -> P0Result:
    """Execute Pipeline P0 and evaluate blocking Gate G0."""
    root = (project_root or Path.cwd()).resolve()
    cfg = load_configs(project_root=root, experiment_config=experiment_config)

    db_path = root / "data" / "store" / "manifest.duckdb"
    schema_path = root / "sql" / "schema.sql"

    gpu_info = check_cuda_and_gpu()
    ffmpeg_info = check_ffmpeg()
    disk_info = check_disk_space(root)
    vs_info = (
        {
            "reachable": False,
            "status": "skipped",
            "engine": cfg.experiment.voicestudio.primary_engine,
            "version": "skipped",
        }
        if skip_voicestudio
        else check_voicestudio(cfg)
    )

    failures: list[str] = []
    if not gpu_info["cuda_available"]:
        failures.append("CUDA is not available in PyTorch (torch.cuda.is_available() == False)")
    if not ffmpeg_info["has_libopus"]:
        failures.append("ffmpeg does not report libopus codec support")
    if not ffmpeg_info["has_soxr"]:
        failures.append("ffmpeg does not report libsoxr resampler support")
    if disk_info["free_disk_gb"] < MIN_FREE_DISK_GB:
        failures.append(
            f"Insufficient free disk space: {disk_info['free_disk_gb']} GB < {MIN_FREE_DISK_GB} GB"
        )
    if not skip_voicestudio:
        if vs_info["status"] != "ok":
            failures.append(
                f"VoiceStudio health check failed: status={vs_info['status']} "
                f"(error={vs_info.get('error', 'none')})"
            )
        expected_engine = cfg.experiment.voicestudio.primary_engine.lower()
        actual_engine = str(vs_info["engine"]).lower()
        if actual_engine != expected_engine:
            failures.append(
                f"VoiceStudio engine mismatch: expected '{expected_engine}', got '{vs_info['engine']}'"
            )

    passed = len(failures) == 0
    run_id = f"run_{uuid.uuid4().hex[:12]}"

    metrics: dict[str, Any] = {
        "run_id": run_id,
        "config_sha256": cfg.config_sha256,
        "gpu": gpu_info,
        "ffmpeg": ffmpeg_info,
        "disk": disk_info,
        "voicestudio": {k: v for k, v in vs_info.items() if k != "raw"},
        "failures": failures,
    }

    with ManifestDB(db_path) as db:
        db.init_schema(schema_path)
        db.record_environment(
            run_id=run_id,
            master_seed=cfg.experiment.project.master_seed,
            gpu_name=str(gpu_info["gpu_name"]),
            driver_version=str(gpu_info["driver_version"]),
            ffmpeg_version=str(ffmpeg_info["ffmpeg_version"]),
            voicestudio_version=str(vs_info["version"]),
            voicestudio_engine=str(vs_info["engine"]),
            config_sha256=cfg.config_sha256,
        )
        db.record_gate("G0", passed=passed, metrics=metrics)

    return P0Result(passed=passed, run_id=run_id, metrics=metrics, failures=failures)
