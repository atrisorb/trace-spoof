"""Tests for VoiceStudio MCP response parsing and Pipeline P0 gate logic."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx

from tracespoof.mcp_client import VoiceStudioMCPClient
from tracespoof.pipelines.p0_bootstrap import run_p0
from tracespoof.protocols import SynthesisBackend

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mcp_client_implements_protocol() -> None:
    client = VoiceStudioMCPClient()
    assert isinstance(client, SynthesisBackend)
    client.close()


def test_mcp_sse_parsing() -> None:
    sse_body = (
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":2,"result":{"structuredContent":{"status":"ok","engine":"omnivoice"}}}\n\n'
    )
    resp = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=sse_body,
        request=httpx.Request("POST", "http://127.0.0.1:3802/mcp/"),
    )
    parsed = VoiceStudioMCPClient._parse_response(resp)
    assert parsed["result"]["structuredContent"]["engine"] == "omnivoice"


def test_mcp_fastmcp_string_result_unwrap() -> None:
    client = VoiceStudioMCPClient()
    client._initialized = True
    with patch.object(
        client,
        "_rpc",
        return_value={
            "structuredContent": {
                "result": '{"status": "ok", "engine": "omnivoice", "version": "2026.1125.0"}'
            }
        },
    ):
        health = client.health_check()
    client.close()
    assert health["status"] == "ok"
    assert health["engine"] == "omnivoice"
    assert health["version"] == "2026.1125.0"


def test_p0_gate_passes_with_mocked_checks(tmp_path: Path) -> None:
    # Copy configs and schema into isolated temp workspace
    (tmp_path / "configs").mkdir()
    (tmp_path / "sql").mkdir()
    for name in ("experiment_matrix.yaml", "voice_design_grid.yaml", "detectors.yaml"):
        (tmp_path / "configs" / name).write_bytes((REPO_ROOT / "configs" / name).read_bytes())
    (tmp_path / "sql" / "schema.sql").write_bytes((REPO_ROOT / "sql" / "schema.sql").read_bytes())

    with (
        patch(
            "tracespoof.pipelines.p0_bootstrap.check_cuda_and_gpu",
            return_value={
                "cuda_available": True,
                "torch_version": "2.6.0+cu124",
                "gpu_name": "NVIDIA GeForce GTX 1650",
                "driver_version": "621.47",
                "free_vram_mib": 3600,
            },
        ),
        patch(
            "tracespoof.pipelines.p0_bootstrap.check_ffmpeg",
            return_value={
                "ffmpeg_ok": True,
                "ffmpeg_version": "ffmpeg version 9.1",
                "has_libopus": True,
                "has_soxr": True,
            },
        ),
        patch(
            "tracespoof.pipelines.p0_bootstrap.check_disk_space",
            return_value={"path": str(tmp_path), "free_disk_gb": 120.0, "min_required_gb": 25.0},
        ),
        patch(
            "tracespoof.pipelines.p0_bootstrap.check_voicestudio",
            return_value={
                "reachable": True,
                "status": "ok",
                "engine": "omnivoice",
                "version": "2026.1125.0",
            },
        ),
    ):
        res = run_p0(project_root=tmp_path)
        assert res.passed is True
        assert res.failures == []
        assert (tmp_path / "data" / "store" / "manifest.duckdb").exists()
