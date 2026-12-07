"""Tests for DuckDB manifest initialization and pipeline gate enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest

from tracespoof.db import GateFailedError, ManifestDB

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"


def test_schema_init_and_gates(tmp_path: Path) -> None:
    db_path = tmp_path / "manifest.duckdb"
    with ManifestDB(db_path) as db:
        db.init_schema(SCHEMA_PATH)
        tables = db.list_tables()
        assert tables == [
            "eval_trials",
            "master_utterances",
            "pipeline_gates",
            "prompts",
            "run_environment",
            "speakers",
            "voice_profiles",
        ]

        # Idempotent re-init
        db.init_schema(SCHEMA_PATH)

        with pytest.raises(GateFailedError):
            db.require_gate("G0")

        db.record_gate("G0", passed=False, metrics={"reason": "test_fail"})
        with pytest.raises(GateFailedError):
            db.require_gate("G0")

        db.record_gate("G0", passed=True, metrics={"ok": True})
        gate = db.require_gate("G0")
        assert gate["passed"] is True
        assert gate["metrics"] == {"ok": True}

        db.record_environment(
            run_id="run_test_01",
            master_seed=20261207,
            gpu_name="GTX 1650",
            driver_version="621.47",
            ffmpeg_version="9.1",
            voicestudio_version="2026.1125.0",
            voicestudio_engine="omnivoice",
            config_sha256="abc123",
        )
        row = db.conn.execute(
            "SELECT gpu_name, voicestudio_engine FROM run_environment WHERE run_id = ?",
            ["run_test_01"],
        ).fetchone()
        assert row == ("GTX 1650", "omnivoice")
