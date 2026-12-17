"""Acceptance tests for TRACE-Spoof 2.0 core: DB, atomic writes, quarantine, gates, budget, rights."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tracespoof.research.budget import (
    BudgetExceededError,
    GpuMutex,
    GpuMutexError,
    check_preflight_guards,
    get_cumulative_active_seconds,
    merge_intervals_seconds,
)
from tracespoof.research.db import (
    ResearchDB,
    ResearchGateError,
    atomic_write_bytes,
    atomic_write_json,
    derive_id,
    sha256_file,
    verify_or_quarantine,
)
from tracespoof.research.rights import (
    PermissionDeniedError,
    check_permission,
    revoke_permission,
    seed_permissions,
)

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "sql" / "research_schema.sql"


def _make_db(tmp_path: Path) -> ResearchDB:
    db = ResearchDB(tmp_path / "research.duckdb")
    db.init_schema(SCHEMA_PATH)
    return db


def test_research_db_init_creates_all_15_tables_and_default_cohorts(tmp_path: Path) -> None:
    with _make_db(tmp_path) as db:
        tables = db.list_tables()
        expected = {
            "audio_quality", "calibration_runs", "channel_transforms", "cohorts",
            "control_state", "detector_runs", "generation_runs", "participants",
            "permissions", "release_assets", "research_gates", "research_runs",
            "resource_usage", "source_assets", "statistical_tests",
        }
        assert expected.issubset(set(tables))
        assert db.is_d2_blinded() is True
        cohorts = [r[0] for r in db.conn.execute("SELECT cohort_id FROM cohorts ORDER BY cohort_id").fetchall()]
        assert cohorts == ["D0", "D1", "D2", "D3", "D4"]


def test_derive_id_deterministic_and_sensitive_to_inputs() -> None:
    id1 = derive_id("D0", "abc123", {"k": 1, "m": 2}, version="v2", prefix="tst")
    id2 = derive_id("D0", "abc123", {"m": 2, "k": 1}, version="v2", prefix="tst")
    id3 = derive_id("D1", "abc123", {"k": 1, "m": 2}, version="v2", prefix="tst")
    assert id1 == id2
    assert id1 != id3
    assert id1.startswith("tst_")


def test_atomic_write_and_verify_or_quarantine(tmp_path: Path) -> None:
    f = tmp_path / "artifact.bin"
    qdir = tmp_path / "quarantine"
    sha = atomic_write_bytes(f, b"hello trace-spoof 2.0")
    assert sha == sha256_file(f)
    assert verify_or_quarantine(f, sha, qdir) is True

    # Corrupt file -> must fail and be quarantined
    f.write_bytes(b"corrupted")
    assert verify_or_quarantine(f, sha, qdir) is False
    assert not f.exists()
    assert len(list(qdir.glob("*corrupted*")) + list(qdir.glob("*artifact.bin"))) == 1

    # Empty file -> must be quarantined
    f2 = tmp_path / "empty.bin"
    f2.write_bytes(b"")
    assert verify_or_quarantine(f2, None, qdir) is False
    assert not f2.exists()


def test_gate_never_passes_when_checks_skipped(tmp_path: Path) -> None:
    with _make_db(tmp_path) as db:
        r_json, r_md = db.record_gate(
            gate_id="G8",
            pipeline_id="P8",
            run_id="run_test_1",
            status="PASSED",
            active_seconds=1.5,
            metrics={"ok": True},
            anomalies=[],
            reports_dir=tmp_path / "reports",
            skipped_checks=["full_eval_wav_sha256"],
        )
        assert r_json.exists() and r_md.exists()
        g = db.get_gate("G8")
        assert g is not None
        assert g["status"] == "PARTIAL"
        with pytest.raises(ResearchGateError):
            db.require_gate("G8")


def test_rights_cc_by_never_grants_speaker_permission_and_revocation_blocks(tmp_path: Path) -> None:
    with _make_db(tmp_path) as db:
        inserted = seed_permissions(db)
        assert inserted > 0

        # Analysis on LibriSpeech D0 is authorized, but speaker_permission is UNVERIFIED
        perm = check_permission(db, "cohort:D0:librispeech_en", "analysis")
        assert perm["status"] == "AUTHORIZED"
        assert perm["speaker_permission"] == "UNVERIFIED"

        # Requiring explicit speaker consent must fail
        with pytest.raises(PermissionDeniedError):
            check_permission(db, "cohort:D0:librispeech_en", "analysis", require_speaker_consent=True)

        # Generation on CC-BY speakers without consent is UNVERIFIED -> blocked
        with pytest.raises(PermissionDeniedError):
            check_permission(db, "cohort:D0:librispeech_en", "generation")

        # Historical D0 clones redistribution is PROHIBITED -> blocked
        with pytest.raises(PermissionDeniedError):
            check_permission(db, "cohort:D0:omnivoice_cloned", "redistribution")

        # Missing scope -> blocked
        with pytest.raises(PermissionDeniedError):
            check_permission(db, "cohort:D99:unknown", "analysis")

        # Revocation immediately blocks previously authorized scope
        n_rev = revoke_permission(db, "cohort:D0:librispeech_en", "analysis", reason="Test revocation")
        assert n_rev == 1
        with pytest.raises(PermissionDeniedError):
            check_permission(db, "cohort:D0:librispeech_en", "analysis")


def test_merge_intervals_never_double_counts_simultaneous_processes() -> None:
    # Two overlapping [0, 100] and [50, 150] plus disjoint [200, 260] -> 150 + 60 = 210s
    merged = merge_intervals_seconds([(0.0, 100.0), (50.0, 150.0), (200.0, 260.0)])
    assert abs(merged - 210.0) < 1e-9
    assert merge_intervals_seconds([]) == 0.0
    assert merge_intervals_seconds([(10.0, 10.0), (20.0, 5.0)]) == 0.0


def test_budget_hard_stop_and_pause_guards(tmp_path: Path) -> None:
    with _make_db(tmp_path) as db:
        # Insert 325 hours of active time -> large experiment blocked, normal still allowed
        db.conn.execute(
            """
            INSERT INTO resource_usage (usage_id, run_id, pipeline_id, event_kind, interval_start_ts, interval_end_ts, active_seconds)
            VALUES ('u1', 'r1', 'P15', 'heartbeat', 0.0, ?, ?)
            """,
            [325.0 * 3600.0, 325.0 * 3600.0],
        )
        assert abs(get_cumulative_active_seconds(db) - 325.0 * 3600.0) < 1e-3
        with pytest.raises(BudgetExceededError):
            check_preflight_guards(db, tmp_path, is_large_experiment=True)

        # Insert up to 336 hours -> hard stop on ALL runs
        db.conn.execute(
            """
            INSERT INTO resource_usage (usage_id, run_id, pipeline_id, event_kind, interval_start_ts, interval_end_ts, active_seconds)
            VALUES ('u2', 'r1', 'P15', 'heartbeat', ?, ?, ?)
            """,
            [325.0 * 3600.0, 336.5 * 3600.0, 11.5 * 3600.0],
        )
        with pytest.raises(BudgetExceededError):
            check_preflight_guards(db, tmp_path, is_large_experiment=False)

    # Pause guard
    with _make_db(tmp_path / "p2") as db2:
        db2.set_control("paused", {"paused": True, "reason": "maintenance"})
        with pytest.raises(RuntimeError, match="PAUSED"):
            check_preflight_guards(db2, tmp_path)


def test_gpu_mutex_blocks_concurrent_lock_and_cleans_stale(tmp_path: Path) -> None:
    lock = tmp_path / ".gpu.lock"
    with GpuMutex(lock):
        assert lock.exists()
        with pytest.raises(GpuMutexError), GpuMutex(lock):
            pass
    assert not lock.exists()

    # Stale PID lockfile should be automatically cleared
    lock.write_text("99999999:0", encoding="utf-8")
    with GpuMutex(lock):
        assert lock.read_text(encoding="utf-8").startswith(f"{os.getpid()}:")
    assert not lock.exists()


def test_atomic_write_json_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "data.json"
    sha = atomic_write_json(p, {"b": 2, "a": 1})
    assert p.exists()
    assert sha == sha256_file(p)
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
