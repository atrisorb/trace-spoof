"""DuckDB research store, deterministic IDs, atomic writes, quarantine, and G8–G20 gates."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

import duckdb

GateStatus = Literal["PASSED", "FAILED", "PARTIAL", "BLOCKED", "NOT_APPLICABLE"]
VALID_GATE_STATUSES: frozenset[str] = frozenset(
    {"PASSED", "FAILED", "PARTIAL", "BLOCKED", "NOT_APPLICABLE"}
)


def derive_id(
    cohort: str,
    source_hash: str,
    params: dict[str, Any] | str,
    version: str = "v2",
    prefix: str = "",
) -> str:
    """Derive a deterministic, collision-resistant ID from cohort, source hash, params, and version."""
    canonical_params = (
        params if isinstance(params, str) else json.dumps(params, sort_keys=True, ensure_ascii=False)
    )
    payload = f"{cohort}|{source_hash}|{canonical_params}|{version}".encode()
    digest = hashlib.sha256(payload).hexdigest()[:20]
    return f"{prefix}_{digest}" if prefix else digest


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(target: Path, data: bytes) -> str:
    """Atomically write bytes to `target` via temp file + os.replace; returns SHA-256."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return hashlib.sha256(data).hexdigest()


def atomic_write_text(target: Path, text: str, encoding: str = "utf-8") -> str:
    """Atomically write UTF-8 text to `target`; returns SHA-256 of encoded bytes."""
    return atomic_write_bytes(target, text.encode(encoding))


def atomic_write_json(target: Path, payload: Any) -> str:
    """Atomically write deterministic pretty JSON to `target`; returns SHA-256."""
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n"
    return atomic_write_text(target, text)


def verify_or_quarantine(
    file_path: Path,
    expected_sha256: str | None,
    quarantine_dir: Path,
    reason: str = "hash_mismatch",
) -> bool:
    """Verify file existence and SHA-256 before reuse; move corrupt/incomplete files to quarantine."""
    p = Path(file_path)
    if not p.exists():
        return False
    if p.stat().st_size == 0:
        _move_to_quarantine(p, quarantine_dir, f"{reason}_empty")
        return False
    if expected_sha256 is not None:
        actual = sha256_file(p)
        if actual != expected_sha256:
            _move_to_quarantine(p, quarantine_dir, f"{reason}_sha")
            return False
    return True


def _move_to_quarantine(file_path: Path, quarantine_dir: Path, reason: str) -> Path:
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = quarantine_dir / f"{ts}__{reason}__{file_path.name}"
    shutil.move(str(file_path), str(dest))
    return dest


def get_git_commit(project_root: Path) -> str:
    """Return current short git commit hash, or 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class ResearchGateError(RuntimeError):
    """Raised when a prerequisite v2 research gate has not PASSED."""


class ResearchDB:
    """Transactional DuckDB store for TRACE-Spoof 2.0 (`data/v2/research.duckdb`)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: duckdb.DuckDBPyConnection | None = None

    def connect(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            self._conn = duckdb.connect(str(self.db_path))
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    @property
    def conn(self) -> duckdb.DuckDBPyConnection:
        return self.connect()

    def init_schema(self, schema_sql_path: Path | None = None) -> None:
        """Apply idempotent DDL from `sql/research_schema.sql`."""
        if schema_sql_path is None:
            schema_sql_path = Path.cwd() / "sql" / "research_schema.sql"
        sql = Path(schema_sql_path).read_text(encoding="utf-8")
        self.conn.execute(sql)
        self._ensure_default_cohorts()
        self._ensure_default_control_state()

    def _ensure_default_cohorts(self) -> None:
        defaults = [
            ("D0", "exploratory", "v1 baseline historical cohort (20 speakers, 500 prompts, 24,500 trials)", False, False),
            ("D1", "development", "v2 development, polarity, threshold, and calibration cohort", False, False),
            ("D2", "prospective_confirm", "v2 prospective confirmatory cohort (blinded until QC lock)", True, False),
            ("D3", "second_generator", "v2 second TTS generator validation cohort (Supertonic 3 / Chatterbox)", False, False),
            ("D4", "external_corpus", "v2 external corpus generalization cohort (MLAAD + M-AILABS)", False, False),
        ]
        for cid, role, desc, blinded, frozen in defaults:
            self.conn.execute(
                """
                INSERT INTO cohorts (cohort_id, role, description, blinded, frozen)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (cohort_id) DO NOTHING
                """,
                [cid, role, desc, blinded, frozen],
            )

    def _ensure_default_control_state(self) -> None:
        defaults = {
            "paused": {"paused": False, "reason": None, "updated_at": datetime.now(UTC).isoformat()},
            "d2_blinded": {"blinded": True, "unlocked_at": None, "reason": "Prospective blinding before P16"},
            "checkpoint": {"last_pipeline": None, "next_operation": "tracespoof research audit --cohort D0"},
        }
        for k, v in defaults.items():
            self.conn.execute(
                """
                INSERT INTO control_state (key, value_json)
                VALUES (?, ?)
                ON CONFLICT (key) DO NOTHING
                """,
                [k, json.dumps(v, sort_keys=True)],
            )

    def get_control(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value_json FROM control_state WHERE key = ?", [key]).fetchone()
        if row is None:
            return default
        return json.loads(row[0])

    def set_control(self, key: str, value: Any) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO control_state (key, value_json, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            """,
            [key, json.dumps(value, sort_keys=True, ensure_ascii=False)],
        )

    def is_d2_blinded(self) -> bool:
        val = self.get_control("d2_blinded", {"blinded": True})
        return bool(val.get("blinded", True))

    def start_run(
        self,
        *,
        pipeline_id: str,
        phase: int | None,
        cohort_id: str | None,
        config_sha256: str,
        project_root: Path,
        seed: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> str:
        run_id = f"{pipeline_id}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        self.conn.execute(
            """
            INSERT INTO research_runs (
                run_id, pipeline_id, phase, cohort_id, git_commit, python_version,
                config_sha256, seed, status, params_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?)
            """,
            [
                run_id,
                pipeline_id,
                phase,
                cohort_id,
                get_git_commit(project_root),
                platform.python_version(),
                config_sha256,
                seed,
                json.dumps(params or {}, sort_keys=True, ensure_ascii=False),
            ],
        )
        return run_id

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        active_seconds: float,
        anomalies: list[str] | None = None,
        summary: dict[str, Any] | None = None,
    ) -> None:
        self.conn.execute(
            """
            UPDATE research_runs
            SET status = ?,
                finished_at = CURRENT_TIMESTAMP,
                active_seconds = ?,
                anomalies_json = ?,
                summary_json = ?
            WHERE run_id = ?
            """,
            [
                status,
                float(active_seconds),
                json.dumps(anomalies or [], ensure_ascii=False),
                json.dumps(summary or {}, sort_keys=True, ensure_ascii=False, default=str),
                run_id,
            ],
        )

    def record_gate(
        self,
        *,
        gate_id: str,
        pipeline_id: str,
        run_id: str,
        status: GateStatus,
        active_seconds: float,
        metrics: dict[str, Any],
        anomalies: list[str],
        reports_dir: Path,
        notes: str = "",
        skipped_checks: list[str] | None = None,
    ) -> tuple[Path, Path]:
        """Record a G8–G20 gate result in DuckDB and emit atomic JSON + Markdown reports.

        Invariant from PLAN_V2.md §2: NEVER pass a gate if any required check was skipped.
        """
        if status not in VALID_GATE_STATUSES:
            raise ValueError(f"Invalid gate status: {status}")

        effective_anomalies = list(anomalies)
        effective_status: GateStatus = status
        if skipped_checks:
            for chk in skipped_checks:
                effective_anomalies.append(f"Skipped check prevents PASSED status: {chk}")
            if effective_status == "PASSED":
                effective_status = "PARTIAL"

        reports_dir = Path(reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        json_path = reports_dir / f"{gate_id.lower()}_{pipeline_id.lower()}.json"
        md_path = reports_dir / f"{gate_id.lower()}_{pipeline_id.lower()}.md"

        payload = {
            "gate_id": gate_id,
            "pipeline_id": pipeline_id,
            "run_id": run_id,
            "status": effective_status,
            "checked_at": datetime.now(UTC).isoformat(),
            "active_seconds": round(float(active_seconds), 3),
            "anomalies_count": len(effective_anomalies),
            "anomalies": effective_anomalies,
            "skipped_checks": list(skipped_checks or []),
            "notes": notes,
            "metrics": metrics,
        }
        atomic_write_json(json_path, payload)

        md_lines = [
            f"# Gate {gate_id} ({pipeline_id}) — `{effective_status}`",
            "",
            f"- **Run ID**: `{run_id}`",
            f"- **Checked at (UTC)**: `{payload['checked_at']}`",
            f"- **Active time**: `{active_seconds:.2f} s`",
            f"- **Anomalies**: `{len(effective_anomalies)}`",
        ]
        if notes:
            md_lines.append(f"- **Notes**: {notes}")
        md_lines.extend(["", "## Key Metrics", "", "```json", json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=False, default=str), "```", ""])
        if effective_anomalies:
            md_lines.append("## Anomalies")
            md_lines.append("")
            for a in effective_anomalies:
                md_lines.append(f"- {a}")
            md_lines.append("")
        atomic_write_text(md_path, "\n".join(md_lines))

        self.conn.execute(
            """
            INSERT OR REPLACE INTO research_gates (
                gate_id, pipeline_id, run_id, status, checked_at, active_seconds,
                report_json_path, report_md_path, anomalies_count, metrics_json, anomalies_json, notes
            ) VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                gate_id,
                pipeline_id,
                run_id,
                effective_status,
                float(active_seconds),
                str(json_path),
                str(md_path),
                len(effective_anomalies),
                json.dumps(metrics, sort_keys=True, ensure_ascii=False, default=str),
                json.dumps(effective_anomalies, ensure_ascii=False),
                notes,
            ],
        )
        return json_path, md_path

    def get_gate(self, gate_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT gate_id, pipeline_id, run_id, status, checked_at, active_seconds,
                   report_json_path, report_md_path, anomalies_count, metrics_json, anomalies_json, notes
            FROM research_gates WHERE gate_id = ?
            """,
            [gate_id],
        ).fetchone()
        if row is None:
            return None
        return {
            "gate_id": row[0],
            "pipeline_id": row[1],
            "run_id": row[2],
            "status": row[3],
            "checked_at": row[4],
            "active_seconds": row[5],
            "report_json_path": row[6],
            "report_md_path": row[7],
            "anomalies_count": row[8],
            "metrics": json.loads(row[9]),
            "anomalies": json.loads(row[10]),
            "notes": row[11],
        }

    def list_gates(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT gate_id, pipeline_id, run_id, status, checked_at, active_seconds, anomalies_count
            FROM research_gates ORDER BY gate_id
            """
        ).fetchall()
        return [
            {
                "gate_id": r[0],
                "pipeline_id": r[1],
                "run_id": r[2],
                "status": r[3],
                "checked_at": r[4],
                "active_seconds": r[5],
                "anomalies_count": r[6],
            }
            for r in rows
        ]

    def require_gate(self, gate_id: str) -> dict[str, Any]:
        gate = self.get_gate(gate_id)
        if gate is None or gate["status"] != "PASSED":
            state = gate["status"] if gate else "MISSING"
            raise ResearchGateError(
                f"Prerequisite research gate '{gate_id}' has not PASSED (current status: {state})."
            )
        return gate

    def list_tables(self) -> list[str]:
        rows = self.conn.execute("SHOW TABLES").fetchall()
        return sorted(r[0] for r in rows)
