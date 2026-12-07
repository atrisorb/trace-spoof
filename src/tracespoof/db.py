"""DuckDB manifest database access and pipeline gate enforcement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import duckdb


class GateFailedError(RuntimeError):
    """Raised when a prerequisite pipeline gate has not passed."""


class ManifestDB:
    """Transactional wrapper around data/store/manifest.duckdb."""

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

    def init_schema(self, schema_sql_path: Path) -> None:
        """Apply idempotent DDL statements from sql/schema.sql."""
        sql = Path(schema_sql_path).read_text(encoding="utf-8")
        self.conn.execute(sql)

    def record_environment(
        self,
        *,
        run_id: str,
        master_seed: int,
        gpu_name: str,
        driver_version: str,
        ffmpeg_version: str,
        voicestudio_version: str,
        voicestudio_engine: str,
        config_sha256: str,
    ) -> None:
        """Insert or replace a verified run_environment snapshot."""
        self.conn.execute(
            """
            INSERT OR REPLACE INTO run_environment (
                run_id, master_seed, gpu_name, driver_version,
                ffmpeg_version, voicestudio_version, voicestudio_engine, config_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                run_id,
                master_seed,
                gpu_name,
                driver_version,
                ffmpeg_version,
                voicestudio_version,
                voicestudio_engine,
                config_sha256,
            ],
        )

    def record_gate(self, gate_id: str, passed: bool, metrics: dict[str, Any]) -> None:
        """Upsert a pipeline gate status and its diagnostic metrics."""
        self.conn.execute(
            """
            INSERT OR REPLACE INTO pipeline_gates (gate_id, passed, checked_at, metrics_json)
            VALUES (?, ?, CURRENT_TIMESTAMP, ?)
            """,
            [gate_id, passed, json.dumps(metrics, sort_keys=True, ensure_ascii=False)],
        )

    def get_gate(self, gate_id: str) -> dict[str, Any] | None:
        """Return gate record or None if not yet evaluated."""
        row = self.conn.execute(
            "SELECT gate_id, passed, checked_at, metrics_json FROM pipeline_gates WHERE gate_id = ?",
            [gate_id],
        ).fetchone()
        if row is None:
            return None
        return {
            "gate_id": row[0],
            "passed": bool(row[1]),
            "checked_at": row[2],
            "metrics": json.loads(row[3]),
        }

    def require_gate(self, gate_id: str) -> dict[str, Any]:
        """Abort if a prerequisite gate has not passed."""
        gate = self.get_gate(gate_id)
        if gate is None or not gate["passed"]:
            raise GateFailedError(
                f"Prerequisite gate '{gate_id}' has not passed. "
                f"Run the preceding pipeline first (current state: {gate})."
            )
        return gate

    def list_tables(self) -> list[str]:
        rows = self.conn.execute("SHOW TABLES").fetchall()
        return sorted(r[0] for r in rows)
