"""Centralized filesystem paths for TRACE-Spoof 2.0 (isolated from v1 D0 stores)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResearchPaths:
    project_root: Path
    v1_manifest_db: Path
    v1_store_dir: Path
    v2_root: Path
    v2_db: Path
    v2_reports: Path
    v2_snapshots: Path
    v2_quarantine: Path
    v2_gpu_lock: Path
    schema_sql: Path

    @classmethod
    def from_root(cls, project_root: Path | None = None) -> ResearchPaths:
        root = Path(project_root or Path.cwd()).resolve()
        v2 = root / "data" / "v2"
        return cls(
            project_root=root,
            v1_manifest_db=root / "data" / "store" / "manifest.duckdb",
            v1_store_dir=root / "data" / "store",
            v2_root=v2,
            v2_db=v2 / "research.duckdb",
            v2_reports=v2 / "reports",
            v2_snapshots=v2 / "snapshots",
            v2_quarantine=v2 / "quarantine",
            v2_gpu_lock=v2 / ".gpu.lock",
            schema_sql=root / "sql" / "research_schema.sql",
        )

    def ensure_dirs(self) -> None:
        self.v2_root.mkdir(parents=True, exist_ok=True)
        self.v2_reports.mkdir(parents=True, exist_ok=True)
        self.v2_snapshots.mkdir(parents=True, exist_ok=True)
        self.v2_quarantine.mkdir(parents=True, exist_ok=True)

    def pipeline_dir(self, pipeline_id: str) -> Path:
        p = self.v2_root / pipeline_id.lower()
        p.mkdir(parents=True, exist_ok=True)
        return p
