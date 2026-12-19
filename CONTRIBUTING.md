# Contributing to TRACE-Spoof 2.0

Thank you for your interest in contributing to TRACE-Spoof 2.0.

## Core Principles
1. **Immutability of `D0`**: Never modify historical baseline artifacts (`data/store/manifest.duckdb`, `data/master_wav`, `data/matrix_eval`, `P0`–`P7`).
2. **Rights-First Governance**: Never commit audio files, enrollment clips, raw biometric embeddings, PII, or restricted third-party data (`data/` and `data/v2/` are gitignored).
3. **Zero Fabricated Metrics**: Every table, figure, and report value must be generated programmatically from verified pipeline artifacts.
4. **Reproducibility**: Keep dependencies pinned in `uv.lock` (`uv sync --frozen --extra dev`).

## Development Workflow
```powershell
uv sync --frozen --extra dev
uv run ruff check .
uv run pytest -q
uv run tracespoof research verify
```

## Independent Replication & Discrepancy Reports
If you are performing an independent R1–R4 replication and observe any discrepancy beyond documented tolerances, please submit an issue using [`docs/DISCREPANCY_TEMPLATE.md`](docs/DISCREPANCY_TEMPLATE.md).
