# TRACE-Spoof 2.0 — External Discrepancy Report Template (R4)

Use this template to report any numerical, statistical, or pipeline discrepancy observed during independent replication.

## 1. Environment Metadata
- **OS & Architecture**: (e.g., Windows 11 x86_64 / Ubuntu 24.04 x86_64)
- **CPU / GPU / VRAM**: (e.g., CPU-only or NVIDIA RTX 3060 12 GiB)
- **Python Version**: (`python --version`)
- **`uv.lock` SHA-256**: (`sha256sum uv.lock`)
- **Git Commit / Tag**: (`git rev-parse HEAD`)

## 2. Exact Command Executed
```bash
# Paste exact command here
```

## 3. Replication Level
- [ ] **R1**: CPU-only reproduction from stored Parquet scores
- [ ] **R2**: Inference repeatability on authorized audio & public checkpoints
- [ ] **R3**: Full protocol statistical replication on new speakers/prompts

## 4. Observed vs Expected Values
| Metric / Cell | Cohort | Expected Value | Observed Value | Absolute Diff | Tolerance | Exceeds Tolerance? |
|---|---|---:|---:|---:|---:|---|
| (e.g. `rawnet2` / `C4b` EER %) | D2 | 22.49 | | | 0.002 pp | |

## 5. Logs & Attachments
Attach full stdout/stderr, `data/v2/reports/g19_p19.json`, and any relevant diagnostic JSONs (NEVER attach restricted audio or PII).
