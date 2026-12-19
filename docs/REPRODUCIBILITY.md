# TRACE-Spoof 2.0 — Reproducibility Guide (R1–R4)

> **Important Distinction**: External corpus validation (`D4`, MLAAD-tiny + disjoint MLS EN) validates **generalization across external data**, NOT independent third-party code replication. Third-party external replication status: **`NOT_YET_PERFORMED_BY_EXTERNAL_REVIEWER`**.

## 1. Clean Environment Setup
```powershell
git clone <repo-url>
cd trace-spoof
uv sync --frozen --extra dev
```
- **Reference environment**: `Windows 11 (AMD64)`, Python `3.12.16`
- **`uv.lock` SHA-256**: `fff688b362dcb958d652e0e293f0285fd91a70d8b435eeb100564ee6954656ad`

## 2. Four-Level Reproducibility Protocol (R1–R4)

### R1 — CPU-Only Score Reproduction (No GPU / No VoiceStudio)
Recomputes all detector × condition ROCCH-EER and minDCF metrics across all available cohorts (`D0`, `D2`, `D3`, `D4`) directly from stored Parquet scores on CPU:
```powershell
uv run tracespoof research reproduce --from-scores
```
- **Numerical identity tolerance**: `<= 1e-4` pp EER / `<= 1e-5` minDCF on `D0` (`<= 2e-3` pp / `<= 2e-4` against 3–4 decimal rounded `D2`/`D3`/`D4` JSON summaries).
- **Latest R1 check**: `104` cells verified across `D0, D2, D3, D4`, max EER error = `0.0` pp, max minDCF error = `0.0`.

### R2 — Inference Repeatability on Distributable Audio
Repeats forward-pass scoring (`aasist`, `rawnet2`) on a deterministic subset of `AUTHORIZED` clean (`C0`) Phantom WAVs and compares against stored `v2_scores.parquet`:
```powershell
uv run tracespoof research reproduce --from-scores --with-inference
```
- **Same-device/same-precision tolerance**: `<= 1e-4` LLR.
- **Cross-device (CPU vs CUDA FP32/FP16) tolerance**: `<= 1e-2` LLR (`performed=True`).

### R3 — Protocol Replication (Numerical Identity vs Statistical Replication)
Full protocol replication with fresh speakers/prompts is governed by **statistical replication** rather than bit-exact numerical identity:
- Overlapping 95% hierarchical cluster-bootstrap CIs on primary hypotheses (`H1`, `H3`, `H4`).
- Consistent effect direction and Holm-adjusted decision category under equivalent `N >= 48` speakers, `576` prompts, and symmetric 7-condition common-offset DSP.
- See `data/v2/p19/r3_protocol_tolerances.json` for machine-readable thresholds.

### R4 — Minimal Demo & External Discrepancy Reporting
1. Run the verification suite:
   ```powershell
   uv run pytest -q
   uv run tracespoof research verify
   ```
2. Run CPU-only metric reproduction:
   ```powershell
   uv run tracespoof research reproduce --from-scores
   ```
3. If any discrepancy exceeds the tolerances in Section 2, file a structured report using [`docs/DISCREPANCY_TEMPLATE.md`](DISCREPANCY_TEMPLATE.md).
