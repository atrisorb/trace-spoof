# Changelog

All notable changes to **TRACE-Spoof** (Benchmark `2.0`, Toolkit target `1.0.0`, Report `2.0`, Open `1.0`) are documented here.

## [2.0.0 / Toolkit target 1.0.0] — 2026-12-19
### Reporting corrections
- Rebuilt all 18 figures and three reports. Moved legends outside the plots, aligned confidence intervals and verdicts, and added labeled matrices for C4b rankings and calibration.
- Reconciled cohort sizes with G8 and the trial and score files. The five cohorts contain 219,632 scores including repeats. D4 includes 14 bona fide speakers. The underlying scores and performance estimates are unchanged.
- Aligned the Italian H1 intervals with the bootstrap output and corrected the description of H4 on D0. Report manifests now use repository-relative paths and read compressed PDF page counts with Poppler.

### Added
- **Phase 1 (`P8`–`P13`, Gates `G8`–`G13`)**: Immutable cryptographic snapshot of `D0`, Whisper ASR/QC audit, independent ROCCH-EER/minDCF/Cllr/FP16-vs-FP32 audit, hierarchical cluster-bootstrap statistics (`B=2,000`), confounder/framing/common-offset/LOSO/LOBO sensitivity analysis, and 5,000-sim hierarchical power sizing (`P13`).
- **Phase 2 (`P14`–`P16`, Gates `G14`–`G16`)**: Rights-first **Scenario B** preregistration (`docs/preregistration_protocol_v2.{json,md}`, tag `prereg-v2.0`), 60 fresh MLS EN+IT speakers (`D1=12`, `D2=48`), `2,994` masters, `20,958` common-offset 7-channel DSP trials, `83,832` detector scores, `D1`-frozen calibration, and `B=10,000` Holm-adjusted confirmatory inference on blinded `D2`.
- **Phase 3 (`P17`–`P18`, Gates `G17`–`G18`)**:
  - `D3` second-generator validation with **Supertonic-3 ONNX CPU** (`640` masters, `4,480` trials, `17,920` scores) using `D1`-frozen calibration only.
  - `D4` external corpus validation with ungated **`mueller91/MLAAD-tiny`** (`CC-BY-NC-4.0`, 64 EN TTS models) + disjoint `parler-tts/mls_eng` (`test` split) + unified **Cross-Cohort Generalization Matrix** (`D0/D2/D3/D4`).
- **Finalization (`P19`–`P20`, Gates `G19`–`G20`)**:
  - Complete `R1`–`R4` CPU-only reproducibility suite across `D0/D2/D3/D4`.
  - 22 programmatic tables (`.tex`, `.csv`, `.parquet`), 18 publication-quality grayscale-safe figures (`.pdf`, `.png`), and 3 Tectonic-compiled PDF reports (EN Scientific Report, IT Executive Synthesis, Technical Supplement).
  - Local release tier staging (`Open 1.0`, `Reproducible 2.0`, `Restricted` local inventory) with zero PII/restricted leakage verification.
  - Acceptance test suite expanded from 30 v1 tests to **110 tests**, including four publication checks.

## [1.0.0] — 2026-12-11
- Initial TRACE-Spoof 1.0 baseline (`P0`–`P7`, `D0` cohort: 20 speakers, 3,500 masters, 24,500 trials, 98,000 scores, 30 tests).
