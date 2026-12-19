# Separated License & Rights Matrix (`LICENSES_MATRIX.md`)

TRACE-Spoof 2.0 separates code, documentation, and per-cohort data licenses explicitly.

| Component / Asset Scope | License | Analysis | Transformation | Redistribution | Release Tier |
|---|---|---|---|---|---|
| **Toolkit Source Code (`src/`, `tests/`, `configs/`)** | Apache-2.0 (`LICENSE`) | AUTHORIZED | AUTHORIZED | AUTHORIZED | Public GitHub |
| **Documentation & Reports (`docs/`, `reports/v2/`)** | CC-BY-4.0 | AUTHORIZED | AUTHORIZED | AUTHORIZED | Public GitHub |
| **Synthetic Phantom Audio (`D0`/`D1`/`D2` C0)** | CC-BY-4.0 | AUTHORIZED | AUTHORIZED | AUTHORIZED | `Open 1.0` (`demo_only_missing_class`) |
| **Detector Scores & Aggregates (`*.parquet`, `*.json`)** | CC-BY-4.0 | AUTHORIZED | AUTHORIZED | AUTHORIZED | `Reproducible 2.0` |
| **Bonafide MLS OpenSLR 94 (`D1`/`D2`)** | CC-BY-4.0 (upstream) | AUTHORIZED | AUTHORIZED | RESTRICTED (fetch upstream) | Local / Upstream link |
| **Background Noise Stems (DEMAND / Video)** | CC-BY-SA-3.0 / 4.0 | AUTHORIZED | AUTHORIZED | RESTRICTED (fetch upstream) | Local / Upstream link |
| **Supertonic-3 ONNX (`D3`)** | Supertone License | AUTHORIZED | AUTHORIZED | RESTRICTED (scores only) | `Reproducible 2.0` (scores) |
| **MLAAD-tiny (`D4` spoof)** | CC-BY-NC-4.0 | AUTHORIZED | AUTHORIZED | RESTRICTED (non-commercial) | `Restricted` (local only) |
| **D0 Clones (`cohort:D0:clones`)** | No consent | AUTHORIZED (historical) | RESTRICTED | **PROHIBITED** | `Restricted` (local only) |
| **D0 Enrollment & Raw ECAPA Biometrics** | Biometric PII | AUTHORIZED (historical) | RESTRICTED | **PROHIBITED** | `Restricted` (local only) |

## Primary License References
- CC-BY-4.0: https://creativecommons.org/licenses/by/4.0/legalcode
- CC-BY-SA-3.0 / 4.0: https://creativecommons.org/licenses/by-sa/4.0/
- OpenSLR 94 (MLS): https://www.openslr.org/94
- OmniVoice: https://huggingface.co/k2-fsa/OmniVoice
- Supertonic-3: https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE
- MLAAD: https://huggingface.co/datasets/mueller91/MLAAD
