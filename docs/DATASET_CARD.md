# Dataset Card — TRACE-Spoof 2.0 (`Benchmark v2.0` / `Open 1.0`)

## 1. Overview
**TRACE-Spoof 2.0** is a five-cohort multilingual (English & Italian) audio anti-spoofing benchmark designed for preregistered confirmatory evaluation, cross-generator generalization, and channel-calibration auditing under realistic noise and Opus compression.

| Cohort | Role | Languages | Speakers | Masters | Trials | Scores | License / Release Tier |
|---|---|---|---:|---:|---:|---:|---|
| **D0** | Historical exploratory (immutable) | EN, IT | 4 | 528 | 3,696 | 14,784 | Restricted (audio) / Reproducible (scores) |
| **D1** | Calibration & threshold lock | EN, IT | 12 | 576 | 4,032 | 16,128 | Reproducible (scores) / Open (C0 Phantom) |
| **D2** | Confirmatory blinded (Scenario B) | EN, IT | 48 | 2,418 | 16,926 | 67,704 | Reproducible (scores) / Open (C0 Phantom) |
| **D3** | Cross-generator (Supertonic-3 ONNX CPU) | EN, IT | 48 | 640 | 4,480 | 17,920 | Reproducible (scores) |
| **D4** | External corpus (MLAAD-tiny + disjoint MLS EN) | EN | 497 | 994 | 4,970 | 19,880 | Restricted (CC-BY-NC audio) / Reproducible (scores) |

## 2. Provenance & Disjointness
- **Bonafide (`D1`, `D2`)**: 60 fresh speakers (30 EN 15F/15M, 30 IT 15F/15M, 10–14 s clips) from OpenSLR 94 Multilingual LibriSpeech (`CC-BY-4.0`), 0 speaker-ID and 0 SHA-256 overlap with `D0` or `D4`.
- **Synthetic (`D1`, `D2`)**: OmniVoice Phantom designed voices (steps 8, 16, 32) plus 5% duplicate repeatability subset. Zero voice clones (Scenario B).
- **Synthetic (`D3`)**: Supertonic-3 ONNX CPU (`supertonic==1.3.1`), 320 balanced EN/IT `D2` prompts × 10 official gender-matched presets (`F1–F5`, `M1–M5`) × 2 stochastic realizations.
- **External (`D4`)**: Official ungated `mueller91/MLAAD-tiny` (`CC-BY-NC-4.0`, 64 modern EN TTS models; full `mueller91/MLAAD` is gated HTTP 403 and lacks ungated `fake/it`) paired with speaker- and hash-disjoint EN bonafide clips from `parler-tts/mls_eng` (`test` split). External audio is never labeled "clean" (`D4_orig_16k`, `D4_norm_lufs23`).

## 3. Release Tier Separation
- **`Open 1.0`**: Contains ONLY explicitly `AUTHORIZED` clean (`C0`) Phantom synthetic audio + SHA-256 manifest + pseudonymized metadata. Automatically labeled **`demo_only_missing_class`** because bonafide audio is excluded from Open redistribution.
- **`Reproducible 2.0`**: Permitted Parquet score tables, aggregate JSONs, configs, and code manifest (zero audio, zero PII/biometrics).
- **`Restricted`**: Strictly local-only inventory (`D0` clones, enrollment clips, raw ECAPA biometric vectors, `MLAAD-tiny` CC-BY-NC audio).
