# Detector Cards — TRACE-Spoof 2.0

All four evaluated detectors are open-weight anti-spoofing models executed locally on a single consumer GPU (`NVIDIA GeForce GTX 1650 4 GiB VRAM`, exclusive GPU lock, deterministic framing, zero test-set retraining or recalibration).

## 1. AASIST (`aasist`)
- **Architecture**: End-to-end raw-waveform Spectro-Temporal Graph Attention Network (Jung et al., ICASSP 2022, DOI: `10.1109/ICASSP43922.2022.9747766`).
- **Precision / Batch**: FP32, batch size 8.
- **Training Base**: ASVspoof 2019 LA.
- **D4 Independence**: `PLAUSIBLE_INDEPENDENT` (predates modern MLAAD neural TTS models).
- **Observed Behavior**: Confirms super-additive `H3` EER interaction on `D2` (`+2.93 pp`, `p_adj=0.0209`), but collapses to near-chance on `D3` Supertonic-3 even on clean `C0` (`44.77%` EER).

## 2. RawNet2 (`rawnet2`)
- **Architecture**: End-to-end raw-waveform SincNet + ResBlock + GRU (Tak et al., ICASSP 2021, DOI: `10.1109/ICASSP39728.2021.9414234`).
- **Precision / Batch**: FP32, batch size 8.
- **Training Base**: ASVspoof 2019 LA.
- **D4 Independence**: `PLAUSIBLE_INDEPENDENT`.
- **Observed Behavior**: Step-invariant on `D2` `H1` (`+0.37 pp`, `EQUIVALENT` within ±3 pp) and #1 on `D2` `C4b` (`22.49%` EER), but exhibits severe Opus calibration shift under `D1`-frozen thresholds (`actDCF = 1.66–1.77`) and drops behind `SSL-AASIST` on `D3` and `D4` `C4b`.

## 3. SSL-AASIST XLS-R (`ssl_aasist_xlsr`)
- **Architecture**: wav2vec 2.0 XLS-R 300M self-supervised front-end + AASIST graph back-end (Tak et al., Odyssey 2022, DOI: `10.21437/Odyssey.2022-2`).
- **Precision / Batch**: FP16 (audited vs FP32 in `P10`), batch size 8.
- **Training Base**: ASVspoof 2019 LA fine-tuning on multilingual XLS-R pretraining.
- **D4 Independence**: `PLAUSIBLE_INDEPENDENT` (pretraining uses MLS/CommonVoice speech without MLAAD spoof labels).
- **Observed Behavior**: Sensitive to OmniVoice diffusion steps on `D2` `C0` (`+8.91 pp`, `p_adj=0.0018`), #1 on `D3` Supertonic-3 `C4b` (`28.29%` EER, `actDCF_D1 = 0.947`), and maintains low `D1`-frozen calibration drift across all cohorts (`+0.03` to `+0.15`).

## 4. WavLM-Forensic (`wavlm_forensic`)
- **Architecture**: WavLM-Large self-supervised front-end + forensic classification head (Chen et al., IEEE JSTSP 2022, DOI: `10.1109/JSTSP.2022.3188113`).
- **Precision / Batch**: FP16 (audited vs FP32 in `P10`), batch size 12.
- **D4 Independence**: `UNKNOWN_POSSIBLE_OVERLAP` (multi-corpus fine-tuning; documented transparently in `generalization_matrix.json`).
- **Observed Behavior**: Sensitive to diffusion steps on `D2` `C0` (`+6.21 pp`, `p_adj=0.0018`); contrary to exploratory `D0` (`H4`), trails `RawNet2` on `D2` `C3b`/`C4b` by ~20 pp EER, but leads external `D4` (`MLAAD-tiny` 64 models) across all 5 conditions (`19.05%` norm, `18.38%` C2, `33.73%` C4b) with minimal calibration drift (`+0.02` to `+0.11`).
