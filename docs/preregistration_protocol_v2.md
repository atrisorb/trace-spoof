# TRACE-Spoof 2.0 — Prospective Preregistration Protocol (Internal Freeze)

- **Frozen at (UTC)**: `2026-12-17T16:43:37.343608+00:00`
- **Git commit**: `ce2ff3d`
- **Protocol SHA-256**: `b1f60146c24411d5f62cd9aab7f3c50090c864d8ba7c49644112afd478b0c722`
- **D2 Blinding Status**: `BLINDED` (no D2 scores observed prior to freeze)

## Design Specification

```json
{
  "bonafide_sources": {
    "en": "parler-tts/mls_eng",
    "it": "facebook/multilingual_librispeech"
  },
  "cloning_authorized": false,
  "common_background_offset_per_prompt_group": true,
  "common_duration_window_s": [
    10.0,
    14.0
  ],
  "diffusion_steps": [
    8,
    16,
    32
  ],
  "duplicate_realization_fraction": 0.05,
  "h2_scope": "Delimited to historical usable D0 (Restricted); no new voice clones without EXPLICIT_CONSENT.",
  "n_speakers_d1": 12,
  "n_speakers_d2": 48,
  "n_speakers_total": 60,
  "pilot_projection": {
    "est_asr_h": 0.99,
    "est_det_h": 10.99,
    "est_dsp_h": 0.01,
    "est_synth_h": 24.24,
    "est_total_h": 36.23,
    "est_total_with_20pct_margin_h": 43.48,
    "fits_phase2_budget": true,
    "n_masters_incl_5pct_rep": 2988,
    "n_prompts": 720,
    "n_speakers": 60,
    "n_trials_incl_5pct_rep": 20916,
    "phase2_budget_h": 174.0
  },
  "prompts_per_speaker": 12,
  "scenario": "B",
  "smd_balance": {
    "d1_vs_d2": {
      "duration_s": 0.0104,
      "rms_dbfs": -0.0263,
      "speech_rate_wps": -0.0845,
      "word_count": -0.0724
    },
    "d1_vs_d2_exceptions": [],
    "en_vs_it": {
      "duration_s": -0.0204,
      "rms_dbfs": -0.2568,
      "speech_rate_wps": 0.0779,
      "word_count": 0.0651
    },
    "en_vs_it_exceptions": [
      "rms_dbfs"
    ],
    "target_abs_smd": 0.1
  }
}
```

## Stopping & Anti-HARKing Rules

- Sample size N is never adjusted based on observed D2 outcomes.
- Any analysis suggested after unblinding D2 is explicitly labeled `EXPLORATORY`.
- Primary family (`H1`–`H4`) uses family-wise Holm-Bonferroni (`alpha = 0.05`); exploratory uses BH-FDR.
