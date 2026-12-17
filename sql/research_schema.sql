-- TRACE-Spoof 2.0 Research Database Schema (data/v2/research.duckdb)
-- Separate from v1 baseline (data/store/manifest.duckdb) to preserve D0/P0-P7 immutability.

CREATE TABLE IF NOT EXISTS research_runs (
    run_id VARCHAR PRIMARY KEY,
    pipeline_id VARCHAR NOT NULL,           -- P8 .. P20 | CLI command
    phase INTEGER,                          -- 1 | 2 | 3 | 4 (finalization) | NULL
    cohort_id VARCHAR,                      -- D0 | D1 | D2 | D3 | D4 | ALL
    git_commit VARCHAR NOT NULL,
    python_version VARCHAR NOT NULL,
    config_sha256 VARCHAR NOT NULL,
    seed BIGINT,
    status VARCHAR NOT NULL,                -- RUNNING | PASSED | FAILED | PARTIAL | BLOCKED | PAUSED | ABORTED
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    finished_at TIMESTAMP,
    active_seconds DOUBLE DEFAULT 0.0,
    params_json VARCHAR NOT NULL DEFAULT '{}',
    anomalies_json VARCHAR NOT NULL DEFAULT '[]',
    summary_json VARCHAR NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS research_gates (
    gate_id VARCHAR PRIMARY KEY,            -- G8 .. G20
    pipeline_id VARCHAR NOT NULL,           -- P8 .. P20
    run_id VARCHAR NOT NULL,
    status VARCHAR NOT NULL,                -- PASSED | FAILED | PARTIAL | BLOCKED | NOT_APPLICABLE
    checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    active_seconds DOUBLE DEFAULT 0.0,
    report_json_path VARCHAR,
    report_md_path VARCHAR,
    anomalies_count INTEGER DEFAULT 0,
    metrics_json VARCHAR NOT NULL DEFAULT '{}',
    anomalies_json VARCHAR NOT NULL DEFAULT '[]',
    notes VARCHAR DEFAULT ''
);

CREATE TABLE IF NOT EXISTS control_state (
    key VARCHAR PRIMARY KEY,                -- 'paused', 'd2_blinded', 'active_phase', 'checkpoint', etc.
    value_json VARCHAR NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cohorts (
    cohort_id VARCHAR PRIMARY KEY,          -- D0 | D1 | D2 | D3 | D4
    role VARCHAR NOT NULL,                  -- exploratory | development | prospective_confirm | second_generator | external_corpus
    description VARCHAR NOT NULL,
    blinded BOOLEAN NOT NULL DEFAULT FALSE,
    frozen BOOLEAN NOT NULL DEFAULT FALSE,
    frozen_at TIMESTAMP,
    manifest_sha256 VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata_json VARCHAR NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS participants (
    participant_id VARCHAR PRIMARY KEY,     -- deterministic ID derived from cohort + source key
    cohort_id VARCHAR NOT NULL,
    original_key_hash VARCHAR NOT NULL,     -- SHA-256 of original speaker key (pseudonymized for release)
    local_speaker_id VARCHAR NOT NULL,      -- local-only ID (e.g. EN_SPK_01), never exported in Open release
    lang VARCHAR NOT NULL,
    gender VARCHAR,
    source_dataset VARCHAR NOT NULL,
    participant_kind VARCHAR NOT NULL,      -- human | phantom_profile | cloned_profile
    linked_participant_id VARCHAR,
    enroll_sha256 VARCHAR,
    metadata_json VARCHAR NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS permissions (
    permission_id VARCHAR PRIMARY KEY,      -- deterministic ID
    asset_scope VARCHAR NOT NULL,           -- e.g. 'cohort:D0:librispeech', 'model:omnivoice', 'bg:demand'
    cohort_id VARCHAR,
    right_type VARCHAR NOT NULL,            -- analysis | transformation | generation | redistribution | embedding
    status VARCHAR NOT NULL,                -- AUTHORIZED | RESTRICTED | PROHIBITED | UNVERIFIED | REVOKED
    speaker_permission VARCHAR NOT NULL DEFAULT 'UNVERIFIED', -- EXPLICIT_CONSENT | NOT_APPLICABLE | UNVERIFIED | DENIED
    license_id VARCHAR NOT NULL,
    source_url VARCHAR NOT NULL,
    evidence VARCHAR NOT NULL,
    restrictions VARCHAR NOT NULL DEFAULT '',
    verified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    revoked_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS source_assets (
    asset_id VARCHAR PRIMARY KEY,
    cohort_id VARCHAR NOT NULL,
    participant_id VARCHAR,
    asset_kind VARCHAR NOT NULL,            -- bonafide_eval | bonafide_enroll | background_demand | background_video | text_prompt | checkpoint
    lang VARCHAR,
    source_dataset VARCHAR NOT NULL,
    local_path VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    duration_s DOUBLE,
    sample_rate_hz INTEGER,
    license_id VARCHAR NOT NULL,
    permission_id VARCHAR,
    quarantined BOOLEAN NOT NULL DEFAULT FALSE,
    metadata_json VARCHAR NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS generation_runs (
    gen_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    cohort_id VARCHAR NOT NULL,
    participant_id VARCHAR NOT NULL,
    prompt_id VARCHAR NOT NULL,
    engine_id VARCHAR NOT NULL,
    engine_revision VARCHAR,
    source_kind VARCHAR NOT NULL,           -- cloned | designed
    diffusion_steps INTEGER,
    seed BIGINT,
    realization_idx INTEGER NOT NULL DEFAULT 0,
    output_path VARCHAR NOT NULL,
    output_sha256 VARCHAR NOT NULL,
    duration_s DOUBLE,
    generation_time_s DOUBLE,
    status VARCHAR NOT NULL,                -- VALIDATED | FAILED_QC | QUARANTINED | ERROR
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    params_json VARCHAR NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS audio_quality (
    qc_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    cohort_id VARCHAR NOT NULL,
    master_id VARCHAR NOT NULL,
    wav_path VARCHAR NOT NULL,
    wav_sha256 VARCHAR NOT NULL,
    lang VARCHAR NOT NULL,
    source_kind VARCHAR NOT NULL,
    reference_text VARCHAR,
    asr_model VARCHAR,
    asr_transcript_raw VARCHAR,
    asr_transcript_norm VARCHAR,
    reference_text_norm VARCHAR,
    asr_detected_lang VARCHAR,
    wer DOUBLE,
    cer DOUBLE,
    wer_band VARCHAR,                       -- <=10% | 10-20% | 20-40% | >40% | UNTRANSCRIBED
    substitutions INTEGER,
    insertions INTEGER,
    deletions INTEGER,
    ref_words INTEGER,
    duration_s DOUBLE,
    rms_dbfs DOUBLE,
    loudness_lufs DOUBLE,
    peak_dbfs DOUBLE,
    clipping_samples INTEGER,
    clipping_ratio DOUBLE,
    leading_silence_s DOUBLE,
    trailing_silence_s DOUBLE,
    speech_activity_ratio DOUBLE,
    f0_median_hz DOUBLE,
    f0_iqr_hz DOUBLE,
    speaking_rate_wps DOUBLE,
    band_energy_json VARCHAR,
    repetition_score DOUBLE,
    qc_flags_json VARCHAR NOT NULL DEFAULT '[]',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS channel_transforms (
    transform_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    cohort_id VARCHAR NOT NULL,
    master_id VARCHAR NOT NULL,
    condition_id VARCHAR NOT NULL,
    bg_track_id VARCHAR,
    bg_source VARCHAR,                      -- demand | video_stem | none
    bg_offset_s DOUBLE,
    common_offset_group BOOLEAN DEFAULT FALSE,
    target_snr_db DOUBLE,
    measured_snr_db DOUBLE,
    independent_snr_db DOUBLE,
    loudness_lufs DOUBLE,
    peak_dbfs DOUBLE,
    codec VARCHAR NOT NULL,
    bitrate_kbps INTEGER,
    measured_bitrate_kbps DOUBLE,
    codec_delay_ms DOUBLE,
    p56_compliant BOOLEAN,
    output_path VARCHAR NOT NULL,
    output_sha256 VARCHAR NOT NULL,
    duration_s DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS detector_runs (
    det_run_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    cohort_id VARCHAR NOT NULL,
    detector_id VARCHAR NOT NULL,
    checkpoint_sha256 VARCHAR,
    precision_mode VARCHAR NOT NULL,        -- fp32 | fp16 | bf16 | cpu_fp32
    framing_mode VARCHAR NOT NULL,          -- multi_crop_3 | center_window | pad_only | single_45s
    batch_size_init INTEGER NOT NULL,
    batch_size_final INTEGER NOT NULL,
    oom_retries INTEGER NOT NULL DEFAULT 0,
    n_trials INTEGER NOT NULL,
    n_nonfinite INTEGER NOT NULL DEFAULT 0,
    scores_path VARCHAR NOT NULL,
    scores_sha256 VARCHAR NOT NULL,
    wall_seconds DOUBLE NOT NULL,
    peak_vram_mib DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS calibration_runs (
    cal_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    dev_cohort_id VARCHAR NOT NULL,         -- D1 (or D0 exploratory)
    eval_cohort_id VARCHAR NOT NULL,
    detector_id VARCHAR NOT NULL,
    condition_scope VARCHAR NOT NULL,       -- C0 | multichannel | per_condition
    method VARCHAR NOT NULL,                -- logistic_affine | raw_logit
    slope_a DOUBLE,
    intercept_b DOUBLE,
    tau_opt DOUBLE,
    prior_p_target DOUBLE NOT NULL DEFAULT 0.95,
    c_miss DOUBLE NOT NULL DEFAULT 1.0,
    c_fa DOUBLE NOT NULL DEFAULT 10.0,
    cllr_raw DOUBLE,
    cllr_cal DOUBLE,
    min_cllr DOUBLE,
    cal_loss DOUBLE,
    brier_score DOUBLE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    params_json VARCHAR NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS statistical_tests (
    test_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    cohort_id VARCHAR NOT NULL,
    hypothesis_id VARCHAR NOT NULL,         -- H1 | H2 | H3 | H4 | RQ5 .. RQ9 | CONF | POWER
    family VARCHAR NOT NULL,                -- primary | secondary | exploratory | sensitivity | equivalence
    contrast_name VARCHAR NOT NULL,
    detector_id VARCHAR,
    condition_id VARCHAR,
    metric_name VARCHAR NOT NULL,
    point_estimate DOUBLE,
    ci_low DOUBLE,
    ci_high DOUBLE,
    p_value_raw DOUBLE,
    p_value_adj DOUBLE,
    adj_method VARCHAR,                     -- holm | fdr_bh | none
    equiv_margin DOUBLE,
    equiv_passed BOOLEAN,
    n_clusters INTEGER,
    n_trials INTEGER,
    n_bootstrap INTEGER,
    verdict VARCHAR NOT NULL,               -- CONFIRMED | CONTRARY | EQUIVALENT | INCONCLUSIVE | EXPLORATORY | UNIDENTIFIABLE | UNVERIFIED
    details_json VARCHAR NOT NULL DEFAULT '{}',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS resource_usage (
    usage_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    pipeline_id VARCHAR NOT NULL,
    event_kind VARCHAR NOT NULL,            -- heartbeat | completion | download | retry | failure | abort
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    interval_start_ts DOUBLE NOT NULL,
    interval_end_ts DOUBLE NOT NULL,
    active_seconds DOUBLE NOT NULL,
    gpu_name VARCHAR,
    vram_used_mib DOUBLE,
    vram_free_mib DOUBLE,
    disk_free_gib DOUBLE,
    v2_disk_used_gib DOUBLE,
    notes VARCHAR DEFAULT ''
);

CREATE TABLE IF NOT EXISTS release_assets (
    release_asset_id VARCHAR PRIMARY KEY,
    run_id VARCHAR NOT NULL,
    tier VARCHAR NOT NULL,                  -- open | reproducible | restricted | demo
    asset_path VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    size_bytes BIGINT NOT NULL,
    license_id VARCHAR NOT NULL,
    permission_id VARCHAR,
    attribution VARCHAR NOT NULL DEFAULT '',
    contains_pii BOOLEAN NOT NULL DEFAULT FALSE,
    verified_clean BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
