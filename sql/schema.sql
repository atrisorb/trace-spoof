CREATE TABLE IF NOT EXISTS run_environment (
    run_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    master_seed BIGINT NOT NULL,
    gpu_name VARCHAR NOT NULL,
    driver_version VARCHAR NOT NULL,
    ffmpeg_version VARCHAR NOT NULL,
    voicestudio_version VARCHAR NOT NULL,
    voicestudio_engine VARCHAR NOT NULL,
    config_sha256 VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS speakers (
    speaker_id VARCHAR PRIMARY KEY,         -- es. EN_SPK_01, IT_SPK_01
    lang VARCHAR NOT NULL,                  -- 'en' | 'it'
    gender VARCHAR NOT NULL,                -- 'male' | 'female'
    source_dataset VARCHAR NOT NULL,
    original_speaker_key VARCHAR NOT NULL,
    enroll_wav_path VARCHAR NOT NULL,
    enroll_sha256 VARCHAR NOT NULL,
    enroll_duration_s DOUBLE NOT NULL,
    enroll_ref_text VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS voice_profiles (
    profile_key VARCHAR PRIMARY KEY,        -- es. CLN_EN_SPK_01 | DSN_EN_F01
    voicestudio_profile_id VARCHAR UNIQUE NOT NULL,
    source_kind VARCHAR NOT NULL,           -- 'cloned' | 'designed'
    lang VARCHAR NOT NULL,
    gender VARCHAR NOT NULL,
    linked_speaker_id VARCHAR,              -- FK logica verso speakers per 'cloned', NULL per 'designed'
    design_description VARCHAR,             -- Popolato solo per 'designed'
    matched_attrs_json VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS prompts (
    prompt_id VARCHAR PRIMARY KEY,          -- es. EN_PRM_001 .. EN_PRM_250, IT_PRM_001 .. IT_PRM_250
    speaker_id VARCHAR NOT NULL,            -- Speaker bonafide proprietario della frase reale
    lang VARCHAR NOT NULL,
    transcript VARCHAR NOT NULL,
    char_len INTEGER NOT NULL,
    bonafide_raw_id VARCHAR NOT NULL        -- Garantisce disgiunzione da enroll_wav
);

CREATE TABLE IF NOT EXISTS master_utterances (
    master_id VARCHAR PRIMARY KEY,          -- es. BON_EN_PRM_001 | CLN_S16_EN_PRM_001 | DSN_S32_EN_PRM_001
    prompt_id VARCHAR NOT NULL,
    lang VARCHAR NOT NULL,
    label VARCHAR NOT NULL,                 -- 'bonafide' | 'spoof'
    source_kind VARCHAR NOT NULL,           -- 'bonafide' | 'cloned' | 'designed'
    speaker_cluster_id VARCHAR NOT NULL,    -- Unita' di cluster per lo Speaker-Stratified Bootstrap
    profile_key VARCHAR,
    diffusion_steps INTEGER,                -- NULL per bonafide, 8 | 16 | 32 per spoof
    engine_id VARCHAR,                      -- 'human' | 'omnivoice' | 'supertonic3'
    wav_path VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    sample_rate_hz INTEGER NOT NULL,
    duration_s DOUBLE NOT NULL,
    generation_time_s DOUBLE,
    active_rms_dbfs DOUBLE NOT NULL,
    peak_dbfs DOUBLE NOT NULL,
    status VARCHAR NOT NULL                 -- 'VALIDATED' | 'FAILED_QC'
);

CREATE TABLE IF NOT EXISTS eval_trials (
    trial_id VARCHAR PRIMARY KEY,           -- {master_id}__{condition_id}
    master_id VARCHAR NOT NULL,
    condition_id VARCHAR NOT NULL,          -- C0_clean_wav .. C4b_wild05_opus32
    lang VARCHAR NOT NULL,
    label VARCHAR NOT NULL,
    source_kind VARCHAR NOT NULL,
    speaker_cluster_id VARCHAR NOT NULL,
    diffusion_steps INTEGER,
    bg_track_id VARCHAR,
    bg_offset_s DOUBLE,
    target_snr_db DOUBLE,
    measured_snr_db DOUBLE,
    codec VARCHAR NOT NULL,
    bitrate_kbps INTEGER,
    eval_wav_path VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    duration_s DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_gates (
    gate_id VARCHAR PRIMARY KEY,            -- G0 .. G7
    passed BOOLEAN NOT NULL,
    checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metrics_json VARCHAR NOT NULL
);
