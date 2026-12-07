"""Unit tests for Pipeline P2 synthesis queue, QC validation, and WER calculation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tracespoof.config import load_configs
from tracespoof.db import ManifestDB
from tracespoof.dsp.audio_io import write_pcm16_wav_atomic
from tracespoof.pipelines.p2_synthesis import (
    build_synthesis_queue,
    compute_wer,
    validate_synthesized_wav,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "sql" / "schema.sql"


def test_compute_wer_exact_and_edits() -> None:
    assert compute_wer("Hello, World!", "hello world") == 0.0
    assert compute_wer("one two three four", "one two five four") == 0.25
    assert compute_wer("perché sì", "perché sì") == 0.0


def test_validate_synthesized_wav_qc(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr * 5, dtype=np.float32) / sr
    good = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    p_good = tmp_path / "good.wav"
    write_pcm16_wav_atomic(p_good, good, sr)

    ok, stats, reason = validate_synthesized_wav(
        p_good, bonafide_duration_s=5.0, min_rms_dbfs=-45.0
    )
    assert ok is True
    assert reason == ""
    assert stats["sample_rate_hz"] == 16000

    # Silent WAV fails QC
    silent = np.zeros(sr * 5, dtype=np.float32)
    p_sil = tmp_path / "silent.wav"
    write_pcm16_wav_atomic(p_sil, silent, sr)
    ok_s, _, reason_s = validate_synthesized_wav(
        p_sil, bonafide_duration_s=5.0, min_rms_dbfs=-45.0
    )
    assert ok_s is False
    assert "active_rms_dbfs" in reason_s

    # Duration outlier fails QC
    ok_r, _, reason_r = validate_synthesized_wav(
        p_good, bonafide_duration_s=20.0, min_rms_dbfs=-45.0
    )
    assert ok_r is False
    assert "duration ratio" in reason_r


def test_build_synthesis_queue_pairing(tmp_path: Path) -> None:
    cfg = load_configs(project_root=REPO_ROOT)
    db_path = tmp_path / "manifest.duckdb"
    with ManifestDB(db_path) as db:
        db.init_schema(SCHEMA_PATH)
        db.conn.execute(
            """
            INSERT INTO speakers VALUES
            ('EN_SPK_01', 'en', 'female', 'ds', '1', 'e.wav', 'sha', 12.0, 'ref')
            """
        )
        db.conn.execute(
            """
            INSERT INTO voice_profiles (
                profile_key, voicestudio_profile_id, source_kind, lang, gender, linked_speaker_id
            ) VALUES
            ('CLN_EN_SPK_01', 'vs_cln_1', 'cloned', 'en', 'female', 'EN_SPK_01'),
            ('DSN_EN_F01', 'vs_dsn_1', 'designed', 'en', 'female', NULL)
            """
        )
        db.conn.execute(
            "INSERT INTO prompts VALUES ('EN_PRM_001', 'EN_SPK_01', 'en', 'hello world', 11, 'r1')"
        )
        db.conn.execute(
            """
            INSERT INTO master_utterances VALUES (
                'BON_EN_PRM_001', 'EN_PRM_001', 'en', 'bonafide', 'bonafide', 'EN_SPK_01',
                NULL, NULL, 'human', 'b.wav', 'sha', 16000, 5.0, NULL, -20.0, -3.0, 'VALIDATED'
            )
            """
        )
        queue = build_synthesis_queue(db, cfg)

    assert len(queue) == 6  # 1 prompt x 2 sources x 3 steps
    assert {t.diffusion_steps for t in queue} == {8, 16, 32}
    assert {t.source_kind for t in queue} == {"cloned", "designed"}
    cln_ids = {t.master_id for t in queue if t.source_kind == "cloned"}
    dsn_ids = {t.master_id for t in queue if t.source_kind == "designed"}
    assert cln_ids == {"CLN_S08_EN_PRM_001", "CLN_S16_EN_PRM_001", "CLN_S32_EN_PRM_001"}
    assert dsn_ids == {"DSN_S08_EN_PRM_001", "DSN_S16_EN_PRM_001", "DSN_S32_EN_PRM_001"}
