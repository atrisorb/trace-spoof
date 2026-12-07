"""Unit tests for P1 audio utilities, disjoint selection, and F0 gender estimation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tracespoof.dsp.audio_io import (
    build_enrollment_clip,
    compute_active_rms_dbfs,
    deterministic_rank,
    estimate_median_f0,
    trim_silence,
    write_pcm16_wav_atomic,
)
from tracespoof.pipelines.p1_curation import RawUtterance, _select_disjoint_enrollment_and_eval


def _sine(freq_hz: float, duration_s: float, sr: int = 16000, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_trim_silence_and_enrollment_clip(tmp_path: Path) -> None:
    sr = 16000
    sil = np.zeros(sr, dtype=np.float32)
    tone = _sine(200.0, 6.0, sr=sr)
    padded = np.concatenate([sil, tone, sil])

    trimmed = trim_silence(padded, sr=sr)
    assert 5.9 <= len(trimmed) / sr <= 6.2

    clip, txt = build_enrollment_clip(
        [(padded, "first sentence"), (padded, "second sentence"), (padded, "third sentence")],
        sr=sr,
        min_duration_s=11.0,
        max_duration_s=16.0,
    )
    assert 11.0 <= len(clip) / sr <= 16.0
    assert txt == "first sentence second sentence"

    out = tmp_path / "enroll.wav"
    digest = write_pcm16_wav_atomic(out, clip, sr)
    assert len(digest) == 64
    assert out.exists()
    assert compute_active_rms_dbfs(clip, sr) > -20.0


def test_estimate_median_f0_male_vs_female() -> None:
    male_f0 = estimate_median_f0(_sine(120.0, 3.0), sr=16000)
    female_f0 = estimate_median_f0(_sine(215.0, 3.0), sr=16000)
    assert 115.0 <= male_f0 <= 125.0
    assert 210.0 <= female_f0 <= 220.0


def test_disjoint_selection_multi_chapter_and_single_chapter() -> None:
    # Multi-chapter: 1 enroll chapter + 1 eval chapter
    multi = [
        RawUtterance(f"c1_{i}", "spk1", "ch1", "enr", 6.5, b"") for i in range(3)
    ] + [
        RawUtterance(f"c2_{i}", "spk1", "ch2", "ev", 5.0, b"") for i in range(30)
    ]
    res = _select_disjoint_enrollment_and_eval(
        multi,
        master_seed=20261207,
        eval_count=25,
        eval_min_s=3.5,
        eval_max_s=9.5,
        enroll_min_s=11.0,
        enroll_max_s=16.0,
    )
    assert res is not None
    enr, ev = res
    assert len(ev) == 25
    assert {u.chapter_id for u in enr}.isdisjoint({u.chapter_id for u in ev})

    # Single-chapter fallback (MLS IT style)
    single = [
        RawUtterance(f"u_{i}", "spk2", "ch1", "t", 12.5, b"", begin_time=float(i * 15))
        for i in range(40)
    ]
    res2 = _select_disjoint_enrollment_and_eval(
        single,
        master_seed=20261207,
        eval_count=25,
        eval_min_s=10.0,
        eval_max_s=15.0,
        enroll_min_s=11.0,
        enroll_max_s=16.0,
    )
    assert res2 is not None
    enr2, ev2 = res2
    assert len(ev2) == 25
    assert {u.raw_id for u in enr2}.isdisjoint({u.raw_id for u in ev2})
    assert deterministic_rank(1, "a") == deterministic_rank(1, "a")
