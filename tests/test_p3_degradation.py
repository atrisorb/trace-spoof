"""Unit tests for Pipeline P3 DSP degradation chain and libopus transcoding."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from tracespoof.dsp.degradation import (
    BackgroundTrack,
    apply_tpdf_dither,
    encode_wav_bytes_pcm16,
    mix_at_snr,
    normalize_lufs,
    resample_vhq,
    select_background_segment,
    transcode_libopus_memory,
)
from tracespoof.pipelines.p3_degradation import degrade_directory


def _make_speech_like_signal(sr: int = 24000, duration_s: float = 2.0) -> np.ndarray:
    """Create a speech-like modulated harmonic signal with a short silence pause."""
    t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * 180.0 * t) + 0.12 * np.sin(2.0 * np.pi * 540.0 * t)
    # Add 0.4s silence in the middle to test active-speech power estimation
    s0, s1 = int(0.8 * sr), int(1.2 * sr)
    sig[s0:s1] = 0.0
    return sig


def test_resample_and_normalize_lufs_and_peak() -> None:
    raw = _make_speech_like_signal(sr=24000, duration_s=2.0)
    r16 = resample_vhq(raw, orig_sr=24000, target_sr=16000)
    assert len(r16) == 32000

    norm = normalize_lufs(r16, sr=16000, target_lufs=-23.0, true_peak_limit_dbtp=-1.0)
    meter = pyln.Meter(16000)
    lufs = meter.integrated_loudness(norm)
    assert abs(lufs - (-23.0)) < 0.25
    assert float(np.max(np.abs(norm))) <= 10.0 ** (-1.0 / 20.0) + 1e-6


def test_tpdf_dither_is_deterministic() -> None:
    x = np.linspace(-0.5, 0.5, 1000, dtype=np.float64)
    d1 = apply_tpdf_dither(x, master_seed=42, key="T1")
    d2 = apply_tpdf_dither(x, master_seed=42, key="T1")
    d3 = apply_tpdf_dither(x, master_seed=42, key="T2")
    assert np.array_equal(d1, d2)
    assert not np.array_equal(d1, d3)
    assert float(np.max(np.abs(d1 - x))) <= (1.0 / 32768.0) + 1e-12


def test_background_selection_and_exact_snr_mix() -> None:
    sr = 16000
    rng = np.random.default_rng(123)
    pools = {
        "demand": [
            BackgroundTrack("demand_A", "demand", rng.normal(0, 0.05, sr * 5), sr),
            BackgroundTrack("demand_B", "demand", rng.normal(0, 0.05, sr * 5), sr),
        ],
        "video_stems": [
            BackgroundTrack("stem_01", "video_stems", rng.normal(0, 0.05, sr * 5), sr),
        ],
    }

    speech = normalize_lufs(
        resample_vhq(_make_speech_like_signal(sr=16000, duration_s=2.0), 16000, 16000),
        sr=16000,
    )

    t1, off1, seg1 = select_background_segment(
        pools, master_seed=20261207, prompt_id="EN_PRM_001", n_samples=len(speech), target_sr=sr
    )
    t2, off2, seg2 = select_background_segment(
        pools, master_seed=20261207, prompt_id="EN_PRM_001", n_samples=len(speech), target_sr=sr
    )
    assert t1.track_id == t2.track_id
    assert off1 == off2
    assert np.array_equal(seg1, seg2)

    for target_snr in (15.0, 5.0):
        res = mix_at_snr(
            speech,
            seg1,
            bg_track_id=t1.track_id,
            bg_offset_s=off1,
            target_snr_db=target_snr,
            sr=sr,
        )
        assert abs(res.measured_snr_db - target_snr) < 0.01
        assert float(np.max(np.abs(res.audio))) <= 10.0 ** (-1.0 / 20.0) + 1e-6


def test_transcode_libopus_memory_roundtrip() -> None:
    speech = normalize_lufs(
        resample_vhq(_make_speech_like_signal(sr=16000, duration_s=1.5), 16000, 16000),
        sr=16000,
    )
    wav_bytes = encode_wav_bytes_pcm16(speech, sr=16000)

    for bitrate, app in ((16, "voip"), (32, "audio")):
        out_bytes = transcode_libopus_memory(
            wav_bytes, bitrate_kbps=bitrate, opus_app=app, target_sr=16000
        )
        decoded, out_sr = sf.read(io.BytesIO(out_bytes), dtype="float32")
        assert out_sr == 16000
        assert decoded.ndim == 1
        assert abs(len(decoded) - len(speech)) < 800  # < 50 ms codec framing tolerance


def test_degrade_directory_standalone(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    sig = _make_speech_like_signal(sr=24000, duration_s=1.2)
    sf.write(str(in_dir / "sample.wav"), sig, 24000, subtype="PCM_16")

    count = degrade_directory(in_dir, out_dir, preset="whatsapp-opus32")
    assert count == 1
    out_file = out_dir / "sample.wav"
    assert out_file.exists()
    info = sf.info(str(out_file))
    assert info.samplerate == 16000
    assert info.channels == 1
