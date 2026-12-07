"""Deterministic audio I/O, silence trimming, F0 gender estimation, and hashing utilities."""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate


def deterministic_rank(master_seed: int, key: str) -> str:
    """Return a deterministic HMAC-SHA256 hex digest for reproducible ordering."""
    return hmac.new(
        str(master_seed).encode("utf-8"),
        key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel array to 1-D float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return arr.reshape(-1)


def compute_rms_dbfs(audio: np.ndarray, floor_db: float = -120.0) -> float:
    """Compute RMS level in dBFS."""
    arr = to_mono_float32(audio)
    if arr.size == 0:
        return floor_db
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms <= 1e-12:
        return floor_db
    return float(20.0 * np.log10(rms))


def compute_active_rms_dbfs(
    audio: np.ndarray,
    sr: int,
    frame_ms: float = 20.0,
    activity_margin_db: float = 20.0,
) -> float:
    """Compute speech-active RMS in dBFS by excluding low-energy silence frames."""
    arr = to_mono_float32(audio)
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    n_frames = len(arr) // frame_len
    if n_frames == 0:
        return compute_rms_dbfs(arr)

    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
    frame_power = np.mean(frames**2, axis=1)
    max_power = float(np.max(frame_power))
    if max_power <= 1e-12:
        return -120.0

    thresh = max_power * (10.0 ** (-activity_margin_db / 10.0))
    active = frame_power[frame_power >= thresh]
    if active.size == 0:
        return compute_rms_dbfs(arr)
    return float(10.0 * np.log10(float(np.mean(active))))


def compute_peak_dbfs(audio: np.ndarray, floor_db: float = -120.0) -> float:
    """Compute peak sample amplitude in dBFS."""
    arr = to_mono_float32(audio)
    if arr.size == 0:
        return floor_db
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-12:
        return floor_db
    return float(20.0 * np.log10(peak))


def trim_silence(
    audio: np.ndarray,
    sr: int,
    threshold_dbfs: float = -40.0,
    pad_ms: float = 50.0,
) -> np.ndarray:
    """Trim leading and trailing silence below threshold_dbfs with symmetric padding."""
    arr = to_mono_float32(audio)
    if arr.size == 0:
        return arr

    thresh_amp = 10.0 ** (threshold_dbfs / 20.0)
    frame_len = max(1, int(sr * 0.01))  # 10 ms frames
    n_frames = max(1, len(arr) // frame_len)
    trimmed_len = n_frames * frame_len
    frames = arr[:trimmed_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    active_idx = np.where(frame_rms >= thresh_amp)[0]
    if active_idx.size == 0:
        return arr

    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(active_idx[0]) * frame_len - pad)
    end = min(len(arr), (int(active_idx[-1]) + 1) * frame_len + pad)
    return arr[start:end]


def build_enrollment_clip(
    segments: list[tuple[np.ndarray, str]],
    sr: int,
    min_duration_s: float = 11.0,
    max_duration_s: float = 16.0,
    gap_ms: float = 150.0,
) -> tuple[np.ndarray, str]:
    """Concatenate trimmed reference utterances with 150 ms silence to reach [min, max] s."""
    gap = np.zeros(int(sr * gap_ms / 1000.0), dtype=np.float32)
    pieces: list[np.ndarray] = []
    texts: list[str] = []
    total_samples = 0
    max_samples = int(sr * max_duration_s)
    min_samples = int(sr * min_duration_s)

    for raw_audio, text in segments:
        trimmed = trim_silence(raw_audio, sr)
        if trimmed.size == 0:
            continue
        if not pieces and trimmed.size > max_samples:
            # Single long utterance (e.g. MLS 16-20s): keep clean prefix up to max_duration_s
            pieces.append(trimmed[:max_samples])
            texts.append(text.strip())
            total_samples = pieces[0].size
            break

        projected = total_samples + (gap.size if pieces else 0) + trimmed.size
        if pieces and projected > max_samples and total_samples >= min_samples:
            break
        if pieces:
            pieces.append(gap)
            total_samples += gap.size
        pieces.append(trimmed)
        texts.append(text.strip())
        total_samples += trimmed.size
        if total_samples >= min_samples:
            break

    if not pieces:
        raise ValueError("No non-empty audio segments provided for enrollment clip")

    combined = np.concatenate(pieces)
    if combined.size > max_samples:
        combined = combined[:max_samples]
    return combined.astype(np.float32), " ".join(texts)


def estimate_median_f0(audio: np.ndarray, sr: int) -> float:
    """Deterministic autocorrelation median F0 estimator (Hz) for speaker gender verification."""
    arr = to_mono_float32(audio)
    frame = int(0.04 * sr)
    hop = int(0.02 * sr)
    min_lag = max(1, int(sr / 320.0))
    max_lag = max(min_lag + 1, int(sr / 70.0))
    f0s: list[float] = []
    limit = min(len(arr), sr * 10)
    for start in range(0, max(0, limit - frame), hop):
        seg = arr[start : start + frame]
        if float(np.sqrt(np.mean(seg**2))) < 0.02:
            continue
        seg = seg - float(np.mean(seg))
        ac = correlate(seg, seg, mode="full")[frame - 1 :]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        peak_idx = min_lag + int(np.argmax(ac[min_lag:max_lag]))
        if ac[peak_idx] > 0.45:
            f0s.append(sr / peak_idx)
    return float(np.median(f0s)) if f0s else 0.0


def write_pcm16_wav_atomic(path: Path, audio: np.ndarray, sr: int) -> str:
    """Atomically write 16-bit PCM WAV via .part file and return its SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(to_mono_float32(audio), -1.0, 1.0)
    part = path.with_suffix(path.suffix + ".part")
    sf.write(str(part), arr, sr, subtype="PCM_16", format="WAV")
    part.replace(path)
    return sha256_file(path)
