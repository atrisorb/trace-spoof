"""Symmetric DSP degradation chain for TRACE-Spoof (Pipeline P3 & `tracespoof degrade`).

Implements:
1. VHQ soxr resampling to 16 kHz mono float64.
2. ITU-R BS.1770-4 integrated loudness normalization (-23.0 LUFS) with uniform soft-knee
   true-peak limiting (-1.0 dBTP) and deterministic TPDF dithering.
3. ITU-T P.56-style active speech power estimation and exact-SNR environmental mixing
   with deterministic HMAC-SHA256 background selection and headroom scaling.
4. Real-world libopus transcoding (encode Ogg/Opus at 48 kHz -> decode to 16 kHz PCM16
   with soxr precision=28) using in-memory pipes (zero temporary disk I/O).
"""

from __future__ import annotations

import hashlib
import hmac
import io
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import soxr

from tracespoof.dsp.audio_io import to_mono_float32


@dataclass(frozen=True)
class BackgroundTrack:
    """In-memory 16 kHz mono float64 background audio track."""

    track_id: str
    pool: str  # 'demand' | 'video_stems'
    samples: np.ndarray  # 1-D float64 at target_sr
    sample_rate_hz: int


@dataclass(frozen=True)
class MixResult:
    """Result of calibrated environmental mixing."""

    audio: np.ndarray  # float64 at target_sr
    bg_track_id: str
    bg_offset_s: float
    target_snr_db: float
    measured_snr_db: float
    headroom_scale: float


def _hmac_int(seed: int, key: str) -> int:
    digest = hmac.new(
        str(seed).encode("utf-8"),
        key.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return int.from_bytes(digest[:8], "big")


def resample_vhq(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample mono audio to target_sr float64 using soxr VHQ preset."""
    arr = np.asarray(to_mono_float32(audio), dtype=np.float64)
    if arr.size == 0 or orig_sr == target_sr:
        return arr
    return np.asarray(soxr.resample(arr, orig_sr, target_sr, quality="VHQ"), dtype=np.float64)


def soft_knee_true_peak_limit(
    audio: np.ndarray,
    limit_dbtp: float = -1.0,
    knee_db: float = 1.5,
) -> np.ndarray:
    """Apply identical smooth soft-knee limiting so peak amplitude never exceeds limit_dbtp."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return arr
    limit_lin = 10.0 ** (limit_dbtp / 20.0)
    peak = float(np.max(np.abs(arr)))
    if peak <= limit_lin:
        return arr

    knee_start = 10.0 ** ((limit_dbtp - knee_db) / 20.0)
    headroom = limit_lin - knee_start
    mag = np.abs(arr)
    over = mag > knee_start
    out = arr.copy()
    if np.any(over):
        excess = (mag[over] - knee_start) / max(headroom, 1e-12)
        limited_mag = knee_start + headroom * np.tanh(excess)
        out[over] = np.sign(arr[over]) * limited_mag
    # Final safety clamp in case of numerical edge cases
    return np.clip(out, -limit_lin, limit_lin)


def normalize_lufs(
    audio: np.ndarray,
    sr: int = 16000,
    target_lufs: float = -23.0,
    true_peak_limit_dbtp: float = -1.0,
) -> np.ndarray:
    """Normalize mono audio to target ITU-R BS.1770-4 integrated LUFS with soft-knee limiting."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return arr

    loudness = float("-inf")
    if len(arr) >= int(0.4 * sr):
        meter = pyln.Meter(sr)
        try:
            loudness = float(meter.integrated_loudness(arr))
        except ValueError:
            loudness = float("-inf")

    if not np.isfinite(loudness) or loudness < -70.0:
        # Fallback for ultra-short or near-silent clips: active power normalization
        p_act = compute_active_speech_power(arr, sr)
        if p_act <= 1e-12:
            return arr
        loudness = float(10.0 * np.log10(p_act))

    gain = 10.0 ** ((target_lufs - loudness) / 20.0)
    scaled = arr * gain
    return soft_knee_true_peak_limit(scaled, limit_dbtp=true_peak_limit_dbtp)


def compute_active_speech_power(
    audio: np.ndarray,
    sr: int = 16000,
    frame_ms: float = 20.0,
    activity_margin_db: float = 15.9,
) -> float:
    """Compute ITU-T P.56-style active speech power (mean square over active frames).

    Excludes inter-word silence frames below (max_frame_power - activity_margin_db).
    15.9 dB corresponds to the standard ITU-T P.56 activity margin.
    """
    arr = np.asarray(audio, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    n_frames = len(arr) // frame_len
    if n_frames == 0:
        return float(np.mean(arr**2))

    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_power = np.mean(frames**2, axis=1)
    max_power = float(np.max(frame_power))
    if max_power <= 1e-12:
        return 0.0

    thresh = max_power * (10.0 ** (-activity_margin_db / 10.0))
    active = frame_power[frame_power >= thresh]
    if active.size == 0:
        return float(np.mean(arr**2))
    return float(np.mean(active))


def apply_tpdf_dither(audio: np.ndarray, master_seed: int, key: str) -> np.ndarray:
    """Apply deterministic 1-LSB TPDF dithering prior to 16-bit PCM quantization."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return arr
    rng_seed = _hmac_int(master_seed, f"dither:{key}") & 0xFFFFFFFFFFFFFFFF
    rng = np.random.default_rng(rng_seed)
    lsb = 1.0 / 32768.0
    dither = (rng.random(arr.size) - rng.random(arr.size)) * lsb
    return np.clip(arr + dither, -1.0, 1.0)


def load_background_pool(
    backgrounds_root: Path,
    target_sr: int = 16000,
) -> dict[str, list[BackgroundTrack]]:
    """Load and resample DEMAND and Video Stems background pools into memory."""
    pools: dict[str, list[BackgroundTrack]] = {"demand": [], "video_stems": []}
    for pool_name in ("demand", "video_stems"):
        pool_dir = backgrounds_root / pool_name
        if not pool_dir.exists():
            continue
        for wav_path in sorted(pool_dir.glob("*.wav")):
            data, sr = sf.read(str(wav_path), dtype="float64")
            resampled = resample_vhq(data, int(sr), target_sr)
            pools[pool_name].append(
                BackgroundTrack(
                    track_id=wav_path.stem,
                    pool=pool_name,
                    samples=resampled,
                    sample_rate_hz=target_sr,
                )
            )
    return pools


def select_background_segment(
    pools: dict[str, list[BackgroundTrack]],
    *,
    master_seed: int,
    prompt_id: str,
    n_samples: int,
    target_sr: int = 16000,
    fade_ms: float = 15.0,
) -> tuple[BackgroundTrack, float, np.ndarray]:
    """Deterministically select background track and offset by prompt_id (anti-confounder)."""
    available_pools = [p for p in ("demand", "video_stems") if pools.get(p)]
    if not available_pools:
        raise RuntimeError("Background pool is empty; ensure Pipeline P1 has populated raw_backgrounds/")

    pool_idx = _hmac_int(master_seed, f"bg_pool:{prompt_id}") % len(available_pools)
    pool_tracks = pools[available_pools[pool_idx]]
    track_idx = _hmac_int(master_seed, f"bg_track:{prompt_id}") % len(pool_tracks)
    track = pool_tracks[track_idx]

    bg = track.samples
    if len(bg) == 0:
        raise RuntimeError(f"Background track {track.track_id} is empty")

    if len(bg) >= n_samples:
        max_start = len(bg) - n_samples
        start = _hmac_int(master_seed, f"bg_offset:{prompt_id}") % (max_start + 1)
        seg = bg[start : start + n_samples].copy()
        offset_s = float(start / target_sr)
    else:
        # Loop track if shorter than speech utterance
        start = _hmac_int(master_seed, f"bg_offset:{prompt_id}") % len(bg)
        rolled = np.roll(bg, -start)
        reps = int(np.ceil(n_samples / len(rolled)))
        seg = np.tile(rolled, reps)[:n_samples].copy()
        offset_s = float(start / target_sr)

    # Apply symmetric 15 ms cosine fade-in / fade-out
    fade_len = min(int(target_sr * fade_ms / 1000.0), n_samples // 4)
    if fade_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len)))
        seg[:fade_len] *= ramp
        seg[-fade_len:] *= ramp[::-1]

    return track, offset_s, seg


def mix_at_snr(
    speech_c0: np.ndarray,
    bg_segment: np.ndarray,
    *,
    bg_track_id: str,
    bg_offset_s: float,
    target_snr_db: float,
    sr: int = 16000,
    true_peak_limit_dbtp: float = -1.0,
) -> MixResult:
    """Mix normalized speech with background at exact active-speech SNR with linear headroom."""
    speech = np.asarray(speech_c0, dtype=np.float64)
    bg = np.asarray(bg_segment, dtype=np.float64)
    if len(speech) != len(bg):
        raise ValueError(f"Length mismatch: speech={len(speech)} vs bg={len(bg)}")

    p_speech = compute_active_speech_power(speech, sr=sr)
    p_bg = float(np.mean(bg**2))
    if p_speech <= 1e-12 or p_bg <= 1e-12:
        raise ValueError(f"Zero energy signal in mix_at_snr (p_speech={p_speech}, p_bg={p_bg})")

    gain = float(np.sqrt(p_speech / (p_bg * (10.0 ** (target_snr_db / 10.0)))))
    scaled_bg = gain * bg
    raw_mix = speech + scaled_bg

    limit_lin = 10.0 ** (true_peak_limit_dbtp / 20.0)
    peak = float(np.max(np.abs(raw_mix)))
    alpha = min(1.0, limit_lin / peak) if peak > limit_lin else 1.0
    final_mix = alpha * raw_mix

    # Verify exact measured SNR on the scaled components
    p_speech_out = compute_active_speech_power(alpha * speech, sr=sr)
    p_bg_out = float(np.mean((alpha * scaled_bg) ** 2))
    measured_snr_db = float(10.0 * np.log10(p_speech_out / max(p_bg_out, 1e-18)))

    return MixResult(
        audio=final_mix,
        bg_track_id=bg_track_id,
        bg_offset_s=round(bg_offset_s, 4),
        target_snr_db=float(target_snr_db),
        measured_snr_db=round(measured_snr_db, 4),
        headroom_scale=alpha,
    )


def encode_wav_bytes_pcm16(audio: np.ndarray, sr: int = 16000) -> bytes:
    """Serialize mono float array to in-memory 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    sf.write(buf, arr, sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def transcode_libopus_memory(
    pcm16_wav_bytes: bytes,
    *,
    bitrate_kbps: int,
    opus_app: str = "audio",
    target_sr: int = 16000,
) -> bytes:
    """Transcode WAV bytes through Ogg/Opus at 48 kHz and decode back to 16 kHz PCM16 WAV.

    Uses in-memory stdin/stdout pipes with ffmpeg (zero temporary files on disk).
    """
    enc_cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-c:a",
        "libopus",
        "-b:a",
        f"{bitrate_kbps}k",
        "-vbr",
        "on",
        "-application",
        opus_app,
        "-ar",
        "48000",
        "-ac",
        "1",
        "-f",
        "ogg",
        "pipe:1",
    ]
    enc = subprocess.run(
        enc_cmd,
        input=pcm16_wav_bytes,
        capture_output=True,
        check=False,
    )
    if enc.returncode != 0 or not enc.stdout:
        raise RuntimeError(
            f"ffmpeg libopus encode failed (rc={enc.returncode}): "
            f"{enc.stderr.decode('utf-8', errors='replace').strip()}"
        )

    dec_cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "ogg",
        "-i",
        "pipe:0",
        "-af",
        "aresample=resampler=soxr:precision=28",
        "-ar",
        str(target_sr),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
    ]
    dec = subprocess.run(
        dec_cmd,
        input=enc.stdout,
        capture_output=True,
        check=False,
    )
    if dec.returncode != 0 or not dec.stdout:
        raise RuntimeError(
            f"ffmpeg libopus decode failed (rc={dec.returncode}): "
            f"{dec.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return dec.stdout


def write_bytes_atomic(path: Path, payload: bytes) -> str:
    """Atomically write raw bytes via a .part file and return SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(payload)
    part.replace(path)
    return hashlib.sha256(payload).hexdigest()
