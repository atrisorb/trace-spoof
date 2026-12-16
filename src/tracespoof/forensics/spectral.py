"""Mechanistic acoustic, spectral, and sub-band occlusion forensics (Pipeline P5).

Computes:
- Welch PSD (Hann 1024, 50% overlap) in 4 forensic sub-bands:
    B1: [0, 1] kHz, B2: [1, 2] kHz, B3: [2, 4] kHz, B4: [4, 8] kHz
- Spectral flatness, phase group-delay variance, modulation spectrum energy (2-16 Hz)
- Linear-phase zero-phase FIR sub-band occlusion filters for counterfactual attribution
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, sosfiltfilt, welch

FORENSIC_BANDS_HZ: dict[str, tuple[float, float]] = {
    "B1_0_1k": (0.0, 1000.0),
    "B2_1_2k": (1000.0, 2000.0),
    "B3_2_4k": (2000.0, 4000.0),
    "B4_4_8k": (4000.0, 8000.0),
}


def extract_spectral_features(audio: np.ndarray, sr: int = 16000) -> dict[str, float]:
    """Extract forensic sub-band PSD, spectral flatness, group-delay var, and modulation energy."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size < 1024:
        x = np.pad(x, (0, 1024 - x.size))

    # Welch PSD (Hann window 1024, 50% overlap)
    freqs, psd = welch(x, fs=sr, window="hann", nperseg=1024, noverlap=512, scaling="density")
    psd_safe = np.maximum(psd, 1e-18)

    feats: dict[str, float] = {}
    total_pow = float(np.sum(psd_safe))
    for name, (f_lo, f_hi) in FORENSIC_BANDS_HZ.items():
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        band_psd = psd_safe[mask]
        mean_db = float(10.0 * np.log10(np.mean(band_psd))) if band_psd.size > 0 else -180.0
        rel_pow = float(np.sum(band_psd) / max(total_pow, 1e-18))
        feats[f"psd_db_{name}"] = round(mean_db, 4)
        feats[f"rel_pow_{name}"] = round(rel_pow, 6)

    # Spectral flatness (Wiener entropy: geometric mean / arithmetic mean)
    geo_mean = float(np.exp(np.mean(np.log(psd_safe))))
    arith_mean = float(np.mean(psd_safe))
    feats["spectral_flatness"] = round(geo_mean / max(arith_mean, 1e-18), 6)

    # Spectral roll-off (85% cumulative energy frequency in Hz)
    cum = np.cumsum(psd_safe)
    roll_idx = int(np.searchsorted(cum, 0.85 * cum[-1]))
    roll_idx = min(roll_idx, len(freqs) - 1)
    feats["spectral_rolloff_85_hz"] = round(float(freqs[roll_idx]), 2)

    # Phase group-delay variance across voiced frames (512-sample Hann STFT)
    frame_len = 512
    hop = 256
    n_frames = max(1, (len(x) - frame_len) // hop)
    win = np.hanning(frame_len)
    gd_vars: list[float] = []
    for i in range(min(n_frames, 200)):
        seg = x[i * hop : i * hop + frame_len]
        if float(np.mean(seg**2)) < 1e-5:
            continue
        spec = np.fft.rfft(seg * win)
        phase = np.unwrap(np.angle(spec))
        gd = -np.diff(phase)
        gd_vars.append(float(np.var(gd)))
    feats["group_delay_var"] = round(float(np.mean(gd_vars)) if gd_vars else 0.0, 5)

    # Modulation spectrum energy (2-16 Hz) on 10 ms amplitude envelope (100 Hz envelope rate)
    env_hop = max(1, sr // 100)  # 10 ms -> fs_env = 100 Hz
    n_env = len(x) // env_hop
    if n_env >= 32:
        env = np.sqrt(
            np.mean(x[: n_env * env_hop].reshape(n_env, env_hop) ** 2, axis=1) + 1e-12
        )
        env = env - np.mean(env)
        mf, mpsd = welch(env, fs=100.0, nperseg=min(128, n_env))
        mod_mask = (mf >= 2.0) & (mf <= 16.0)
        mod_ratio = float(np.sum(mpsd[mod_mask]) / max(float(np.sum(mpsd)), 1e-18))
        feats["mod_energy_2_16hz"] = round(mod_ratio, 6)
    else:
        feats["mod_energy_2_16hz"] = 0.0

    return feats


def occlude_subband(
    audio: np.ndarray,
    band_name: str,
    *,
    sr: int = 16000,
) -> np.ndarray:
    """Attenuate a single forensic sub-band with a zero-phase Butterworth filter."""
    if band_name not in FORENSIC_BANDS_HZ:
        raise ValueError(f"Unknown band '{band_name}'")
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size < 64:
        return x.astype(np.float32)

    nyq = 0.5 * sr
    f_lo, f_hi = FORENSIC_BANDS_HZ[band_name]

    if f_lo <= 0.0:
        # Remove [0, f_hi] via high-pass at f_hi
        sos = butter(6, f_hi / nyq, btype="highpass", output="sos")
        y = sosfiltfilt(sos, x)
    elif f_hi >= nyq - 1.0:
        # Remove [f_lo, nyq] via low-pass at f_lo
        sos = butter(6, f_lo / nyq, btype="lowpass", output="sos")
        y = sosfiltfilt(sos, x)
    else:
        # Remove [f_lo, f_hi] via bandstop
        b, a = butter(4, [f_lo / nyq, f_hi / nyq], btype="bandstop")
        y = filtfilt(b, a, x)

    return np.clip(y, -1.0, 1.0).astype(np.float32)
