"""Deterministic multi-crop framing for 16 kHz anti-spoofing detectors.

Avoids random cropping or zero-padding artifacts:
- Clips shorter than `window_samples` (default 64,600 = 4.0375s): deterministic repeat-padding.
- Clips in [window_samples, multi_crop_threshold_samples] (<= 4.5s): single center crop.
- Clips longer than `multi_crop_threshold_samples` (> 4.5s): K equidistant windows
  (start, center, end for K=3), whose LLR scores and embeddings are averaged.
"""

from __future__ import annotations

import numpy as np


def extract_deterministic_crops(
    audio: np.ndarray,
    *,
    sr: int = 16000,
    window_samples: int = 64600,
    multi_crop_eval: int = 3,
    multi_crop_threshold_s: float = 4.5,
) -> np.ndarray:
    """Return a 2-D float32 array of shape `(n_crops, window_samples)`."""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = wav.shape[0]
    if n == 0:
        return np.zeros((1, window_samples), dtype=np.float32)

    if n < window_samples:
        reps = int(np.ceil(window_samples / n))
        padded = np.tile(wav, reps)[:window_samples]
        return padded[np.newaxis, :]

    threshold_samples = int(sr * multi_crop_threshold_s)
    if multi_crop_eval <= 1 or n <= threshold_samples:
        start = (n - window_samples) // 2
        return wav[start : start + window_samples][np.newaxis, :]

    max_start = n - window_samples
    starts = np.linspace(0, max_start, num=multi_crop_eval, dtype=np.int64)
    crops = np.stack([wav[int(s) : int(s) + window_samples] for s in starts], axis=0)
    return crops.astype(np.float32, copy=False)
