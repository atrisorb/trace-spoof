"""Unit tests for Pipeline P4 deterministic framing and detector architectures."""

from __future__ import annotations

import numpy as np
import torch

from tracespoof.detectors.aasist_arch import Model as AASISTModel
from tracespoof.detectors.framing import extract_deterministic_crops
from tracespoof.detectors.rawnet2_arch import RawNet2Model
from tracespoof.detectors.zoo import AASIST_DEFAULT_DARGS


def test_framing_repeat_pad_short_clip() -> None:
    short = np.arange(1000, dtype=np.float32)
    crops = extract_deterministic_crops(short, sr=16000, window_samples=64600, multi_crop_eval=3)
    assert crops.shape == (1, 64600)
    assert np.array_equal(crops[0, :1000], short)
    assert np.array_equal(crops[0, 1000:2000], short)


def test_framing_single_center_crop_medium_clip() -> None:
    # 4.2s = 67200 samples (between 64600 and 72000) -> 1 center crop
    med = np.arange(67200, dtype=np.float32)
    crops = extract_deterministic_crops(med, sr=16000, window_samples=64600, multi_crop_eval=3)
    assert crops.shape == (1, 64600)
    expected_start = (67200 - 64600) // 2
    assert crops[0, 0] == float(expected_start)


def test_framing_three_equidistant_crops_long_clip() -> None:
    # 6.0s = 96000 samples (> 4.5s) -> 3 equidistant crops: start, center, end
    long_wav = np.arange(96000, dtype=np.float32)
    crops = extract_deterministic_crops(long_wav, sr=16000, window_samples=64600, multi_crop_eval=3)
    assert crops.shape == (3, 64600)
    assert crops[0, 0] == 0.0
    assert crops[2, -1] == 95999.0


def test_aasist_and_rawnet2_forward_shapes() -> None:
    x = torch.randn(2, 64600, dtype=torch.float32)
    aasist = AASISTModel(AASIST_DEFAULT_DARGS).eval()
    rawnet = RawNet2Model().eval()
    with torch.no_grad():
        emb_a, out_a = aasist(x)
        emb_r, out_r = rawnet(x)
    assert emb_a.shape == (2, 160)
    assert out_a.shape == (2, 2)
    assert emb_r.shape == (2, 1024)
    assert out_r.shape == (2, 2)
