"""Unit tests for Pipeline P5 spectral/occlusion forensics and Pipeline P6 reporting helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tracespoof.forensics.spectral import (
    FORENSIC_BANDS_HZ,
    extract_spectral_features,
    occlude_subband,
)
from tracespoof.pipelines.p6_report import (
    _acceptance_curve,
    _paired_cluster_bootstrap_diff,
    _plot_fig1_protocol,
    _tex_safe_macro_name,
)


def test_spectral_features_and_subband_occlusion() -> None:
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Two tones: 500 Hz (in B1) and 6000 Hz (in B4)
    sig = 0.3 * np.sin(2.0 * np.pi * 500.0 * t) + 0.3 * np.sin(2.0 * np.pi * 6000.0 * t)

    feats = extract_spectral_features(sig, sr=sr)
    for band in FORENSIC_BANDS_HZ:
        assert f"psd_db_{band}" in feats
        assert f"rel_pow_{band}" in feats
    assert 0.0 <= feats["spectral_flatness"] <= 1.0
    assert feats["spectral_rolloff_85_hz"] > 5000.0

    # Occluding B4 (4-8 kHz) should strongly attenuate the 6000 Hz tone while keeping B1
    occ_b4 = occlude_subband(sig, "B4_4_8k", sr=sr)
    feats_occ = extract_spectral_features(occ_b4, sr=sr)
    assert feats_occ["psd_db_B4_4_8k"] < feats["psd_db_B4_4_8k"] - 15.0
    assert abs(feats_occ["psd_db_B1_0_1k"] - feats["psd_db_B1_0_1k"]) < 3.0


def test_paired_bootstrap_and_latex_helpers(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    bon = {f"S{i}": rng.normal(2.0, 0.5, size=20) for i in range(6)}
    spf_easy = {f"S{i}": rng.normal(-2.0, 0.5, size=20) for i in range(6)}
    spf_hard = {f"S{i}": rng.normal(1.2, 0.7, size=20) for i in range(6)}

    res = _paired_cluster_bootstrap_diff(bon, spf_hard, bon, spf_easy, n_bootstrap=200, seed=7)
    assert res["delta_eer_pct"] > 10.0
    assert res["ci_lo"] > 0.0
    assert res["p_value"] < 0.05

    assert _tex_safe_macro_name("C4b_wild05") == "CFourbwildZeroFive"

    fig_path = tmp_path / "fig1.pdf"
    _plot_fig1_protocol(fig_path)
    assert fig_path.exists() and fig_path.stat().st_size > 1000


def test_acceptance_curve_includes_ties_and_tails() -> None:
    scores = np.array([-20, 1, 1, 30])
    thresholds, rates = _acceptance_curve(scores, -21, 31)
    np.testing.assert_array_equal(thresholds, [-21, -20, 1, 30, 31])
    np.testing.assert_allclose(rates, [100 * np.mean(scores >= t) for t in thresholds])
