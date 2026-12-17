"""Acceptance tests for TRACE-Spoof 2.0 independent metrics, hierarchical stats, P9 QC, and P12 helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tracespoof.research.metrics_v2 import (
    compute_act_dcf_v2,
    compute_brier_v2,
    compute_cllr_v2,
    compute_min_cllr_v2,
    compute_min_dcf_v2,
    compute_rocch_eer_v2,
    evaluate_metrics_v2,
    fit_affine_calibrator_v2,
)
from tracespoof.research.p9_quality import compute_repetition_score, compute_wer_cer, normalize_text
from tracespoof.research.p12_confounders import (
    _center_window,
    _estimate_codec_delay_ms,
    _independent_active_snr_db,
)
from tracespoof.research.stats_v2 import (
    benjamini_hochberg_fdr,
    classify_verdict,
    generate_hierarchical_bootstrap_indices,
    holm_bonferroni,
    summarize_bootstrap_distribution,
)

# --- Metrics v2 invariants (P10) ---


def test_metrics_v2_tie_grouped_act_dcf_equals_min_dcf_exact() -> None:
    rng = np.random.default_rng(123)
    tar = rng.choice([-3.0, -1.0, 0.0, 0.0, 1.0, 2.0], size=300)
    non = rng.choice([-3.0, -2.0, -1.0, 0.0, 0.0, 1.0], size=900)
    mdcf, tau = compute_min_dcf_v2(tar, non)
    adcf, far, frr = compute_act_dcf_v2(tar, non, tau)
    assert abs(mdcf - adcf) < 1e-12
    assert 0.0 <= far <= 1.0 and 0.0 <= frr <= 1.0


def test_metrics_v2_all_tied_constant_scores() -> None:
    tar = np.zeros(50)
    non = np.zeros(100)
    res = evaluate_metrics_v2(tar, non)
    assert abs(res.roc_auc - 0.5) < 1e-9
    assert abs(res.rocch_eer_pct - 50.0) < 1e-9
    assert abs(res.min_dcf - 1.0) < 1e-9
    assert abs(res.act_dcf_at_tau_opt - res.min_dcf) < 1e-12


def test_metrics_v2_perfect_separation_and_inversion() -> None:
    tar = np.array([10.0, 11.0, 12.0, 13.0])
    non = np.array([-10.0, -11.0, -12.0, -13.0])
    res = evaluate_metrics_v2(tar, non)
    assert res.rocch_eer_pct == 0.0
    assert res.empirical_eer_pct == 0.0
    assert abs(res.roc_auc - 1.0) < 1e-12
    assert res.min_dcf == 0.0
    assert res.min_cllr_bits == 0.0
    assert res.cal_loss_raw_bits >= 0.0

    # Inverted scores: bonafide < spoof -> AUC=0, EER=100% (empirical), ROCCH-EER=50% (convex hull floor)
    res_inv = evaluate_metrics_v2(non, tar)
    assert abs(res_inv.roc_auc - 0.0) < 1e-12
    assert abs(res_inv.rocch_eer_pct - 50.0) < 1e-9


def test_metrics_v2_missing_class_returns_nan() -> None:
    res1 = evaluate_metrics_v2(np.array([1.0, 2.0]), np.array([]))
    res2 = evaluate_metrics_v2(np.array([]), np.array([-1.0, -2.0]))
    for r in (res1, res2):
        assert math.isnan(r.rocch_eer_pct)
        assert math.isnan(r.empirical_eer_pct)
        assert math.isnan(r.roc_auc)
        assert math.isnan(r.min_dcf)
        assert math.isnan(r.act_dcf)
        assert math.isnan(r.cllr_raw_bits)
        assert math.isnan(r.min_cllr_bits)
        assert math.isnan(r.brier_raw)


def test_metrics_v2_nonfinite_raises() -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        compute_rocch_eer_v2(np.array([1.0, np.nan]), np.array([0.0]))
    with pytest.raises(ValueError, match="Non-finite"):
        compute_min_dcf_v2(np.array([1.0]), np.array([np.inf]))


def test_metrics_v2_extreme_and_imbalanced_scores() -> None:
    rng = np.random.default_rng(7)
    tar = rng.normal(500.0, 10.0, size=5)
    non = rng.normal(-500.0, 10.0, size=5000)
    res = evaluate_metrics_v2(tar, non)
    assert res.rocch_eer_pct == 0.0
    assert math.isfinite(res.cllr_raw_bits)
    assert 0.0 <= res.brier_raw <= 1.0


def test_metrics_v2_calibration_improves_or_matches_cllr_and_ge_mincllr() -> None:
    rng = np.random.default_rng(99)
    tar = rng.normal(2.0, 1.0, size=400) + 5.0  # badly shifted raw logits
    non = rng.normal(0.0, 1.0, size=400) + 5.0
    cal = fit_affine_calibrator_v2(tar, non)
    c_raw = compute_cllr_v2(tar, non)
    c_cal = compute_cllr_v2(tar, non, calibrator=cal)
    c_min = compute_min_cllr_v2(tar, non)
    assert c_cal < c_raw
    assert c_min <= c_cal + 1e-6
    assert 0.0 <= compute_brier_v2(tar, non, calibrator=cal) <= 1.0


# --- Statistics v2 invariants (P11) ---


def test_holm_and_bh_fdr_properties() -> None:
    ps = [0.001, 0.02, 0.04, 0.50]
    h = holm_bonferroni(ps)
    f = benjamini_hochberg_fdr(ps)
    assert len(h) == len(ps) and len(f) == len(ps)
    # Holm is always >= BH-FDR >= raw p
    for p, hp, fp in zip(ps, h, f, strict=True):
        assert p <= fp + 1e-12 <= hp + 1e-12 <= 1.0 + 1e-12
    assert math.isnan(holm_bonferroni([math.nan])[0])
    assert math.isnan(benjamini_hochberg_fdr([math.nan])[0])


def test_hierarchical_bootstrap_preserves_strata_counts() -> None:
    strata = [("en", "male")] * 5 + [("en", "female")] * 5 + [("it", "male")] * 5 + [("it", "female")] * 5
    counts = [10] * 20
    boots = generate_hierarchical_bootstrap_indices(strata, counts, n_bootstrap=50, seed=42)
    assert len(boots) == 50
    for b in boots:
        assert b.size == 200
        # Indices 0..49 are en-male, 50..99 en-female, 100..149 it-male, 150..199 it-female
        assert np.sum((b >= 0) & (b < 50)) == 50
        assert np.sum((b >= 50) & (b < 100)) == 50
        assert np.sum((b >= 100) & (b < 150)) == 50
        assert np.sum((b >= 150) & (b < 200)) == 50


def test_centered_null_bootstrap_false_positive_calibration() -> None:
    """Verify centered-null bootstrap controls false positives near nominal 5% under H0."""
    rng = np.random.default_rng(2026)
    n_trials = 200
    fp = 0
    for _ in range(n_trials):
        sample = rng.normal(0.0, 1.0, size=30)
        obs = float(np.mean(sample))
        idx = rng.integers(0, 30, size=(300, 30))
        b_means = np.mean(sample[idx], axis=1)
        res = summarize_bootstrap_distribution(obs, b_means)
        if res.p_value_raw < 0.05:
            fp += 1
    fpr = fp / n_trials
    # Allow Monte Carlo tolerance around 0.05 (0.01 .. 0.12)
    assert 0.01 <= fpr <= 0.12


def test_equivalence_and_verdict_taxonomy() -> None:
    rng = np.random.default_rng(11)
    # Small effect tightly inside [-3, +3] margin -> equivalent
    b_small = rng.normal(0.2, 0.4, size=1000)
    res_eq = summarize_bootstrap_distribution(0.2, b_small, equiv_margin=3.0)
    assert res_eq.equiv_passed is True
    assert classify_verdict(point=0.2, p_adj=0.60, equiv_passed=True, is_exploratory_cohort=False) == "EQUIVALENT"
    assert classify_verdict(point=5.0, p_adj=0.001, equiv_passed=False, expected_sign=1, is_exploratory_cohort=False) == "CONFIRMED"
    assert classify_verdict(point=-5.0, p_adj=0.001, equiv_passed=False, expected_sign=1, is_exploratory_cohort=False) == "CONTRARY"
    assert classify_verdict(point=1.5, p_adj=0.30, equiv_passed=False, is_exploratory_cohort=False) == "INCONCLUSIVE"
    assert classify_verdict(point=5.0, p_adj=0.001, equiv_passed=False, is_exploratory_cohort=True) == "EXPLORATORY"
    assert classify_verdict(point=math.nan, p_adj=0.1, equiv_passed=None, is_exploratory_cohort=False) == "UNIDENTIFIABLE"


# --- P9 normalization & WER/CER ---


def test_p9_text_normalization_and_wer_cer() -> None:
    assert normalize_text("L’uomo ha 3 cani!", lang="it") == "l uomo ha tre cani"
    assert normalize_text("It’s 20 degrees—cold.", lang="en") == "it's twenty degrees cold"
    wc = compute_wer_cer("one two three four", "one two five four")
    assert wc["substitutions"] == 1 and wc["insertions"] == 0 and wc["deletions"] == 0
    assert abs(wc["wer"] - 0.25) < 1e-9
    assert wc["wer_band"] == "20-40%"
    assert compute_repetition_score("hello world today hello world today hello world today") > 0.3


# --- P12 framing & DSP helpers ---


def test_p12_center_window_delay_and_snr() -> None:
    long_wav = np.arange(100000, dtype=np.float32)
    win = _center_window(long_wav, 64600)
    assert win.shape == (64600,)
    assert win[0] == (100000 - 64600) // 2

    short_wav = np.ones(10000, dtype=np.float32)
    win_s = _center_window(short_wav, 64600)
    assert win_s.shape == (64600,)

    # Delay estimation on shifted noise
    rng = np.random.default_rng(5)
    sig = rng.normal(0.0, 0.2, size=16000).astype(np.float32)
    shifted = np.concatenate([np.zeros(80, dtype=np.float32), sig[:-80]])  # +5.0 ms shift
    delay = _estimate_codec_delay_ms(sig, shifted, 16000)
    assert abs(delay - 5.0) < 0.2

    # Independent SNR on known 10 dB sine + noise
    t = np.arange(16000) / 16000.0
    speech = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    bg = (0.5 / (10.0 ** 0.5) * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    snr = _independent_active_snr_db(speech, bg, 16000)
    assert abs(snr - 10.0) < 0.2
