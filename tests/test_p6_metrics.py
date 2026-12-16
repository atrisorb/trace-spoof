"""Unit tests for Pipeline P6 biometric metrics (ROCCH-EER, minDCF, actDCF, Cllr, bootstrap)."""

from __future__ import annotations

import numpy as np

from tracespoof.metrics.biometric import (
    compute_act_dcf,
    compute_cllr,
    compute_min_dcf_and_threshold,
    compute_rocch_eer,
    evaluate_biometrics,
    fit_logistic_calibrator,
    holm_bonferroni,
    speaker_cluster_bootstrap,
)


def test_perfect_separation_metrics() -> None:
    bon = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
    spf = np.array([-5.0, -4.0, -3.0, -2.0, -1.0])
    eer = compute_rocch_eer(bon, spf)
    min_dcf, tau = compute_min_dcf_and_threshold(bon, spf)
    act_dcf, far, frr = compute_act_dcf(bon, spf, tau)
    cllr = compute_cllr(bon, spf)
    assert eer == 0.0
    assert min_dcf == 0.0
    assert act_dcf == 0.0
    assert far == 0.0 and frr == 0.0
    assert cllr < 0.1


def test_overlapping_gaussian_eer_and_calibration() -> None:
    rng = np.random.default_rng(42)
    bon = rng.normal(1.0, 1.0, size=500)
    spf = rng.normal(-1.0, 1.0, size=500)
    # Theoretical EER for N(+1,1) vs N(-1,1) is Phi(-1) ~= 15.87%
    res = evaluate_biometrics(bon, spf)
    assert 12.0 < res.eer_pct < 20.0
    assert 0.0 < res.min_dcf < 1.0

    cal = fit_logistic_calibrator(bon, spf)
    assert cal[0] > 0.0
    cllr_cal = compute_cllr(bon, spf, calibrator=cal)
    assert 0.0 < cllr_cal < 0.7


def test_speaker_cluster_bootstrap_and_holm() -> None:
    rng = np.random.default_rng(7)
    bon_clusters = {f"B{i}": rng.normal(1.2, 0.8, size=25) for i in range(10)}
    spf_clusters = {f"S{i}": rng.normal(-1.2, 0.8, size=25) for i in range(10)}

    pt, lo, hi = speaker_cluster_bootstrap(
        bon_clusters,
        spf_clusters,
        lambda b, s: compute_rocch_eer(b, s) * 100.0,
        n_bootstrap=200,
        seed=42,
    )
    assert lo <= pt <= hi
    assert hi - lo > 0.0

    adj = holm_bonferroni([0.001, 0.04, 0.03, 0.20])
    assert abs(adj[0] - 0.004) < 1e-9
    assert abs(adj[2] - 0.09) < 1e-9
    assert abs(adj[1] - 0.09) < 1e-9
    assert abs(adj[3] - 0.20) < 1e-9
