"""Rigorous ASVspoof biometric evaluation metrics and speaker-stratified cluster bootstrap.

Implements:
- ROCCH-EER (%) via Pool Adjacent Violators (PAV) convex hull.
- Normalized minDCF and actDCF under ASVspoof 5 priors (P_tar=0.95, C_miss=1, C_fa=10).
- Log-Likelihood-Ratio Cost (C_llr in bits, Brummer & du Preez) with logistic calibration.
- Speaker-stratified cluster bootstrap (resampling speaker_cluster_id with replacement)
  and Holm-Bonferroni multiple-comparison adjustment.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class BiometricMetrics:
    eer_pct: float
    min_dcf: float
    act_dcf: float
    far_at_tau_pct: float
    frr_at_tau_pct: float
    cllr_bits: float
    n_bonafide: int
    n_spoof: int
    tau_opt: float


def _pav_convex_hull(bonafide_scores: np.ndarray, spoof_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute ROC Convex Hull (Pfa, Pmiss) vertices via Pool Adjacent Violators (PAV)."""
    tar = np.asarray(bonafide_scores, dtype=np.float64)
    non = np.asarray(spoof_scores, dtype=np.float64)
    n_tar = tar.size
    n_non = non.size
    if n_tar == 0 or n_non == 0:
        return np.array([0.0, 1.0]), np.array([1.0, 0.0])

    scores = np.concatenate([tar, non])
    labels = np.concatenate([np.ones(n_tar, dtype=np.float64), np.zeros(n_non, dtype=np.float64)])

    # Sort ascending by score; break ties pessimistically (bonafide before spoof)
    order = np.lexsort((-labels, scores))
    y = labels[order]

    # Pool Adjacent Violators for non-decreasing isotonic regression
    # Stack of [sum_y, count]
    blocks: list[list[float]] = []
    for val in y:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) >= (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]

    # Walk blocks from lowest score to highest score to get (Pfa, Pmiss) vertices
    p_miss = [0.0]
    p_fa = [1.0]
    cum_tar = 0.0
    cum_non = 0.0
    for s_y, cnt in blocks:
        cum_tar += s_y
        cum_non += cnt - s_y
        p_miss.append(cum_tar / n_tar)
        p_fa.append(1.0 - cum_non / n_non)

    return np.asarray(p_fa, dtype=np.float64), np.asarray(p_miss, dtype=np.float64)


def compute_rocch_eer(bonafide_scores: np.ndarray, spoof_scores: np.ndarray) -> float:
    """Compute ROCCH Equal Error Rate in [0.0, 1.0] (multiply by 100 for %)."""
    p_fa, p_miss = _pav_convex_hull(bonafide_scores, spoof_scores)
    diff = p_miss - p_fa
    for i in range(len(diff) - 1):
        d0, d1 = diff[i], diff[i + 1]
        if d0 == 0.0:
            return float(p_miss[i])
        if d0 < 0.0 <= d1:
            # Linear interpolation along the ROCCH segment where Pmiss == Pfa
            t = -d0 / max(d1 - d0, 1e-18)
            return float(p_miss[i] + t * (p_miss[i + 1] - p_miss[i]))
    # Fallback
    idx = int(np.argmin(np.abs(diff)))
    return float(0.5 * (p_miss[idx] + p_fa[idx]))


def compute_min_dcf_and_threshold(
    bonafide_scores: np.ndarray,
    spoof_scores: np.ndarray,
    *,
    p_target: float = 0.95,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
) -> tuple[float, float]:
    """Compute normalized minDCF and its optimal score threshold tau*."""
    tar = np.asarray(bonafide_scores, dtype=np.float64)
    non = np.asarray(spoof_scores, dtype=np.float64)
    if tar.size == 0 or non.size == 0:
        return 1.0, 0.0

    c_def = min(c_miss * p_target, c_fa * (1.0 - p_target))
    scores = np.concatenate([tar, non])
    labels = np.concatenate([np.ones(tar.size), np.zeros(non.size)])
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    l_sorted = labels[order]

    # For threshold just above s_sorted[i], indices <= i are rejected (spoof), > i accepted (bonafide)
    cum_tar = np.cumsum(l_sorted)
    cum_non = np.cumsum(1.0 - l_sorted)

    p_miss = np.concatenate([[0.0], cum_tar / tar.size])
    p_fa = np.concatenate([[1.0], 1.0 - cum_non / non.size])

    dcf = (c_miss * p_target * p_miss + c_fa * (1.0 - p_target) * p_fa) / c_def
    best_idx = int(np.argmin(dcf))
    min_dcf = float(dcf[best_idx])

    if best_idx == 0:
        tau = float(s_sorted[0] - 1e-6)
    elif best_idx >= len(s_sorted):
        tau = float(s_sorted[-1] + 1e-6)
    else:
        tau = float(0.5 * (s_sorted[best_idx - 1] + s_sorted[best_idx]))
    return min_dcf, tau


def compute_act_dcf(
    bonafide_scores: np.ndarray,
    spoof_scores: np.ndarray,
    threshold: float,
    *,
    p_target: float = 0.95,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
) -> tuple[float, float, float]:
    """Compute normalized actDCF, FAR, and FRR at a fixed decision threshold."""
    tar = np.asarray(bonafide_scores, dtype=np.float64)
    non = np.asarray(spoof_scores, dtype=np.float64)
    if tar.size == 0 or non.size == 0:
        return 1.0, 1.0, 1.0

    frr = float(np.mean(tar < threshold))  # P_miss
    far = float(np.mean(non >= threshold))  # P_fa
    c_def = min(c_miss * p_target, c_fa * (1.0 - p_target))
    act_dcf = (c_miss * p_target * frr + c_fa * (1.0 - p_target) * far) / c_def
    return float(act_dcf), far, frr


def fit_logistic_calibrator(
    bonafide_scores: np.ndarray,
    spoof_scores: np.ndarray,
) -> tuple[float, float]:
    """Fit prior-weighted affine LLR calibrator (a * s + b) minimizing C_llr on calibration set."""
    tar = np.asarray(bonafide_scores, dtype=np.float64)
    non = np.asarray(spoof_scores, dtype=np.float64)
    if tar.size == 0 or non.size == 0:
        return 1.0, 0.0

    def _loss(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        # Constrain slope a > 0 via soft penalty
        if a <= 0.0:
            return 1e6 + abs(a) * 1e4
        llr_t = np.clip(a * tar + b, -40.0, 40.0)
        llr_n = np.clip(a * non + b, -40.0, 40.0)
        c_t = float(np.mean(np.logaddexp(0.0, -llr_t)))
        c_n = float(np.mean(np.logaddexp(0.0, llr_n)))
        return 0.5 * (c_t + c_n) / np.log(2.0)

    res = minimize(_loss, x0=np.array([1.0, 0.0]), method="Nelder-Mead")
    a_opt, b_opt = float(res.x[0]), float(res.x[1])
    if not np.isfinite(a_opt) or a_opt <= 0.0 or not np.isfinite(b_opt):
        return 1.0, 0.0
    return a_opt, b_opt


def compute_cllr(
    bonafide_scores: np.ndarray,
    spoof_scores: np.ndarray,
    *,
    calibrator: tuple[float, float] | None = None,
) -> float:
    """Compute Log-Likelihood-Ratio Cost C_llr in bits (0 = perfect, 1 = uninformative)."""
    tar = np.asarray(bonafide_scores, dtype=np.float64)
    non = np.asarray(spoof_scores, dtype=np.float64)
    if tar.size == 0 or non.size == 0:
        return 1.0
    if calibrator is not None:
        a, b = calibrator
        tar = a * tar + b
        non = a * non + b
    tar = np.clip(tar, -40.0, 40.0)
    non = np.clip(non, -40.0, 40.0)
    c_t = float(np.mean(np.logaddexp(0.0, -tar)))
    c_n = float(np.mean(np.logaddexp(0.0, non)))
    return float(0.5 * (c_t + c_n) / np.log(2.0))


def evaluate_biometrics(
    bonafide_scores: np.ndarray,
    spoof_scores: np.ndarray,
    *,
    p_target: float = 0.95,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    fixed_threshold: float | None = None,
    calibrator: tuple[float, float] | None = None,
) -> BiometricMetrics:
    """Compute complete biometric metric suite for a (bonafide, spoof) score pair."""
    eer = compute_rocch_eer(bonafide_scores, spoof_scores)
    min_dcf, tau_opt = compute_min_dcf_and_threshold(
        bonafide_scores, spoof_scores, p_target=p_target, c_miss=c_miss, c_fa=c_fa
    )
    tau_use = tau_opt if fixed_threshold is None else fixed_threshold
    act_dcf, far, frr = compute_act_dcf(
        bonafide_scores, spoof_scores, tau_use, p_target=p_target, c_miss=c_miss, c_fa=c_fa
    )
    cllr = compute_cllr(bonafide_scores, spoof_scores, calibrator=calibrator)
    return BiometricMetrics(
        eer_pct=round(eer * 100.0, 3),
        min_dcf=round(min_dcf, 4),
        act_dcf=round(act_dcf, 4),
        far_at_tau_pct=round(far * 100.0, 3),
        frr_at_tau_pct=round(frr * 100.0, 3),
        cllr_bits=round(cllr, 4),
        n_bonafide=len(bonafide_scores),
        n_spoof=len(spoof_scores),
        tau_opt=round(tau_opt, 6),
    )


def speaker_cluster_bootstrap(
    bonafide_by_cluster: dict[str, np.ndarray],
    spoof_by_cluster: dict[str, np.ndarray],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    """Speaker-stratified cluster bootstrap returning `(point_est, ci_low, ci_high)`."""
    bon_keys = sorted(bonafide_by_cluster.keys())
    spf_keys = sorted(spoof_by_cluster.keys())
    all_bon = np.concatenate([bonafide_by_cluster[k] for k in bon_keys])
    all_spf = np.concatenate([spoof_by_cluster[k] for k in spf_keys])
    point = float(metric_fn(all_bon, all_spf))

    rng = np.random.default_rng(seed)
    bon_arrays = [bonafide_by_cluster[k] for k in bon_keys]
    spf_arrays = [spoof_by_cluster[k] for k in spf_keys]
    nb = len(bon_arrays)
    ns = len(spf_arrays)

    vals = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        b_idx = rng.integers(0, nb, size=nb)
        s_idx = rng.integers(0, ns, size=ns)
        b_sample = np.concatenate([bon_arrays[j] for j in b_idx])
        s_sample = np.concatenate([spf_arrays[j] for j in s_idx])
        vals[i] = metric_fn(b_sample, s_sample)

    alpha = (1.0 - confidence_level) / 2.0
    ci_lo = float(np.quantile(vals, alpha))
    ci_hi = float(np.quantile(vals, 1.0 - alpha))
    return point, ci_lo, ci_hi


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison adjustment to p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted
