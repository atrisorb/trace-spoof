"""Independent biometric evaluation metrics for TRACE-Spoof 2.0 (P10).

Key invariants enforced (PLAN_V2.md §3 P10):
- Tie-grouped threshold evaluation (`score >= threshold` accepted as bonafide).
- Exact proof that `actDCF(tau_opt) == minDCF` (even under arbitrary score ties).
- Missing classes (n_tar == 0 or n_non == 0) return `NaN` (undefined), never dummy 0/1.
- Separate raw-score and affine-calibrated LLR metrics: ROCCH-EER, empirical EER, ROC-AUC,
  minDCF, actDCF, FAR, FRR, Cllr, minCllr (PAV optimal), calibration loss, and prior-weighted Brier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class MetricsV2Result:
    n_bonafide: int
    n_spoof: int
    rocch_eer_pct: float
    empirical_eer_pct: float
    roc_auc: float
    min_dcf: float
    tau_opt: float
    act_dcf_at_tau_opt: float
    act_dcf: float
    far_pct: float
    frr_pct: float
    cllr_raw_bits: float
    cllr_cal_bits: float
    min_cllr_bits: float
    cal_loss_raw_bits: float
    cal_loss_cal_bits: float
    brier_raw: float
    brier_cal: float
    p_target: float
    c_miss: float
    c_fa: float


def _clean_arrays(bonafide: np.ndarray, spoof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tar = np.asarray(bonafide, dtype=np.float64).ravel()
    non = np.asarray(spoof, dtype=np.float64).ravel()
    if tar.size > 0 and not np.all(np.isfinite(tar)):
        raise ValueError("Non-finite values in bonafide scores.")
    if non.size > 0 and not np.all(np.isfinite(non)):
        raise ValueError("Non-finite values in spoof scores.")
    return tar, non


def _tie_grouped_operating_points(
    tar: np.ndarray, non: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (thresholds, p_miss, p_fa) grouped by unique score values.

    Decision rule: accept as bonafide iff `score >= threshold`.
    For unique sorted scores `u_0 < u_1 < ... < u_{K-1}`:
    - threshold = u_0  -> accept all scores >= u_0 -> p_miss = 0, p_fa = 1
    - threshold = u_k  -> reject all scores < u_k  -> p_miss = #(tar < u_k)/N_tar, p_fa = #(non >= u_k)/N_non
    - threshold = +inf -> reject all scores        -> p_miss = 1, p_fa = 0
    """
    scores = np.concatenate([tar, non])
    labels = np.concatenate([np.ones(tar.size, dtype=np.int64), np.zeros(non.size, dtype=np.int64)])

    uniq, inv = np.unique(scores, return_inverse=True)
    n_u = uniq.size
    tar_counts = np.bincount(inv, weights=labels, minlength=n_u)
    non_counts = np.bincount(inv, weights=1 - labels, minlength=n_u)

    # Number strictly below u_k
    cum_tar_below = np.concatenate([[0.0], np.cumsum(tar_counts)])
    cum_non_below = np.concatenate([[0.0], np.cumsum(non_counts)])

    p_miss = cum_tar_below / float(tar.size)
    p_fa = 1.0 - (cum_non_below / float(non.size))

    # Exact thresholds: u_0, u_1, ..., u_{K-1}, and u_{K-1} + 1.0 (above max score)
    # Note: for index k in 0..K-1, threshold=uniq[k] rejects scores < uniq[k] and accepts >= uniq[k]
    # exactly matching cum_tar_below[k] and (N_non - cum_non_below[k]).
    hi_tau = float(uniq[-1] + max(1.0, abs(uniq[-1]) * 1e-6))
    thresholds = np.concatenate([uniq, [hi_tau]])
    return thresholds, p_miss, p_fa


def compute_roc_auc_v2(bonafide: np.ndarray, spoof: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC (equivalent to Mann-Whitney U / (n_tar * n_non))."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return math.nan
    _, p_miss, p_fa = _tie_grouped_operating_points(tar, non)
    tpr = 1.0 - p_miss
    fpr = p_fa
    # Reverse so fpr increases from 0 to 1
    fpr_inc = fpr[::-1]
    tpr_inc = tpr[::-1]
    return float(np.trapezoid(tpr_inc, fpr_inc))


def compute_empirical_eer_v2(bonafide: np.ndarray, spoof: np.ndarray) -> float:
    """Tie-grouped empirical EER in [0, 1] via linear interpolation where P_miss == P_fa."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return math.nan
    _, p_miss, p_fa = _tie_grouped_operating_points(tar, non)
    diff = p_miss - p_fa
    for i in range(len(diff) - 1):
        d0, d1 = diff[i], diff[i + 1]
        if d0 == 0.0:
            return float(p_miss[i])
        if d0 < 0.0 <= d1:
            t = -d0 / max(d1 - d0, 1e-18)
            return float(p_miss[i] + t * (p_miss[i + 1] - p_miss[i]))
    idx = int(np.argmin(np.abs(diff)))
    return float(0.5 * (p_miss[idx] + p_fa[idx]))


def _pav_isotonic_blocks(tar: np.ndarray, non: np.ndarray) -> list[tuple[float, float]]:
    """Run tie-grouped Pool Adjacent Violators (PAV) returning [(sum_tar, total_count), ...].

    Ties are grouped into a single initial block BEFORE PAV merging so tied scores
    always receive identical posterior probabilities (order-invariant).
    """
    scores = np.concatenate([tar, non])
    labels = np.concatenate([np.ones(tar.size, dtype=np.float64), np.zeros(non.size, dtype=np.float64)])
    uniq, inv = np.unique(scores, return_inverse=True)
    n_u = uniq.size
    tar_counts = np.bincount(inv, weights=labels, minlength=n_u)
    tot_counts = np.bincount(inv, minlength=n_u).astype(np.float64)

    blocks: list[list[float]] = []
    for s_y, cnt in zip(tar_counts, tot_counts, strict=True):
        blocks.append([float(s_y), float(cnt)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) >= (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
    return [(b[0], b[1]) for b in blocks]


def compute_rocch_eer_v2(bonafide: np.ndarray, spoof: np.ndarray) -> float:
    """Tie-invariant ROCCH-EER in [0, 1] from PAV convex hull."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return math.nan
    blocks = _pav_isotonic_blocks(tar, non)
    p_miss = [0.0]
    p_fa = [1.0]
    cum_tar = 0.0
    cum_non = 0.0
    for s_y, cnt in blocks:
        cum_tar += s_y
        cum_non += cnt - s_y
        p_miss.append(cum_tar / float(tar.size))
        p_fa.append(1.0 - cum_non / float(non.size))
    p_miss_arr = np.asarray(p_miss, dtype=np.float64)
    p_fa_arr = np.asarray(p_fa, dtype=np.float64)
    diff = p_miss_arr - p_fa_arr
    for i in range(len(diff) - 1):
        d0, d1 = diff[i], diff[i + 1]
        if d0 == 0.0:
            return float(p_miss_arr[i])
        if d0 < 0.0 <= d1:
            t = -d0 / max(d1 - d0, 1e-18)
            return float(p_miss_arr[i] + t * (p_miss_arr[i + 1] - p_miss_arr[i]))
    idx = int(np.argmin(np.abs(diff)))
    return float(0.5 * (p_miss_arr[idx] + p_fa_arr[idx]))


def compute_min_dcf_v2(
    bonafide: np.ndarray,
    spoof: np.ndarray,
    *,
    p_target: float = 0.95,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
) -> tuple[float, float]:
    """Tie-grouped normalized minDCF and exact optimal threshold `tau_opt`.

    Guarantees `compute_act_dcf_v2(tar, non, tau_opt)[0] == min_dcf` identically.
    """
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return math.nan, math.nan
    thresholds, p_miss, p_fa = _tie_grouped_operating_points(tar, non)
    c_def = min(c_miss * p_target, c_fa * (1.0 - p_target))
    dcf = (c_miss * p_target * p_miss + c_fa * (1.0 - p_target) * p_fa) / c_def
    best_idx = int(np.argmin(dcf))
    return float(dcf[best_idx]), float(thresholds[best_idx])


def compute_act_dcf_v2(
    bonafide: np.ndarray,
    spoof: np.ndarray,
    threshold: float,
    *,
    p_target: float = 0.95,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
) -> tuple[float, float, float]:
    """Normalized actDCF, FAR, FRR at `threshold` with acceptance rule `score >= threshold`."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0 or not math.isfinite(threshold):
        return math.nan, math.nan, math.nan
    frr = float(np.mean(tar < threshold))
    far = float(np.mean(non >= threshold))
    c_def = min(c_miss * p_target, c_fa * (1.0 - p_target))
    act_dcf = (c_miss * p_target * frr + c_fa * (1.0 - p_target) * far) / c_def
    return float(act_dcf), far, frr


def compute_min_cllr_v2(bonafide: np.ndarray, spoof: np.ndarray) -> float:
    """Compute theoretical minimum C_llr (`minCllr` in bits) via PAV optimal LLR mapping."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return math.nan
    blocks = _pav_isotonic_blocks(tar, non)
    n_tar = float(tar.size)
    n_non = float(non.size)
    prior_log_odds = math.log(n_tar / n_non)

    c_tar = 0.0
    c_non = 0.0
    for s_y, cnt in blocks:
        n_t_b = s_y
        n_n_b = cnt - s_y
        if n_t_b == 0.0 or n_n_b == 0.0:
            # Pure block: optimal LLR -> +/- inf, zero cost contribution
            continue
        p_post = n_t_b / cnt
        llr_b = math.log(p_post / (1.0 - p_post)) - prior_log_odds
        c_tar += n_t_b * float(np.logaddexp(0.0, -llr_b))
        c_non += n_n_b * float(np.logaddexp(0.0, llr_b))

    return float(0.5 * (c_tar / n_tar + c_non / n_non) / math.log(2.0))


def compute_cllr_v2(
    bonafide: np.ndarray,
    spoof: np.ndarray,
    *,
    calibrator: tuple[float, float] | None = None,
) -> float:
    """Compute C_llr (in bits) on raw scores or affine-calibrated LLRs `(a * s + b)`."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return math.nan
    if calibrator is not None:
        a, b = calibrator
        tar = a * tar + b
        non = a * non + b
    tar = np.clip(tar, -50.0, 50.0)
    non = np.clip(non, -50.0, 50.0)
    c_t = float(np.mean(np.logaddexp(0.0, -tar)))
    c_n = float(np.mean(np.logaddexp(0.0, non)))
    return float(0.5 * (c_t + c_n) / math.log(2.0))


def fit_affine_calibrator_v2(bonafide: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
    """Fit prior-balanced affine logistic calibrator `(a, b)` with `a > 0` minimizing C_llr."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return math.nan, math.nan

    def _loss(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        if a <= 0.0:
            return 1e6 + abs(a) * 1e4
        lt = np.clip(a * tar + b, -50.0, 50.0)
        ln = np.clip(a * non + b, -50.0, 50.0)
        return float(0.5 * (np.mean(np.logaddexp(0.0, -lt)) + np.mean(np.logaddexp(0.0, ln))) / math.log(2.0))

    res = minimize(_loss, x0=np.array([1.0, 0.0]), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 2000})
    a_opt, b_opt = float(res.x[0]), float(res.x[1])
    if not (math.isfinite(a_opt) and a_opt > 0.0 and math.isfinite(b_opt)):
        return 1.0, 0.0
    return a_opt, b_opt


def compute_brier_v2(
    bonafide: np.ndarray,
    spoof: np.ndarray,
    *,
    p_target: float = 0.95,
    calibrator: tuple[float, float] | None = None,
) -> float:
    """Compute prior-weighted Brier score from LLR scores at declared prior `p_target`."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return math.nan
    if calibrator is not None:
        a, b = calibrator
        tar = a * tar + b
        non = a * non + b
    prior_logit = math.log(p_target / (1.0 - p_target))
    p_tar = 1.0 / (1.0 + np.exp(-np.clip(tar + prior_logit, -50.0, 50.0)))
    p_non = 1.0 / (1.0 + np.exp(-np.clip(non + prior_logit, -50.0, 50.0)))
    brier_tar = float(np.mean((1.0 - p_tar) ** 2))
    brier_non = float(np.mean(p_non**2))
    return float(p_target * brier_tar + (1.0 - p_target) * brier_non)


def evaluate_metrics_v2(
    bonafide: np.ndarray,
    spoof: np.ndarray,
    *,
    p_target: float = 0.95,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    fixed_threshold: float | None = None,
    calibrator: tuple[float, float] | None = None,
) -> MetricsV2Result:
    """Compute full independent biometric metric suite with NaN handling for missing classes."""
    tar, non = _clean_arrays(bonafide, spoof)
    if tar.size == 0 or non.size == 0:
        return MetricsV2Result(
            n_bonafide=int(tar.size),
            n_spoof=int(non.size),
            rocch_eer_pct=math.nan,
            empirical_eer_pct=math.nan,
            roc_auc=math.nan,
            min_dcf=math.nan,
            tau_opt=math.nan,
            act_dcf_at_tau_opt=math.nan,
            act_dcf=math.nan,
            far_pct=math.nan,
            frr_pct=math.nan,
            cllr_raw_bits=math.nan,
            cllr_cal_bits=math.nan,
            min_cllr_bits=math.nan,
            cal_loss_raw_bits=math.nan,
            cal_loss_cal_bits=math.nan,
            brier_raw=math.nan,
            brier_cal=math.nan,
            p_target=p_target,
            c_miss=c_miss,
            c_fa=c_fa,
        )

    rocch_eer = compute_rocch_eer_v2(tar, non)
    emp_eer = compute_empirical_eer_v2(tar, non)
    auc = compute_roc_auc_v2(tar, non)
    min_dcf, tau_opt = compute_min_dcf_v2(tar, non, p_target=p_target, c_miss=c_miss, c_fa=c_fa)
    act_at_opt, _, _ = compute_act_dcf_v2(tar, non, tau_opt, p_target=p_target, c_miss=c_miss, c_fa=c_fa)

    tau_use = tau_opt if fixed_threshold is None else fixed_threshold
    act_dcf, far, frr = compute_act_dcf_v2(tar, non, tau_use, p_target=p_target, c_miss=c_miss, c_fa=c_fa)

    cllr_raw = compute_cllr_v2(tar, non, calibrator=None)
    min_cllr = compute_min_cllr_v2(tar, non)
    if calibrator is not None:
        cllr_cal = compute_cllr_v2(tar, non, calibrator=calibrator)
        brier_cal = compute_brier_v2(tar, non, p_target=p_target, calibrator=calibrator)
    else:
        cllr_cal = math.nan
        brier_cal = math.nan
    brier_raw = compute_brier_v2(tar, non, p_target=p_target, calibrator=None)

    return MetricsV2Result(
        n_bonafide=int(tar.size),
        n_spoof=int(non.size),
        rocch_eer_pct=rocch_eer * 100.0,
        empirical_eer_pct=emp_eer * 100.0,
        roc_auc=auc,
        min_dcf=min_dcf,
        tau_opt=tau_opt,
        act_dcf_at_tau_opt=act_at_opt,
        act_dcf=act_dcf,
        far_pct=far * 100.0,
        frr_pct=frr * 100.0,
        cllr_raw_bits=cllr_raw,
        cllr_cal_bits=cllr_cal,
        min_cllr_bits=min_cllr,
        cal_loss_raw_bits=max(0.0, cllr_raw - min_cllr),
        cal_loss_cal_bits=max(0.0, cllr_cal - min_cllr) if math.isfinite(cllr_cal) else math.nan,
        brier_raw=brier_raw,
        brier_cal=brier_cal,
        p_target=p_target,
        c_miss=c_miss,
        c_fa=c_fa,
    )
