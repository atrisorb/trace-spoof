"""Hierarchical stratified bootstrap, Holm/FDR adjustments, and equivalence tests (P11)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Preregistered initial minimum meaningful effect margins (PLAN_V2.md §3 P11)
DEFAULT_MARGINS: dict[str, float] = {
    "eer_pp": 3.0,
    "far_pp": 5.0,
    "frr_pp": 5.0,
    "dcf": 0.05,
    "cllr_bits": 0.05,
    "cosine": 0.03,
    "auc": 0.03,
}


@dataclass(frozen=True)
class BootstrapTestResult:
    point: float
    ci_low: float
    ci_high: float
    se: float
    p_value_raw: float
    equiv_margin: float | None
    equiv_passed: bool | None
    n_bootstrap: int


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (math.isnan(x[1]), x[1]))
    adj = [math.nan] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if math.isnan(p):
            adj[orig_idx] = math.nan
            continue
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def benjamini_hochberg_fdr(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return []
    valid = [(i, p) for i, p in enumerate(p_values) if not math.isnan(p)]
    adj = [math.nan] * m
    k = len(valid)
    if k == 0:
        return adj
    valid.sort(key=lambda x: x[1])
    running_min = 1.0
    for rank_rev in range(k - 1, -1, -1):
        orig_idx, p = valid[rank_rev]
        q = min(running_min, p * k / float(rank_rev + 1))
        running_min = q
        adj[orig_idx] = q
    return adj


def summarize_bootstrap_distribution(
    point: float,
    boot_vals: np.ndarray,
    *,
    confidence_level: float = 0.95,
    equiv_margin: float | None = None,
) -> BootstrapTestResult:
    """Compute percentile CI, centered-null two-sided p-value, and TOST/CI equivalence."""
    arr = np.asarray(boot_vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    b = int(arr.size)
    if b == 0 or not math.isfinite(point):
        return BootstrapTestResult(
            point=math.nan,
            ci_low=math.nan,
            ci_high=math.nan,
            se=math.nan,
            p_value_raw=math.nan,
            equiv_margin=equiv_margin,
            equiv_passed=None,
            n_bootstrap=b,
        )

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(arr, 100.0 * alpha / 2.0))
    ci_high = float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0)))
    se = float(np.std(arr, ddof=1)) if b > 1 else 0.0

    # Centered-null bootstrap two-sided p-value: H0: theta = 0
    # Shift bootstrap distribution to be centered at 0: T0* = T* - T_obs
    centered = arr - point
    p_raw = float((1 + np.sum(np.abs(centered) >= abs(point))) / float(b + 1))

    # 90% CI equivalence check (equivalent to two one-sided tests at alpha=0.05)
    equiv_passed: bool | None = None
    if equiv_margin is not None and math.isfinite(equiv_margin):
        ci90_lo = float(np.percentile(arr, 5.0))
        ci90_hi = float(np.percentile(arr, 95.0))
        equiv_passed = bool((ci90_lo > -equiv_margin) and (ci90_hi < equiv_margin))

    return BootstrapTestResult(
        point=float(point),
        ci_low=ci_low,
        ci_high=ci_high,
        se=se,
        p_value_raw=p_raw,
        equiv_margin=equiv_margin,
        equiv_passed=equiv_passed,
        n_bootstrap=b,
    )


def classify_verdict(
    *,
    point: float,
    p_adj: float,
    equiv_passed: bool | None,
    expected_sign: int = 0,
    is_exploratory_cohort: bool = True,
    alpha: float = 0.05,
) -> str:
    """Classify a statistical test into PLAN_V2.md §1 taxonomy.

    Taxonomy: CONFIRMED | CONTRARY | EQUIVALENT | INCONCLUSIVE | EXPLORATORY | UNIDENTIFIABLE | UNVERIFIED.
    """
    if not math.isfinite(point) or not math.isfinite(p_adj):
        return "UNIDENTIFIABLE"
    if is_exploratory_cohort:
        # On D0, never claim prospective confirmation; flag exploratory direction or equivalence
        if equiv_passed is True and p_adj >= alpha:
            return "EQUIVALENT"
        return "EXPLORATORY"
    if p_adj < alpha:
        if expected_sign != 0 and (point * expected_sign < 0):
            return "CONTRARY"
        return "CONFIRMED"
    if equiv_passed is True:
        return "EQUIVALENT"
    return "INCONCLUSIVE"


def generate_hierarchical_bootstrap_indices(
    speaker_strata: list[tuple[str, str]],
    prompts_per_speaker: list[int],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261211,
    resample_level2: bool = True,
) -> list[np.ndarray]:
    """Generate `n_bootstrap` arrays of resampled prompt indices preserving speaker-stratum & prompt pairing.

    - Level 1: resample speakers within each `(lang, gender)` stratum with replacement.
    - Level 2: within each sampled speaker, resample its prompts with replacement (if `resample_level2=True`).
    Every sampled prompt index brings along all its matched masters/conditions/detectors intact!
    """
    rng = np.random.default_rng(seed)
    n_spk = len(speaker_strata)
    # Build prompt offsets for each speaker
    offsets = np.zeros(n_spk + 1, dtype=np.int64)
    for i, cnt in enumerate(prompts_per_speaker):
        offsets[i + 1] = offsets[i] + cnt

    strata_map: dict[tuple[str, str], list[int]] = {}
    for idx, st in enumerate(speaker_strata):
        strata_map.setdefault(st, []).append(idx)
    strata_groups = [np.asarray(v, dtype=np.int64) for _, v in sorted(strata_map.items())]

    boot_prompt_indices: list[np.ndarray] = []
    for _ in range(n_bootstrap):
        chosen_spks = np.concatenate(
            [rng.choice(grp, size=grp.size, replace=True) for grp in strata_groups]
        )
        if resample_level2:
            parts = [
                rng.integers(offsets[s], offsets[s + 1], size=prompts_per_speaker[s], dtype=np.int64)
                for s in chosen_spks
            ]
        else:
            parts = [
                np.arange(offsets[s], offsets[s + 1], dtype=np.int64)
                for s in chosen_spks
            ]
        boot_prompt_indices.append(np.concatenate(parts))
    return boot_prompt_indices
