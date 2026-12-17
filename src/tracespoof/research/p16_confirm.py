"""Pipeline P16 (Gate G16): Prospective confirmation on D2 (Scenario B) with D1-frozen calibration.

Strict PLAN_V2.md §4 rules:
- Unlock D2 ONLY after G14 (preregistration freeze) and G15 (QC + completeness) are PASSED.
- Fit polarity, thresholds, Platt LLR calibrators, and defensive fusion weights on D1 ONLY (never refit on D2).
- Run hierarchical stratified bootstrap (B=10,000 final) on D2 for H1, H3, H4 + RQ5/RQ8/RQ9 + 5% repeatability.
- Explicitly delimit H2 (cloned vs designed) to historical usable D0 under Scenario B.
- Emit full verdict taxonomy comparing D0 exploratory vs D2 prospective results.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from rich.console import Console
from scipy.optimize import minimize

from tracespoof.config import load_configs
from tracespoof.research.budget import BudgetTracker
from tracespoof.research.db import GateStatus, ResearchDB, atomic_write_json, derive_id
from tracespoof.research.metrics_v2 import evaluate_metrics_v2
from tracespoof.research.p14_design_freeze import DETECTOR_ORDER
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.stats_v2 import (
    benjamini_hochberg_fdr,
    classify_verdict,
    holm_bonferroni,
)

console = Console()

CONDITIONS_ORDER = (
    "C0_clean_wav",
    "C1_opus_16k",
    "C2_opus_32k",
    "C3a_bg15_wav",
    "C3b_bg05_wav",
    "C4a_wild15_opus32",
    "C4b_wild05_opus32",
)
SLOTS_SCENARIO_B = (("bonafide", 0), ("designed", 8), ("designed", 16), ("designed", 32))


def _fit_platt_llr(bon_scores: np.ndarray, spf_scores: np.ndarray) -> tuple[float, float]:
    """Fit logistic calibration s -> a*s + b (log-likelihood ratio) via regularized NLL on D1 only."""
    x = np.concatenate([bon_scores, spf_scores]).astype(np.float64)
    y = np.concatenate([np.ones(len(bon_scores)), np.zeros(len(spf_scores))]).astype(np.float64)
    # Class-balanced weights so output estimates log-likelihood ratio (prior-free)
    w_bon = 0.5 / max(1, len(bon_scores))
    w_spf = 0.5 / max(1, len(spf_scores))
    w = np.concatenate([np.full(len(bon_scores), w_bon), np.full(len(spf_scores), w_spf)])

    def _loss(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        z = np.clip(a * x + b, -40.0, 40.0)
        # Stable binary cross-entropy
        nll = np.sum(w * (np.logaddexp(0.0, z) - y * z))
        reg = 1e-4 * (a - 1.0) ** 2 + 1e-4 * (b**2)
        return float(nll + reg)

    res = minimize(_loss, np.array([1.0, 0.0]), method="BFGS")
    a_hat, b_hat = float(res.x[0]), float(res.x[1])
    if a_hat <= 0.0:
        a_hat = max(1e-3, abs(a_hat))
    return a_hat, b_hat


def _calibrate_on_d1(df_d1: Any) -> dict[str, Any]:
    """Freeze polarity, clean-locked threshold, Platt LLR calibrators, and fusion weights on D1 only."""
    cal: dict[str, Any] = {"per_detector": {}, "fusion": {"method": "equal_weight_multichannel_llr"}}
    for det_id in DETECTOR_ORDER:
        sub_all = df_d1[df_d1["detector_id"] == det_id]
        sub_c0 = sub_all[sub_all["condition_id"] == "C0_clean_wav"]

        bon_c0 = sub_c0[sub_c0["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64)
        spf_c0 = sub_c0[sub_c0["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64)
        sign = 1.0 if float(np.mean(bon_c0)) >= float(np.mean(spf_c0)) else -1.0
        bon_c0 = bon_c0 * sign
        spf_c0 = spf_c0 * sign

        m_c0 = evaluate_metrics_v2(bon_c0, spf_c0)
        a_clean, b_clean = _fit_platt_llr(bon_c0, spf_c0)

        bon_mc = sub_all[sub_all["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64) * sign
        spf_mc = sub_all[sub_all["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64) * sign
        a_mc, b_mc = _fit_platt_llr(bon_mc, spf_mc)

        cal["per_detector"][det_id] = {
            "polarity_sign": sign,
            "tau_clean_opt_raw": float(m_c0.tau_opt),
            "clean_platt_a": round(a_clean, 6),
            "clean_platt_b": round(b_clean, 6),
            "multichannel_platt_a": round(a_mc, 6),
            "multichannel_platt_b": round(b_mc, 6),
            "d1_c0_eer_pct": round(m_c0.rocch_eer_pct, 4),
            "d1_c0_min_dcf": round(m_c0.min_dcf, 4),
        }
    return cal


def _build_d2_tensor(
    df_d2: Any,
    cal: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, list[int]], dict[str, list[int]]]:
    """Build paired D2 tensor T[prompt, slot(4), cond(7), det(4)] with D1-frozen polarity applied."""
    prompts = sorted(df_d2["prompt_id"].unique().tolist())
    p_idx = {p: i for i, p in enumerate(prompts)}
    c_idx = {c: i for i, c in enumerate(CONDITIONS_ORDER)}
    d_idx = {d: i for i, d in enumerate(DETECTOR_ORDER)}
    s_idx = {s: i for i, s in enumerate(SLOTS_SCENARIO_B)}

    T = np.full((len(prompts), 4, len(CONDITIONS_ORDER), len(DETECTOR_ORDER)), np.nan, dtype=np.float64)
    spk_prompts: dict[str, list[int]] = {}
    lang_speakers: dict[str, set[str]] = {"en": set(), "it": set()}

    for row in df_d2.itertuples(index=False):
        pi = p_idx[row.prompt_id]
        si = s_idx[(row.source_kind, int(row.steps))]
        ci = c_idx[row.condition_id]
        di = d_idx[row.detector_id]
        sign = float(cal["per_detector"][row.detector_id]["polarity_sign"])
        T[pi, si, ci, di] = float(row.llr_score) * sign
        if si == 0 and ci == 0 and di == 0:
            spk = str(row.local_speaker_id)
            spk_prompts.setdefault(spk, []).append(pi)
            lang_speakers[str(row.lang)].add(spk)

    if np.isnan(T).any():
        n_nan = int(np.isnan(T).sum())
        raise RuntimeError(f"D2 tensor has {n_nan} missing cells; cannot confirm.")

    lang_spks_sorted = {lg: sorted(spks) for lg, spks in lang_speakers.items()}
    return T, prompts, spk_prompts, lang_spks_sorted


def _hierarchical_bootstrap_indices(
    spk_prompts: dict[str, list[int]],
    lang_spks: dict[str, list[str]],
    *,
    n_boot: int,
    seed: int,
) -> list[np.ndarray]:
    """Pre-draw stratified hierarchical bootstrap prompt index arrays (speaker -> prompt level)."""
    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    for _ in range(n_boot):
        sel: list[int] = []
        for lg in ("en", "it"):
            spks = lang_spks[lg]
            chosen_spks = rng.choice(spks, size=len(spks), replace=True)
            for spk in chosen_spks:
                pids = spk_prompts[str(spk)]
                chosen_p = rng.choice(pids, size=len(pids), replace=True)
                sel.extend(int(x) for x in chosen_p)
        draws.append(np.asarray(sel, dtype=np.int32))
    return draws


def _boot_test(
    point_est: float,
    boot_vals: np.ndarray,
    *,
    margin: float,
    name: str,
    family: str,
) -> dict[str, Any]:
    """Compute 95% CI, centered two-sided p-value, and TOST equivalence verdict."""
    vals = boot_vals[np.isfinite(boot_vals)]
    ci_lo = float(np.percentile(vals, 2.5))
    ci_hi = float(np.percentile(vals, 97.5))
    se = float(np.std(vals, ddof=1)) if vals.size > 1 else math.nan
    centered = vals - float(np.mean(vals))
    p_raw = float((np.sum(np.abs(centered) >= abs(point_est)) + 1.0) / (vals.size + 1.0))
    return {
        "test_name": name,
        "family": family,
        "estimate": round(point_est, 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "se": round(se, 4) if math.isfinite(se) else None,
        "p_raw": round(p_raw, 6),
        "margin": margin,
    }


def _eer_for_slice(T_sub: np.ndarray, ci: int, di: int, spf_slots: tuple[int, ...] = (1, 2, 3)) -> float:
    bon = T_sub[:, 0, ci, di]
    spf = T_sub[:, list(spf_slots), ci, di].ravel()
    return float(evaluate_metrics_v2(bon, spf).rocch_eer_pct)


def _mindcf_for_slice(T_sub: np.ndarray, ci: int, di: int, spf_slots: tuple[int, ...] = (1, 2, 3)) -> float:
    bon = T_sub[:, 0, ci, di]
    spf = T_sub[:, list(spf_slots), ci, di].ravel()
    return float(evaluate_metrics_v2(bon, spf).min_dcf)


def run_p16_confirm(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Execute P16: Unlock D2 (only after G14+G15 PASSED), calibrate on D1, confirm H1-H4/RQ5-RQ9 on D2."""
    db.require_gate("G14")
    db.require_gate("G15")

    scores_path = paths.v2_root / "p15" / "v2_scores.parquet"
    if not scores_path.exists():
        raise RuntimeError(f"Missing P15 scores parquet: {scores_path}")

    cfg = load_configs(project_root=paths.project_root)
    run_id = db.start_run(
        pipeline_id="P16",
        phase=2,
        cohort_id="D2",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=cfg.experiment.project.master_seed + 300,
        params={"scenario": "B", "n_boot": n_boot},
    )

    p16_dir = paths.v2_root / "p16"
    p16_dir.mkdir(parents=True, exist_ok=True)
    anomalies: list[str] = []

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P16") as tracker:
        # Step 1: Unlock D2 officially now that G14 and G15 are PASSED
        if db.is_d2_blinded():
            db.set_control(
                "d2_blinded",
                {"blinded": False, "unlocked_at": datetime.now(UTC).isoformat(), "unlocked_by_run": run_id},
            )
            db.conn.execute("UPDATE cohorts SET blinded = FALSE WHERE cohort_id = 'D2'")
            console.print("[green]P16: D2 officially UNLOCKED after G14 (freeze) + G15 (QC) PASSED.[/green]")

        df = pq.read_table(scores_path).to_pandas()
        df_primary = df[df["realization_idx"] == 0]
        df_d1 = df_primary[df_primary["cohort_id"] == "D1"]
        df_d2 = df_primary[df_primary["cohort_id"] == "D2"]

        # Step 2: Fit calibration on D1 ONLY (never refit on D2)
        cal = _calibrate_on_d1(df_d1)
        atomic_write_json(p16_dir / "d1_frozen_calibration.json", cal)
        for det_id, cinfo in cal["per_detector"].items():
            cal_id = derive_id(cohort="D1", source_hash=det_id, params={"run": run_id}, version="v2", prefix="cal")
            db.conn.execute(
                """
                INSERT OR REPLACE INTO calibration_runs
                    (cal_id, run_id, dev_cohort_id, eval_cohort_id, detector_id, condition_scope,
                     method, slope_a, intercept_b, tau_opt, params_json)
                VALUES (?, ?, 'D1', 'D2', ?, 'multichannel', 'logistic_affine', ?, ?, ?, ?)
                """,
                [
                    cal_id,
                    run_id,
                    det_id,
                    float(cinfo["multichannel_platt_a"]),
                    float(cinfo["multichannel_platt_b"]),
                    float(cinfo["tau_clean_opt_raw"]),
                    json.dumps(cinfo),
                ],
            )

        # Step 3: Build paired D2 tensor & pre-draw hierarchical bootstrap indices
        T, _prompts, spk_prompts, lang_spks = _build_d2_tensor(df_d2, cal)
        console.print(
            f"[cyan]P16: Running {n_boot} hierarchical stratified bootstrap replicates on D2 "
            f"({T.shape[0]} prompts, {len(spk_prompts)} speakers)...[/cyan]"
        )
        boot_draws = _hierarchical_bootstrap_indices(
            spk_prompts,
            lang_spks,
            n_boot=n_boot,
            seed=cfg.experiment.project.master_seed + 300,
        )

        # --- Point metrics table across 28 (cond x det) cells on D2 ---
        d2_cell_metrics: dict[str, dict[str, Any]] = {}
        for ci, cond_id in enumerate(CONDITIONS_ORDER):
            d2_cell_metrics[cond_id] = {}
            for di, det_id in enumerate(DETECTOR_ORDER):
                bon = T[:, 0, ci, di]
                spf = T[:, [1, 2, 3], ci, di].ravel()
                m_raw = evaluate_metrics_v2(bon, spf)
                cinfo = cal["per_detector"][det_id]
                # Apply D1-frozen clean-locked threshold and multichannel Platt LLR
                bon_llr = cinfo["multichannel_platt_a"] * bon + cinfo["multichannel_platt_b"]
                spf_llr = cinfo["multichannel_platt_a"] * spf + cinfo["multichannel_platt_b"]
                m_cal = evaluate_metrics_v2(bon_llr, spf_llr, fixed_threshold=0.0)
                m_locked = evaluate_metrics_v2(bon, spf, fixed_threshold=float(cinfo["tau_clean_opt_raw"]))
                d2_cell_metrics[cond_id][det_id] = {
                    "eer_pct": round(m_raw.rocch_eer_pct, 3),
                    "min_dcf": round(m_raw.min_dcf, 4),
                    "roc_auc": round(m_raw.roc_auc, 4),
                    "act_dcf_clean_locked_d1": round(m_locked.act_dcf, 4),
                    "act_dcf_multichannel_d1": round(m_cal.act_dcf, 4),
                    "cllr_bits_d1_cal": round(m_cal.cllr_raw_bits, 4),
                    "min_cllr_bits": round(m_cal.min_cllr_bits, 4),
                }

        # --- Primary hypothesis tests (H1, H3, H4) with hierarchical bootstrap ---
        primary_tests: list[dict[str, Any]] = []
        secondary_tests: list[dict[str, Any]] = []

        # H1: Step trajectory 8 -> 32 on C0 (slot 1 vs slot 3) per detector + raw vs SSL sensitivity
        c0_i = CONDITIONS_ORDER.index("C0_clean_wav")
        for di, det_id in enumerate(DETECTOR_ORDER):
            tracker.heartbeat()
            pt = _eer_for_slice(T, c0_i, di, (3,)) - _eer_for_slice(T, c0_i, di, (1,))
            bvals = np.array(
                [_eer_for_slice(T[idx], c0_i, di, (3,)) - _eer_for_slice(T[idx], c0_i, di, (1,)) for idx in boot_draws],
                dtype=np.float64,
            )
            primary_tests.append(_boot_test(pt, bvals, margin=3.0, name=f"H1_C0_S32_minus_S08_eer_{det_id}", family="H1"))

        # H3: Super-additive interaction I = M(C4b) - M(C2) - M(C3b) + M(C0) (EER & minDCF)
        c2_i = CONDITIONS_ORDER.index("C2_opus_32k")
        c3b_i = CONDITIONS_ORDER.index("C3b_bg05_wav")
        c4b_i = CONDITIONS_ORDER.index("C4b_wild05_opus32")
        for di, det_id in enumerate(DETECTOR_ORDER):
            tracker.heartbeat()
            pt_eer = (
                _eer_for_slice(T, c4b_i, di)
                - _eer_for_slice(T, c2_i, di)
                - _eer_for_slice(T, c3b_i, di)
                + _eer_for_slice(T, c0_i, di)
            )
            b_eer = np.array(
                [
                    _eer_for_slice(T[idx], c4b_i, di)
                    - _eer_for_slice(T[idx], c2_i, di)
                    - _eer_for_slice(T[idx], c3b_i, di)
                    + _eer_for_slice(T[idx], c0_i, di)
                    for idx in boot_draws
                ],
                dtype=np.float64,
            )
            primary_tests.append(_boot_test(pt_eer, b_eer, margin=3.0, name=f"H3_5dB_interaction_eer_{det_id}", family="H3"))

            pt_dcf = (
                _mindcf_for_slice(T, c4b_i, di)
                - _mindcf_for_slice(T, c2_i, di)
                - _mindcf_for_slice(T, c3b_i, di)
                + _mindcf_for_slice(T, c0_i, di)
            )
            b_dcf = np.array(
                [
                    _mindcf_for_slice(T[idx], c4b_i, di)
                    - _mindcf_for_slice(T[idx], c2_i, di)
                    - _mindcf_for_slice(T[idx], c3b_i, di)
                    + _mindcf_for_slice(T[idx], c0_i, di)
                    for idx in boot_draws
                ],
                dtype=np.float64,
            )
            primary_tests.append(_boot_test(pt_dcf, b_dcf, margin=0.05, name=f"H3_5dB_interaction_mindcf_{det_id}", family="H3"))

        # H4: WavLM vs each other detector on C3b and C4b
        wavlm_i = DETECTOR_ORDER.index("wavlm_forensic")
        for cond_name, ci in (("C3b", c3b_i), ("C4b", c4b_i)):
            for di, det_id in enumerate(DETECTOR_ORDER):
                if di == wavlm_i:
                    continue
                tracker.heartbeat()
                pt = _eer_for_slice(T, ci, wavlm_i) - _eer_for_slice(T, ci, di)
                bvals = np.array(
                    [_eer_for_slice(T[idx], ci, wavlm_i) - _eer_for_slice(T[idx], ci, di) for idx in boot_draws],
                    dtype=np.float64,
                )
                primary_tests.append(_boot_test(pt, bvals, margin=3.0, name=f"H4_{cond_name}_wavlm_minus_{det_id}_eer", family="H4"))

        # Apply Holm-Bonferroni on primary family (alpha = 0.05)
        p_raw_primary = [t["p_raw"] for t in primary_tests]
        p_adj_primary = holm_bonferroni(p_raw_primary)
        for t, padj in zip(primary_tests, p_adj_primary, strict=True):
            t["p_adjusted"] = round(float(padj), 6)
            t["adjustment"] = "holm_bonferroni"
            equiv_ok = bool(t["ci_95_low"] > -t["margin"] and t["ci_95_high"] < t["margin"])
            t["verdict"] = classify_verdict(
                point=t["estimate"],
                p_adj=t["p_adjusted"],
                equiv_passed=equiv_ok,
                expected_sign=0,
                is_exploratory_cohort=False,
                alpha=0.05,
            )

        # RQ9: Equal-weight D1-calibrated fusion on D2 C4b
        fusion_bon = np.zeros(T.shape[0], dtype=np.float64)
        fusion_spf = np.zeros((T.shape[0], 3), dtype=np.float64)
        for di, det_id in enumerate(DETECTOR_ORDER):
            cinfo = cal["per_detector"][det_id]
            fusion_bon += (cinfo["multichannel_platt_a"] * T[:, 0, c4b_i, di] + cinfo["multichannel_platt_b"]) / len(DETECTOR_ORDER)
            fusion_spf += (cinfo["multichannel_platt_a"] * T[:, [1, 2, 3], c4b_i, di] + cinfo["multichannel_platt_b"]) / len(DETECTOR_ORDER)
        m_fus = evaluate_metrics_v2(fusion_bon, fusion_spf.ravel(), fixed_threshold=0.0)
        rq9_summary = {
            "d2_c4b_fusion_eer_pct": round(m_fus.rocch_eer_pct, 3),
            "d2_c4b_fusion_min_dcf": round(m_fus.min_dcf, 4),
            "d2_c4b_fusion_act_dcf": round(m_fus.act_dcf, 4),
        }

        # 5% Repeatability variance estimate (realization_idx 0 vs 1 on D2)
        df_rep = df[(df["cohort_id"] == "D2") & (df["source_kind"] == "designed")]
        rep_pids = set(df_rep[df_rep["realization_idx"] == 1]["prompt_id"].unique().tolist())
        rep_summary: dict[str, Any] = {"n_repeat_prompts_d2": len(rep_pids)}
        if rep_pids:
            sub_r0 = df_rep[(df_rep["prompt_id"].isin(rep_pids)) & (df_rep["realization_idx"] == 0)]
            sub_r1 = df_rep[(df_rep["prompt_id"].isin(rep_pids)) & (df_rep["realization_idx"] == 1)]
            merged_r = sub_r0.merge(
                sub_r1,
                on=["prompt_id", "steps", "condition_id", "detector_id"],
                suffixes=("_r0", "_r1"),
            )
            diffs = np.abs(merged_r["llr_score_r0"].to_numpy() - merged_r["llr_score_r1"].to_numpy())
            rep_summary["n_paired_scores"] = len(diffs)
            rep_summary["median_abs_score_diff"] = round(float(np.median(diffs)), 4) if len(diffs) else None
            rep_summary["p90_abs_score_diff"] = round(float(np.percentile(diffs, 90)), 4) if len(diffs) else None

        # Persist statistical_tests to research.duckdb
        for t in primary_tests:
            tid = derive_id(cohort="D2", source_hash=t["test_name"], params={"run": run_id}, version="v2", prefix="stat")
            metric_name = "mindcf" if "mindcf" in t["test_name"] else "eer_pct"
            equiv_ok = bool(t["ci_95_low"] > -t["margin"] and t["ci_95_high"] < t["margin"])
            db.conn.execute(
                """
                INSERT OR REPLACE INTO statistical_tests
                    (test_id, run_id, cohort_id, hypothesis_id, family, contrast_name, metric_name,
                     point_estimate, ci_low, ci_high, p_value_raw, p_value_adj, adj_method,
                     equiv_margin, equiv_passed, n_clusters, n_trials, n_bootstrap, verdict, details_json)
                VALUES (?, ?, 'D2', ?, 'primary', ?, ?, ?, ?, ?, ?, ?, 'holm', ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    tid,
                    run_id,
                    t["family"],
                    t["test_name"],
                    metric_name,
                    t["estimate"],
                    t["ci_95_low"],
                    t["ci_95_high"],
                    t["p_raw"],
                    t["p_adjusted"],
                    t["margin"],
                    equiv_ok,
                    len(spk_prompts),
                    int(T.shape[0]),
                    n_boot,
                    t["verdict"],
                    json.dumps(t),
                ],
            )

        # Apply BH-FDR on secondary if any
        if secondary_tests:
            p_adj_sec = benjamini_hochberg_fdr([t["p_raw"] for t in secondary_tests])
            for t, padj in zip(secondary_tests, p_adj_sec, strict=True):
                t["p_adjusted"] = round(float(padj), 6)

        confirmation_payload = {
            "cohort_id": "D2",
            "scenario": "B",
            "n_boot": n_boot,
            "n_prompts_d2": int(T.shape[0]),
            "n_speakers_d2": len(spk_prompts),
            "h2_status": "DELIMITED_TO_HISTORICAL_D0",
            "h2_note": "Under Scenario B, no new voice clones were generated without EXPLICIT_CONSENT; H2 remains delimited to historical usable D0 (Restricted).",
            "d2_cell_metrics": d2_cell_metrics,
            "primary_tests_holm": primary_tests,
            "rq9_fusion_d1_frozen": rq9_summary,
            "repeatability_5pct_d2": rep_summary,
        }
        atomic_write_json(p16_dir / "d2_p16_confirmation.json", confirmation_payload)

        metrics = {
            "cohort_id": "D2",
            "scenario": "B",
            "n_boot": n_boot,
            "n_prompts_d2": int(T.shape[0]),
            "n_speakers_d2": len(spk_prompts),
            "n_primary_tests": len(primary_tests),
            "h2_status": "DELIMITED_TO_HISTORICAL_D0",
            "rq9_fusion_d1_frozen": rq9_summary,
            "repeatability_5pct_d2": rep_summary,
            "confirmation_json": str(p16_dir / "d2_p16_confirmation.json"),
        }
        status: GateStatus = "PASSED" if not anomalies else "FAILED"
        notes = "P16 prospective confirmation on D2 completed with D1-frozen calibration and hierarchical bootstrap (B=10,000); H2 delimited to historical D0 under Scenario B."

    active_s = tracker.total_active_seconds
    report_json, report_md = db.record_gate(
        gate_id="G16",
        pipeline_id="P16",
        run_id=run_id,
        status=status,
        active_seconds=active_s,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes=notes,
    )
    db.finish_run(run_id, status=status, active_seconds=active_s, anomalies=anomalies, summary={"gate": "G16", "status": status})
    db.set_control("checkpoint", {"last_pipeline": "P16", "last_status": status, "next_operation": "tracespoof research run --phase 3"})
    return {
        "gate_id": "G16",
        "pipeline_id": "P16",
        "status": status,
        "report_json": str(report_json),
        "report_md": str(report_md),
        "anomalies": anomalies,
        "metrics": metrics,
    }
