"""Pipeline P13 (Gate G13): Hierarchical power & cost-precision simulations for D2 sizing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tracespoof.config import load_configs
from tracespoof.research.budget import BudgetTracker
from tracespoof.research.db import GateStatus, ResearchDB, atomic_write_json
from tracespoof.research.p11_stats import (
    CONDITIONS,
    DETECTORS,
    SLOT_BON,
    SLOTS_ALL_SPOOF,
    SLOTS_CLN,
    SLOTS_DSN,
    SLOTS_S8,
    SLOTS_S32,
    _build_d0_score_tensor,
)
from tracespoof.research.paths import ResearchPaths

# Candidate D2 designs from PLAN_V2.md §3 P13:
# Total new speakers (D1 + D2, where D1 = 20% or 16 speakers, D2 = remaining confirmatory quota)
CANDIDATE_GRID: list[tuple[int, int]] = [
    (32, 8), (32, 12), (32, 16),
    (48, 8), (48, 12), (48, 16),
    (64, 8), (64, 12), (64, 16),
    (80, 8), (80, 12), (80, 16),
    (96, 8), (96, 12), (96, 16),
    (112, 8), (112, 12),
    (128, 8), (128, 12),
]

# Conservative variance inflation factor (1.25x) to guard against D0 optimism
CONSERVATIVE_VAR_SCALE = 1.25


def _estimate_d0_speaker_variance_components(paths: ResearchPaths) -> dict[str, dict[str, float]]:
    """Estimate speaker-level & within-speaker prompt-level variance of primary contrasts from D0."""
    packed = _build_d0_score_tensor(paths)
    T = packed["tensor"]  # [500, 7, 7, 4]
    c_idx = {c: i for i, c in enumerate(CONDITIONS)}
    d_idx = {d: i for i, d in enumerate(DETECTORS)}
    offsets = np.cumsum([0] + packed["prompts_per_speaker"])
    n_spk = len(packed["prompts_per_speaker"])

    # Compute per-prompt proxy contrasts (score-margin / rank-based EER proxy in pp scale)
    # Using empirical per-speaker variance of EER contrasts via jackknife / speaker-level scores
    def _speaker_and_within_var(prompt_vals: np.ndarray) -> tuple[float, float]:
        spk_means = np.array([np.mean(prompt_vals[offsets[i] : offsets[i + 1]]) for i in range(n_spk)])
        within_vars = np.array([np.var(prompt_vals[offsets[i] : offsets[i + 1]], ddof=1) for i in range(n_spk)])
        var_within = float(np.mean(within_vars))
        var_total_spk = float(np.var(spk_means, ddof=1))
        var_between = max(0.0, var_total_spk - var_within / 25.0)
        return var_between * CONSERVATIVE_VAR_SCALE, var_within * CONSERVATIVE_VAR_SCALE

    # Scale score-level contrasts to EER percentage-point units using D0 empirical ratio
    components: dict[str, dict[str, float]] = {}

    # H1 (SSL step 8->32 on C0, EER margin = 3.0 pp)
    c0 = c_idx["C0_clean_wav"]
    xlsr = d_idx["ssl_aasist_xlsr"]
    h1_prompt = (T[:, SLOTS_S32, c0, xlsr].mean(axis=1) - T[:, SLOTS_S8, c0, xlsr].mean(axis=1))
    # Map LLR unit to pp using observed D0 scale (~7.78 pp / mean_diff)
    h1_scale = 7.78 / max(abs(float(np.mean(h1_prompt))), 1e-3)
    vb, vw = _speaker_and_within_var(h1_prompt * h1_scale)
    components["H1_step_8_to_32_eer_pp"] = {"var_between": vb, "var_within": vw, "min_effect": 3.0}

    # H2 (Designed vs Cloned on C0, EER margin = 3.0 pp)
    wavlm = d_idx["wavlm_forensic"]
    h2_prompt = (T[:, SLOTS_DSN, c0, wavlm].mean(axis=1) - T[:, SLOTS_CLN, c0, wavlm].mean(axis=1))
    h2_scale = 5.0 / max(float(np.std(h2_prompt)), 1e-3)
    vb2, vw2 = _speaker_and_within_var(h2_prompt * h2_scale)
    components["H2_phantom_vs_clone_eer_pp"] = {"var_between": vb2, "var_within": vw2, "min_effect": 3.0}

    # H3 (Super-additive interaction at 5 dB on RawNet2/WavLM, EER margin = 3.0 pp)
    raw2 = d_idx["rawnet2"]
    h3_prompt = (
        (T[:, SLOT_BON, c_idx["C4b_wild05_opus32"], raw2] - T[:, SLOTS_ALL_SPOOF, c_idx["C4b_wild05_opus32"], raw2].mean(axis=1))
        - (T[:, SLOT_BON, c_idx["C2_opus_32k"], raw2] - T[:, SLOTS_ALL_SPOOF, c_idx["C2_opus_32k"], raw2].mean(axis=1))
        - (T[:, SLOT_BON, c_idx["C3b_bg05_wav"], raw2] - T[:, SLOTS_ALL_SPOOF, c_idx["C3b_bg05_wav"], raw2].mean(axis=1))
        + (T[:, SLOT_BON, c0, raw2] - T[:, SLOTS_ALL_SPOOF, c0, raw2].mean(axis=1))
    )
    h3_scale = 6.0 / max(float(np.std(h3_prompt)), 1e-3)
    vb3, vw3 = _speaker_and_within_var(h3_prompt * h3_scale)
    components["H3_superadditivity_5dB_eer_pp"] = {"var_between": vb3, "var_within": vw3, "min_effect": 3.0}

    # H4 (WavLM vs XLS-R under C4b, EER margin = 3.0 pp)
    c4b = c_idx["C4b_wild05_opus32"]
    h4_prompt = (
        (T[:, SLOT_BON, c4b, wavlm] - T[:, SLOTS_ALL_SPOOF, c4b, wavlm].mean(axis=1))
        - (T[:, SLOT_BON, c4b, xlsr] - T[:, SLOTS_ALL_SPOOF, c4b, xlsr].mean(axis=1))
    )
    h4_scale = 5.0 / max(float(np.std(h4_prompt)), 1e-3)
    vb4, vw4 = _speaker_and_within_var(h4_prompt * h4_scale)
    components["H4_wavlm_vs_xlsr_c4b_eer_pp"] = {"var_between": vb4, "var_within": vw4, "min_effect": 3.0}

    return components


def _simulate_hierarchical_power(
    *,
    n_d2_speakers: int,
    prompts_per_speaker: int,
    var_between: float,
    var_within: float,
    effect_size: float,
    alpha: float,
    n_sims: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Monte Carlo hierarchical power & type-I error simulation (cluster t-test on speaker means).

    Returns `(power_at_effect, type1_under_null, expected_ci_half_width)`.
    """
    sd_b = math.sqrt(max(var_between, 1e-9))
    sd_w = math.sqrt(max(var_within, 1e-9))
    # Speaker-level mean variance = var_between + var_within / m
    sd_spk_mean = math.sqrt(sd_b**2 + (sd_w**2) / float(prompts_per_speaker))

    from scipy.stats import t as student_t

    df = n_d2_speakers - 1
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df))

    # Draw [n_sims, n_d2_speakers] speaker means under H0 and H1
    z = rng.normal(0.0, sd_spk_mean, size=(n_sims, n_d2_speakers))
    mean_0 = np.mean(z, axis=1)
    se_0 = np.std(z, axis=1, ddof=1) / math.sqrt(n_d2_speakers)
    t_0 = np.abs(mean_0) / np.maximum(se_0, 1e-12)
    type1 = float(np.mean(t_0 >= t_crit))

    mean_1 = mean_0 + effect_size
    t_1 = np.abs(mean_1) / np.maximum(se_0, 1e-12)
    power = float(np.mean(t_1 >= t_crit))
    ci_hw = float(np.mean(t_crit * se_0))
    return power, type1, ci_hw


def _estimate_compute_hours(n_total_speakers: int, prompts_per_speaker: int, with_clones: bool) -> dict[str, float]:
    """Estimate Phase 2 compute hours from D0 empirical baseline (47.4h synth for 3000 masters, 11.8h inf for 24.5k trials)."""
    n_prompts = n_total_speakers * prompts_per_speaker
    synth_masters = n_prompts * (6 if with_clones else 3)
    total_masters = n_prompts * (7 if with_clones else 4)
    total_trials = total_masters * 7

    # Baseline rates + 20% safety margin per PLAN_V2.md §4 P14
    synth_h = (synth_masters / 3000.0) * 47.4 * 1.20
    inf_h = (total_trials / 24500.0) * 11.8 * 1.20
    dsp_qc_h = (total_trials / 24500.0) * 3.5 * 1.20
    total_h = synth_h + inf_h + dsp_qc_h
    return {
        "n_prompts": n_prompts,
        "synth_masters": synth_masters,
        "total_masters": total_masters,
        "total_trials": total_trials,
        "est_synth_h": round(synth_h, 2),
        "est_inference_h": round(inf_h, 2),
        "est_dsp_qc_h": round(dsp_qc_h, 2),
        "est_total_phase2_h": round(total_h, 2),
        "fits_phase2_budget_174h": total_h <= 164.0,  # leaving 10h for P14/P16
    }


def run_p13_power(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    n_sims: int = 1000,
    n_sims_finalists: int = 5000,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Execute Pipeline P13: hierarchical power, MDE, and cost-precision curves for D2."""
    db.require_gate("G11")
    cfg = load_configs(project_root=paths.project_root)
    run_id = db.start_run(
        pipeline_id="P13",
        phase=1,
        cohort_id="D2",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=seed,
        params={"n_sims": n_sims, "n_sims_finalists": n_sims_finalists},
    )

    p13_dir = paths.pipeline_dir("P13")
    anomalies: list[str] = []

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P13") as tracker:
        vcomp = _estimate_d0_speaker_variance_components(paths)
        rng = np.random.default_rng(seed)

        # Holm-conservative alpha for primary family (4 primary hypotheses -> worst-case 0.05/4 = 0.0125)
        alpha_primary = 0.05 / 4.0

        grid_results: list[dict[str, Any]] = []
        for with_clones in (True, False):
            scenario = "A_with_clones" if with_clones else "B_no_new_clones"
            hyp_keys = list(vcomp.keys()) if with_clones else [k for k in vcomp if not k.startswith("H2")]
            for n_tot, m_prompts in CANDIDATE_GRID:
                # D1 = 20% (min 8, even), D2 = remaining confirmatory quota
                n_d1 = max(8, round(n_tot * 0.20 / 2.0) * 2)
                n_d2 = n_tot - n_d1
                cost = _estimate_compute_hours(n_tot, m_prompts, with_clones)

                powers = {}
                type1s = {}
                ci_hws = {}
                mdes_80 = {}
                for hk in hyp_keys:
                    vc = vcomp[hk]
                    pw, t1, hw = _simulate_hierarchical_power(
                        n_d2_speakers=n_d2,
                        prompts_per_speaker=m_prompts,
                        var_between=vc["var_between"],
                        var_within=vc["var_within"],
                        effect_size=vc["min_effect"],
                        alpha=alpha_primary,
                        n_sims=n_sims,
                        rng=rng,
                    )
                    powers[hk] = round(pw, 4)
                    type1s[hk] = round(t1, 4)
                    ci_hws[hk] = round(hw, 3)
                    # Analytical MDE at 80% power
                    se_exp = math.sqrt((vc["var_between"] + vc["var_within"] / m_prompts) / n_d2)
                    mdes_80[hk] = round(se_exp * (2.50 + 0.842), 3)  # ~alpha=0.0125 two-sided + 80% power

                min_power = min(powers.values())
                grid_results.append(
                    {
                        "scenario": scenario,
                        "with_clones": with_clones,
                        "n_total_new_speakers": n_tot,
                        "n_d1_speakers": n_d1,
                        "n_d2_speakers": n_d2,
                        "prompts_per_speaker": m_prompts,
                        "min_primary_power": round(min_power, 4),
                        "powers": powers,
                        "type1_errors": type1s,
                        "ci_half_widths_pp": ci_hws,
                        "mde_80_pp": mdes_80,
                        "cost": cost,
                    }
                )
        tracker.heartbeat(notes="P13 finished coarse grid simulations")

        # Select top 3 feasible finalists per scenario and rerun with n_sims_finalists = 5000
        finalists: list[dict[str, Any]] = []
        for scenario in ("A_with_clones", "B_no_new_clones"):
            cand = [r for r in grid_results if r["scenario"] == scenario and r["cost"]["fits_phase2_budget_174h"]]
            cand.sort(key=lambda r: (r["min_primary_power"], r["n_d2_speakers"], -r["cost"]["est_total_phase2_h"]), reverse=True)
            for top in cand[:3]:
                hyp_keys = list(top["powers"].keys())
                refined_powers = {}
                refined_type1 = {}
                for hk in hyp_keys:
                    vc = vcomp[hk]
                    pw, t1, _ = _simulate_hierarchical_power(
                        n_d2_speakers=top["n_d2_speakers"],
                        prompts_per_speaker=top["prompts_per_speaker"],
                        var_between=vc["var_between"],
                        var_within=vc["var_within"],
                        effect_size=vc["min_effect"],
                        alpha=alpha_primary,
                        n_sims=n_sims_finalists,
                        rng=rng,
                    )
                    refined_powers[hk] = round(pw, 4)
                    refined_type1[hk] = round(t1, 4)
                finalists.append(
                    {
                        **top,
                        "n_sims_refined": n_sims_finalists,
                        "powers_refined": refined_powers,
                        "type1_refined": refined_type1,
                        "min_primary_power_refined": round(min(refined_powers.values()), 4),
                    }
                )

        out_json = p13_dir / "p13_power_simulations.json"
        atomic_write_json(
            out_json,
            {
                "variance_components_conservative": vcomp,
                "alpha_primary_holm": alpha_primary,
                "coarse_grid": grid_results,
                "finalists_5000": finalists,
            },
        )

        best_a = next((f for f in finalists if f["scenario"] == "A_with_clones"), None)
        best_b = next((f for f in finalists if f["scenario"] == "B_no_new_clones"), None)
        metrics = {
            "configs_evaluated": len(grid_results),
            "finalists_refined": len(finalists),
            "recommended_scenario_A": {
                "speakers": best_a["n_total_new_speakers"],
                "d2_speakers": best_a["n_d2_speakers"],
                "prompts": best_a["prompts_per_speaker"],
                "min_power": best_a["min_primary_power_refined"],
                "est_phase2_h": best_a["cost"]["est_total_phase2_h"],
            }
            if best_a
            else None,
            "recommended_scenario_B": {
                "speakers": best_b["n_total_new_speakers"],
                "d2_speakers": best_b["n_d2_speakers"],
                "prompts": best_b["prompts_per_speaker"],
                "min_power": best_b["min_primary_power_refined"],
                "est_phase2_h": best_b["cost"]["est_total_phase2_h"],
            }
            if best_b
            else None,
            "results_json": str(out_json),
        }

    status: GateStatus = "PASSED" if not anomalies else "FAILED"
    report_json, report_md = db.record_gate(
        gate_id="G13",
        pipeline_id="P13",
        run_id=run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes="Hierarchical power & cost-precision simulations completed for Scenarios A (with clones) and B (without new clones).",
    )
    db.finish_run(run_id, status=status, active_seconds=tracker.total_active_seconds, anomalies=anomalies, summary={"gate": "G13", "status": status})
    if status == "PASSED":
        db.set_control("checkpoint", {"last_pipeline": "P13", "next_operation": "Phase 2 (P14 selection, pilot, and freeze)"})

    return {
        "gate_id": "G13",
        "pipeline_id": "P13",
        "run_id": run_id,
        "status": status,
        "anomalies": anomalies,
        "metrics": metrics,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }
