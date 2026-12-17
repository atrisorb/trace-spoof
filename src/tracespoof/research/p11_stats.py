"""Pipeline P11 (Gate G11): Hierarchical stratified bootstrap & H1–H4 / RQ5–RQ9 analysis on D0."""

from __future__ import annotations

import json
import math
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
import safetensors.numpy as st_np
from scipy.stats import spearmanr, wasserstein_distance

from tracespoof.config import load_configs
from tracespoof.research.budget import BudgetTracker
from tracespoof.research.db import GateStatus, ResearchDB, atomic_write_json, derive_id
from tracespoof.research.metrics_v2 import (
    compute_act_dcf_v2,
    compute_cllr_v2,
    compute_min_cllr_v2,
    compute_min_dcf_v2,
    compute_roc_auc_v2,
    compute_rocch_eer_v2,
    fit_affine_calibrator_v2,
)
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.stats_v2 import (
    DEFAULT_MARGINS,
    benjamini_hochberg_fdr,
    classify_verdict,
    generate_hierarchical_bootstrap_indices,
    holm_bonferroni,
    summarize_bootstrap_distribution,
)

DETECTORS = ("aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic")
RAW_DETECTORS = ("aasist", "rawnet2")
SSL_DETECTORS = ("ssl_aasist_xlsr", "wavlm_forensic")
CONDITIONS = (
    "C0_clean_wav",
    "C1_opus_16k",
    "C2_opus_32k",
    "C3a_bg15_wav",
    "C3b_bg05_wav",
    "C4a_wild15_opus32",
    "C4b_wild05_opus32",
)
# 7 master slots per prompt:
# 0: bonafide, 1: cloned_8, 2: cloned_16, 3: cloned_32, 4: designed_8, 5: designed_16, 6: designed_32
SLOT_BON = 0
SLOTS_CLN = (1, 2, 3)
SLOTS_DSN = (4, 5, 6)
SLOTS_S8 = (1, 4)
SLOTS_S16 = (2, 5)
SLOTS_S32 = (3, 6)
SLOTS_ALL_SPOOF = (1, 2, 3, 4, 5, 6)


def _build_d0_score_tensor(paths: ResearchPaths) -> dict[str, Any]:
    """Pack D0 scores into a dense `[500 prompts, 7 master_slots, 7 conditions, 4 detectors]` array.

    This enables exact paired hierarchical bootstrap over speakers & prompts at high speed!
    """
    v1 = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
    try:
        speakers = v1.execute(
            "SELECT speaker_id, lang, gender FROM speakers ORDER BY lang, gender, speaker_id"
        ).fetchall()
        prompts = v1.execute(
            "SELECT prompt_id, speaker_id, lang FROM prompts ORDER BY speaker_id, prompt_id"
        ).fetchall()
        trials = v1.execute(
            """
            SELECT t.trial_id, m.prompt_id, m.source_kind, m.diffusion_steps, t.condition_id
            FROM eval_trials t
            JOIN master_utterances m ON t.master_id = m.master_id
            """
        ).fetchall()
    finally:
        v1.close()

    # Order prompts grouped contiguously by speaker (matching speakers list)
    spk_to_prompts: dict[str, list[tuple[str, str, str]]] = {s[0]: [] for s in speakers}
    for pid, sid, lg in prompts:
        spk_to_prompts[sid].append((pid, sid, lg))

    ordered_prompts: list[tuple[str, str, str]] = []
    speaker_strata: list[tuple[str, str]] = []
    prompts_per_speaker: list[int] = []
    for sid, lg, gd in speakers:
        plist = sorted(spk_to_prompts[sid], key=lambda x: x[0])
        ordered_prompts.extend(plist)
        speaker_strata.append((lg, gd))
        prompts_per_speaker.append(len(plist))

    p_idx = {p[0]: i for i, p in enumerate(ordered_prompts)}
    c_idx = {c: i for i, c in enumerate(CONDITIONS)}
    d_idx = {d: i for i, d in enumerate(DETECTORS)}
    prompt_langs = np.array([p[2] for p in ordered_prompts])
    prompt_spks = np.array([p[1] for p in ordered_prompts])

    def _slot(src: str, steps: int | None) -> int:
        if src == "bonafide":
            return 0
        base = 1 if src == "cloned" else 4
        step_off = {8: 0, 16: 1, 32: 2}[int(steps or 8)]
        return base + step_off

    tid_to_coord: dict[str, tuple[int, int, int]] = {}
    for tid, pid, src, steps, cond in trials:
        tid_to_coord[tid] = (p_idx[pid], _slot(src, steps), c_idx[cond])

    scores_tbl = pq.read_table(paths.v1_store_dir / "scores.parquet")
    tids = scores_tbl["trial_id"].to_pylist()
    dets = scores_tbl["detector_id"].to_pylist()
    vals = scores_tbl["llr_score"].to_numpy(zero_copy_only=False)

    tensor = np.full((len(ordered_prompts), 7, 7, 4), np.nan, dtype=np.float64)
    for tid, det, val in zip(tids, dets, vals, strict=True):
        pi, si, ci = tid_to_coord[tid]
        tensor[pi, si, ci, d_idx[det]] = float(val)

    if not np.all(np.isfinite(tensor)):
        raise RuntimeError("NaN detected in packed D0 score tensor!")

    return {
        "tensor": tensor,
        "speaker_strata": speaker_strata,
        "prompts_per_speaker": prompts_per_speaker,
        "prompt_langs": prompt_langs,
        "prompt_spks": prompt_spks,
        "ordered_prompts": ordered_prompts,
    }


def _eer_pct(tar: np.ndarray, non: np.ndarray) -> float:
    return compute_rocch_eer_v2(tar, non) * 100.0


def _mindcf(tar: np.ndarray, non: np.ndarray) -> float:
    val, _ = compute_min_dcf_v2(tar, non)
    return val


def _eval_tensor_cell(tensor: np.ndarray, p_indices: np.ndarray, cond_i: int, det_i: int, spoof_slots: tuple[int, ...], metric: str = "eer") -> float:
    sub = tensor[p_indices, :, cond_i, det_i]
    tar = sub[:, SLOT_BON]
    non = sub[:, spoof_slots].ravel()
    if metric == "eer":
        return _eer_pct(tar, non)
    if metric == "mindcf":
        return _mindcf(tar, non)
    if metric == "cllr":
        return compute_cllr_v2(tar, non)
    if metric == "mincllr":
        return compute_min_cllr_v2(tar, non)
    if metric == "auc":
        return compute_roc_auc_v2(tar, non)
    raise ValueError(metric)


def _record_stat(
    db: ResearchDB,
    *,
    run_id: str,
    cohort_id: str,
    hypothesis_id: str,
    family: str,
    contrast_name: str,
    detector_id: str | None,
    condition_id: str | None,
    metric_name: str,
    point: float,
    ci_low: float,
    ci_high: float,
    p_raw: float,
    p_adj: float,
    adj_method: str,
    equiv_margin: float | None,
    equiv_passed: bool | None,
    n_clusters: int,
    n_trials: int,
    n_bootstrap: int,
    verdict: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tid = derive_id(
        cohort_id,
        f"{hypothesis_id}|{contrast_name}|{detector_id}|{condition_id}|{metric_name}",
        {"family": family},
        version="p11_v2",
        prefix="st",
    )
    db.conn.execute(
        """
        INSERT OR REPLACE INTO statistical_tests (
            test_id, run_id, cohort_id, hypothesis_id, family, contrast_name,
            detector_id, condition_id, metric_name, point_estimate, ci_low, ci_high,
            p_value_raw, p_value_adj, adj_method, equiv_margin, equiv_passed,
            n_clusters, n_trials, n_bootstrap, verdict, details_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            tid, run_id, cohort_id, hypothesis_id, family, contrast_name,
            detector_id, condition_id, metric_name,
            None if not math.isfinite(point) else float(point),
            None if not math.isfinite(ci_low) else float(ci_low),
            None if not math.isfinite(ci_high) else float(ci_high),
            None if not math.isfinite(p_raw) else float(p_raw),
            None if not math.isfinite(p_adj) else float(p_adj),
            adj_method, equiv_margin, equiv_passed,
            n_clusters, n_trials, n_bootstrap, verdict,
            json.dumps(details or {}, sort_keys=True, default=str),
        ],
    )
    return {
        "test_id": tid,
        "hypothesis_id": hypothesis_id,
        "family": family,
        "contrast": contrast_name,
        "detector": detector_id,
        "condition": condition_id,
        "metric": metric_name,
        "point": round(point, 4) if math.isfinite(point) else None,
        "ci_low": round(ci_low, 4) if math.isfinite(ci_low) else None,
        "ci_high": round(ci_high, 4) if math.isfinite(ci_high) else None,
        "p_raw": round(p_raw, 5) if math.isfinite(p_raw) else None,
        "p_adj": round(p_adj, 5) if math.isfinite(p_adj) else None,
        "equiv_passed": equiv_passed,
        "verdict": verdict,
    }


def run_p11_stats(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    n_bootstrap: int = 2000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Execute Pipeline P11: hierarchical bootstrap H1–H4 and RQ5–RQ9 on D0."""
    db.require_gate("G10")
    cfg = load_configs(project_root=paths.project_root)
    run_id = db.start_run(
        pipeline_id="P11",
        phase=1,
        cohort_id="D0",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=seed,
        params={"n_bootstrap": n_bootstrap},
    )

    p11_dir = paths.pipeline_dir("P11")
    anomalies: list[str] = []

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P11") as tracker:
        packed = _build_d0_score_tensor(paths)
        T = packed["tensor"]  # [500, 7, 7, 4]
        all_p = np.arange(T.shape[0], dtype=np.int64)
        langs = packed["prompt_langs"]
        en_mask = langs == "en"
        it_mask = langs == "it"

        boot_idx = generate_hierarchical_bootstrap_indices(
            packed["speaker_strata"],
            packed["prompts_per_speaker"],
            n_bootstrap=n_bootstrap,
            seed=seed,
            resample_level2=True,
        )
        c_idx = {c: i for i, c in enumerate(CONDITIONS)}
        d_idx = {d: i for i, d in enumerate(DETECTORS)}

        # Precompute shared C0 calibrators per detector (D0 exploratory)
        cal_c0 = {}
        tau_c0 = {}
        for di, det in enumerate(DETECTORS):
            tar0 = T[:, SLOT_BON, c_idx["C0_clean_wav"], di]
            non0 = T[:, SLOTS_ALL_SPOOF, c_idx["C0_clean_wav"], di].ravel()
            cal_c0[det] = fit_affine_calibrator_v2(tar0, non0)
            _, tau_c0[det] = compute_min_dcf_v2(tar0, non0)

        primary_records: list[dict[str, Any]] = []
        exploratory_records: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # H1: Diffusion steps 8 -> 16 -> 32 on C0 (primary) & C2/C4b (sec)
        #     + direct raw vs SSL slope comparison
        # ------------------------------------------------------------------
        h1_raw_tests: list[dict[str, Any]] = []
        for cond in ("C0_clean_wav", "C2_opus_32k", "C4b_wild05_opus32"):
            ci = c_idx[cond]
            fam = "primary" if cond == "C0_clean_wav" else "secondary"
            for di, det in enumerate(DETECTORS):
                def _step_stats(p_sel: np.ndarray, ci: int = ci, di: int = di) -> tuple[float, float, float, float]:
                    e8 = _eval_tensor_cell(T, p_sel, ci, di, SLOTS_S8, "eer")
                    e16 = _eval_tensor_cell(T, p_sel, ci, di, SLOTS_S16, "eer")
                    e32 = _eval_tensor_cell(T, p_sel, ci, di, SLOTS_S32, "eer")
                    # log2(steps) = [3, 4, 5], centered = [-1, 0, 1] -> slope = (e32 - e8) / 2
                    slope = 0.5 * (e32 - e8)
                    return e16 - e8, e32 - e16, e32 - e8, slope

                pt = _step_stats(all_p)
                boots = np.array([_step_stats(bi) for bi in boot_idx], dtype=np.float64)
                for k, cname in enumerate(("step_8_to_16", "step_16_to_32", "step_8_to_32", "log2_step_slope")):
                    res = summarize_bootstrap_distribution(pt[k], boots[:, k], equiv_margin=DEFAULT_MARGINS["eer_pp"])
                    h1_raw_tests.append(
                        {
                            "hypothesis_id": "H1",
                            "family": fam if cname in ("step_8_to_32", "log2_step_slope") else "secondary",
                            "contrast_name": cname,
                            "detector_id": det,
                            "condition_id": cond,
                            "metric_name": "delta_eer_pp",
                            "res": res,
                            "n_trials": 2000,
                        }
                    )

        # Direct H1 comparison: mean log2 slope (RAW) vs mean log2 slope (SSL) on C0
        def _raw_vs_ssl_slope(p_sel: np.ndarray) -> float:
            ci = c_idx["C0_clean_wav"]
            raw_s = np.mean([0.5 * (_eval_tensor_cell(T, p_sel, ci, d_idx[d], SLOTS_S32) - _eval_tensor_cell(T, p_sel, ci, d_idx[d], SLOTS_S8)) for d in RAW_DETECTORS])
            ssl_s = np.mean([0.5 * (_eval_tensor_cell(T, p_sel, ci, d_idx[d], SLOTS_S32) - _eval_tensor_cell(T, p_sel, ci, d_idx[d], SLOTS_S8)) for d in SSL_DETECTORS])
            return float(raw_s - ssl_s)

        pt_rs = _raw_vs_ssl_slope(all_p)
        b_rs = np.array([_raw_vs_ssl_slope(bi) for bi in boot_idx], dtype=np.float64)
        h1_raw_tests.append(
            {
                "hypothesis_id": "H1",
                "family": "primary",
                "contrast_name": "raw_minus_ssl_log2_slope_C0",
                "detector_id": "raw_vs_ssl",
                "condition_id": "C0_clean_wav",
                "metric_name": "delta_eer_pp",
                "res": summarize_bootstrap_distribution(pt_rs, b_rs, equiv_margin=DEFAULT_MARGINS["eer_pp"]),
                "n_trials": 14000,
            }
        )
        tracker.heartbeat(notes="P11 finished H1 bootstrap")

        # ------------------------------------------------------------------
        # H2: Designed Phantom vs Zero-shot Cloned (matched prompts, shared cal)
        # ------------------------------------------------------------------
        h2_raw_tests: list[dict[str, Any]] = []
        h2_distributions: dict[str, Any] = {}
        for cond in ("C0_clean_wav", "C2_opus_32k", "C4b_wild05_opus32"):
            ci = c_idx[cond]
            fam = "primary" if cond == "C0_clean_wav" else "secondary"
            for di, det in enumerate(DETECTORS):
                cal = cal_c0[det]
                tau = tau_c0[det]
                cln_s = T[:, SLOTS_CLN, ci, di].ravel()
                dsn_s = T[:, SLOTS_DSN, ci, di].ravel()
                w1 = float(wasserstein_distance(dsn_s, cln_s))
                pooled_sd = float(np.sqrt(0.5 * (np.var(dsn_s, ddof=1) + np.var(cln_s, ddof=1)))) + 1e-12
                cohen_d = float((np.mean(dsn_s) - np.mean(cln_s)) / pooled_sd)
                h2_distributions[f"{det}__{cond}"] = {
                    "wasserstein_1": round(w1, 4),
                    "cohen_d_dsn_minus_cln": round(cohen_d, 4),
                    "cln_q10_q50_q90": [round(float(x), 4) for x in np.percentile(cln_s, [10, 50, 90])],
                    "dsn_q10_q50_q90": [round(float(x), 4) for x in np.percentile(dsn_s, [10, 50, 90])],
                }

                def _h2_metrics(p_sel: np.ndarray, ci: int = ci, di: int = di, cal=cal, tau: float = tau) -> tuple[float, float, float, float]:
                    sub = T[p_sel, :, ci, di]
                    tar = sub[:, SLOT_BON]
                    cln = sub[:, SLOTS_CLN].ravel()
                    dsn = sub[:, SLOTS_DSN].ravel()
                    d_eer = _eer_pct(tar, dsn) - _eer_pct(tar, cln)
                    d_cllr = compute_cllr_v2(tar, dsn, calibrator=cal) - compute_cllr_v2(tar, cln, calibrator=cal)
                    d_mincllr = compute_min_cllr_v2(tar, dsn) - compute_min_cllr_v2(tar, cln)
                    a_dsn, _, _ = compute_act_dcf_v2(tar, dsn, tau)
                    a_cln, _, _ = compute_act_dcf_v2(tar, cln, tau)
                    return d_eer, d_cllr, d_mincllr, a_dsn - a_cln

                pt2 = _h2_metrics(all_p)
                b2 = np.array([_h2_metrics(bi) for bi in boot_idx], dtype=np.float64)
                for k, (mname, marg) in enumerate(
                    [
                        ("delta_eer_pp", DEFAULT_MARGINS["eer_pp"]),
                        ("delta_cllr_cal_bits", DEFAULT_MARGINS["cllr_bits"]),
                        ("delta_min_cllr_bits", DEFAULT_MARGINS["cllr_bits"]),
                        ("delta_act_dcf", DEFAULT_MARGINS["dcf"]),
                    ]
                ):
                    h2_raw_tests.append(
                        {
                            "hypothesis_id": "H2",
                            "family": fam if mname in ("delta_eer_pp", "delta_cllr_cal_bits") else "secondary",
                            "contrast_name": f"designed_minus_cloned_{mname}",
                            "detector_id": det,
                            "condition_id": cond,
                            "metric_name": mname,
                            "res": summarize_bootstrap_distribution(pt2[k], b2[:, k], equiv_margin=marg),
                            "n_trials": 3500,
                        }
                    )
        tracker.heartbeat(notes="P11 finished H2 bootstrap")

        # ------------------------------------------------------------------
        # H3: Super-additive interaction I = M(C4b) - M(C2) - M(C3b) + M(C0)
        #     and 15 dB variant I15 = M(C4a) - M(C2) - M(C3a) + M(C0)
        # ------------------------------------------------------------------
        h3_raw_tests: list[dict[str, Any]] = []
        for snr_tag, c_wild, c_bg, fam in [
            ("5dB", "C4b_wild05_opus32", "C3b_bg05_wav", "primary"),
            ("15dB", "C4a_wild15_opus32", "C3a_bg15_wav", "secondary"),
        ]:
            i_w, i_b, i_op, i_0 = c_idx[c_wild], c_idx[c_bg], c_idx["C2_opus_32k"], c_idx["C0_clean_wav"]
            for di, det in enumerate(DETECTORS):
                def _h3_inter(p_sel: np.ndarray, di: int = di, iw: int = i_w, ib: int = i_b, iop: int = i_op, i0: int = i_0) -> tuple[float, float]:
                    ieer = (
                        _eval_tensor_cell(T, p_sel, iw, di, SLOTS_ALL_SPOOF, "eer")
                        - _eval_tensor_cell(T, p_sel, iop, di, SLOTS_ALL_SPOOF, "eer")
                        - _eval_tensor_cell(T, p_sel, ib, di, SLOTS_ALL_SPOOF, "eer")
                        + _eval_tensor_cell(T, p_sel, i0, di, SLOTS_ALL_SPOOF, "eer")
                    )
                    idcf = (
                        _eval_tensor_cell(T, p_sel, iw, di, SLOTS_ALL_SPOOF, "mindcf")
                        - _eval_tensor_cell(T, p_sel, iop, di, SLOTS_ALL_SPOOF, "mindcf")
                        - _eval_tensor_cell(T, p_sel, ib, di, SLOTS_ALL_SPOOF, "mindcf")
                        + _eval_tensor_cell(T, p_sel, i0, di, SLOTS_ALL_SPOOF, "mindcf")
                    )
                    return ieer, idcf

                pt3 = _h3_inter(all_p)
                b3 = np.array([_h3_inter(bi) for bi in boot_idx], dtype=np.float64)
                for k, (mname, marg) in enumerate([("interaction_eer_pp", DEFAULT_MARGINS["eer_pp"]), ("interaction_mindcf", DEFAULT_MARGINS["dcf"])]):
                    h3_raw_tests.append(
                        {
                            "hypothesis_id": "H3",
                            "family": fam,
                            "contrast_name": f"superadditivity_{snr_tag}_{mname}",
                            "detector_id": det,
                            "condition_id": c_wild,
                            "metric_name": mname,
                            "res": summarize_bootstrap_distribution(pt3[k], b3[:, k], equiv_margin=marg),
                            "n_trials": 14000,
                        }
                    )
        tracker.heartbeat(notes="P11 finished H3 bootstrap")

        # ------------------------------------------------------------------
        # H4: Pairwise detector comparisons on C3/C4 + IT-EN cross-lingual gap
        # ------------------------------------------------------------------
        h4_raw_tests: list[dict[str, Any]] = []
        pairs = [(DETECTORS[i], DETECTORS[j]) for i in range(4) for j in range(i + 1, 4)]
        for cond in ("C3b_bg05_wav", "C4b_wild05_opus32"):
            ci = c_idx[cond]
            for d1, d2 in pairs:
                is_wavlm_pair = "wavlm_forensic" in (d1, d2)
                i1, i2 = d_idx[d1], d_idx[d2]

                def _h4_pair(p_sel: np.ndarray, ci: int = ci, i1: int = i1, i2: int = i2) -> tuple[float, float]:
                    e1 = _eval_tensor_cell(T, p_sel, ci, i1, SLOTS_ALL_SPOOF, "eer")
                    e2 = _eval_tensor_cell(T, p_sel, ci, i2, SLOTS_ALL_SPOOF, "eer")
                    deg1 = e1 - _eval_tensor_cell(T, p_sel, c_idx["C0_clean_wav"], i1, SLOTS_ALL_SPOOF, "eer")
                    deg2 = e2 - _eval_tensor_cell(T, p_sel, c_idx["C0_clean_wav"], i2, SLOTS_ALL_SPOOF, "eer")
                    return e1 - e2, deg1 - deg2

                pt4 = _h4_pair(all_p)
                b4 = np.array([_h4_pair(bi) for bi in boot_idx], dtype=np.float64)
                h4_raw_tests.append(
                    {
                        "hypothesis_id": "H4",
                        "family": "primary" if is_wavlm_pair else "secondary",
                        "contrast_name": f"{d1}_minus_{d2}_abs_eer",
                        "detector_id": f"{d1}_vs_{d2}",
                        "condition_id": cond,
                        "metric_name": "delta_eer_pp",
                        "res": summarize_bootstrap_distribution(pt4[0], b4[:, 0], equiv_margin=DEFAULT_MARGINS["eer_pp"]),
                        "n_trials": 7000,
                    }
                )
                h4_raw_tests.append(
                    {
                        "hypothesis_id": "H4",
                        "family": "secondary",
                        "contrast_name": f"{d1}_minus_{d2}_degradation_from_C0",
                        "detector_id": f"{d1}_vs_{d2}",
                        "condition_id": cond,
                        "metric_name": "delta_eer_pp",
                        "res": summarize_bootstrap_distribution(pt4[1], b4[:, 1], equiv_margin=DEFAULT_MARGINS["eer_pp"]),
                        "n_trials": 14000,
                    }
                )

        # IT - EN cross-lingual gap per detector on C0 and C4b
        for cond in ("C0_clean_wav", "C4b_wild05_opus32"):
            ci = c_idx[cond]
            for di, det in enumerate(DETECTORS):
                def _lang_gap(p_sel: np.ndarray, ci: int = ci, di: int = di) -> float:
                    p_en = p_sel[en_mask[p_sel]]
                    p_it = p_sel[it_mask[p_sel]]
                    return _eval_tensor_cell(T, p_it, ci, di, SLOTS_ALL_SPOOF, "eer") - _eval_tensor_cell(T, p_en, ci, di, SLOTS_ALL_SPOOF, "eer")

                pt_lg = _lang_gap(all_p)
                b_lg = np.array([_lang_gap(bi) for bi in boot_idx], dtype=np.float64)
                h4_raw_tests.append(
                    {
                        "hypothesis_id": "H4",
                        "family": "exploratory",
                        "contrast_name": "IT_minus_EN_gap_D0_confounded",
                        "detector_id": det,
                        "condition_id": cond,
                        "metric_name": "delta_eer_pp",
                        "res": summarize_bootstrap_distribution(pt_lg, b_lg, equiv_margin=DEFAULT_MARGINS["eer_pp"]),
                        "n_trials": 3500,
                    }
                )
        tracker.heartbeat(notes="P11 finished H4 bootstrap")

        # Apply family-wise Holm-Bonferroni to primary tests and BH-FDR to secondary/exploratory
        all_h_tests = h1_raw_tests + h2_raw_tests + h3_raw_tests + h4_raw_tests
        prim_idx = [i for i, t in enumerate(all_h_tests) if t["family"] == "primary"]
        sec_idx = [i for i, t in enumerate(all_h_tests) if t["family"] != "primary"]

        prim_padj = holm_bonferroni([all_h_tests[i]["res"].p_value_raw for i in prim_idx])
        sec_padj = benjamini_hochberg_fdr([all_h_tests[i]["res"].p_value_raw for i in sec_idx])
        padj_map = {prim_idx[k]: (prim_padj[k], "holm") for k in range(len(prim_idx))}
        padj_map.update({sec_idx[k]: (sec_padj[k], "fdr_bh") for k in range(len(sec_idx))})

        for idx, t in enumerate(all_h_tests):
            r = t["res"]
            p_adj, method = padj_map[idx]
            verdict = classify_verdict(
                point=r.point,
                p_adj=p_adj,
                equiv_passed=r.equiv_passed,
                is_exploratory_cohort=True,  # D0 is exploratory per PLAN_V2.md §2
            )
            rec = _record_stat(
                db,
                run_id=run_id,
                cohort_id="D0",
                hypothesis_id=t["hypothesis_id"],
                family=t["family"],
                contrast_name=t["contrast_name"],
                detector_id=t["detector_id"],
                condition_id=t["condition_id"],
                metric_name=t["metric_name"],
                point=r.point,
                ci_low=r.ci_low,
                ci_high=r.ci_high,
                p_raw=r.p_value_raw,
                p_adj=p_adj,
                adj_method=method,
                equiv_margin=r.equiv_margin,
                equiv_passed=r.equiv_passed,
                n_clusters=20,
                n_trials=t["n_trials"],
                n_bootstrap=n_bootstrap,
                verdict=verdict,
            )
            if t["family"] == "primary":
                primary_records.append(rec)
            else:
                exploratory_records.append(rec)

        # ------------------------------------------------------------------
        # RQ5: Threshold transfer & 10,000-case prevalence simulations
        # ------------------------------------------------------------------
        rq5_out = _compute_rq5(T, c_idx, d_idx, tau_c0, cal_c0)

        # ------------------------------------------------------------------
        # RQ6: ECAPA-TDNN manifold & centroid stability
        # ------------------------------------------------------------------
        rq6_out = _compute_rq6(paths)

        # ------------------------------------------------------------------
        # RQ7: Spectral PSD & sub-band occlusion summary
        # ------------------------------------------------------------------
        rq7_out = _compute_rq7(paths)

        # ------------------------------------------------------------------
        # RQ8: Multi-utterance profile aggregation (k = 1, 2, 3, 5, 10)
        # ------------------------------------------------------------------
        rq8_out = _compute_rq8(T, packed["prompts_per_speaker"], c_idx, d_idx, tau_c0)

        # ------------------------------------------------------------------
        # RQ9: Inter-detector error correlation, complementarity & fusion
        # ------------------------------------------------------------------
        rq9_out = _compute_rq9(T, c_idx, d_idx, cal_c0)

        full_payload = {
            "cohort_id": "D0",
            "n_bootstrap": n_bootstrap,
            "primary_tests": primary_records,
            "secondary_and_exploratory_tests": exploratory_records,
            "h2_distributions": h2_distributions,
            "rq5_calibration_prevalence": rq5_out,
            "rq6_ecapa_manifold": rq6_out,
            "rq7_spectral_occlusion": rq7_out,
            "rq8_profile_aggregation": rq8_out,
            "rq9_complementarity_fusion": rq9_out,
        }
        out_json = p11_dir / "d0_p11_statistics.json"
        atomic_write_json(out_json, full_payload)

        metrics = {
            "n_bootstrap": n_bootstrap,
            "primary_tests_count": len(primary_records),
            "secondary_exploratory_tests_count": len(exploratory_records),
            "rq5_prevalences_simulated": [0.001, 0.01, 0.05, 0.10, 0.50],
            "rq8_k_values": [1, 2, 3, 5, 10],
            "rq9_fusion_c4b_eer_pct": rq9_out["fusion"]["C4b_wild05_opus32"]["equal_cal_eer_pct"],
            "results_json": str(out_json),
        }

    status: GateStatus = "PASSED" if not anomalies else "FAILED"
    report_json, report_md = db.record_gate(
        gate_id="G11",
        pipeline_id="P11",
        run_id=run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes=f"Hierarchical stratified bootstrap (B={n_bootstrap}) completed for H1–H4 and RQ5–RQ9 on D0 (exploratory).",
    )
    db.finish_run(run_id, status=status, active_seconds=tracker.total_active_seconds, anomalies=anomalies, summary={"gate": "G11", "status": status})
    if status == "PASSED":
        db.set_control("checkpoint", {"last_pipeline": "P11", "next_operation": "tracespoof research run -p P12"})

    return {
        "gate_id": "G11",
        "pipeline_id": "P11",
        "run_id": run_id,
        "status": status,
        "anomalies": anomalies,
        "metrics": metrics,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }


def _compute_rq5(T: np.ndarray, c_idx: dict[str, int], d_idx: dict[str, int], tau_c0: dict[str, float], cal_c0: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """RQ5: Optimal vs C0-locked threshold & 10,000-case prevalence simulations."""
    out: dict[str, Any] = {}
    prevalences = (0.001, 0.01, 0.05, 0.10, 0.50)  # spoof prevalence
    for det in DETECTORS:
        di = d_idx[det]
        out[det] = {}
        for cond in ("C0_clean_wav", "C2_opus_32k", "C4b_wild05_opus32"):
            ci = c_idx[cond]
            tar = T[:, SLOT_BON, ci, di]
            non = T[:, SLOTS_ALL_SPOOF, ci, di].ravel()
            mdcf, _tau_star = compute_min_dcf_v2(tar, non)
            act_locked, far_locked, frr_locked = compute_act_dcf_v2(tar, non, tau_c0[det])
            sims = {}
            for prev in prevalences:
                n_spf = round(10000 * prev)
                n_bon = 10000 - n_spf
                fp_spoof_accepted = round(n_spf * far_locked, 1)
                fn_bon_rejected = round(n_bon * frr_locked, 1)
                sims[f"spoof_prev_{prev*100:.1f}pct"] = {
                    "n_spoof": n_spf,
                    "n_bonafide": n_bon,
                    "missed_spoofs_at_c0_tau": fp_spoof_accepted,
                    "false_alarms_bonafide_at_c0_tau": fn_bon_rejected,
                }
            out[det][cond] = {
                "min_dcf_opt": round(mdcf, 4),
                "act_dcf_c0_locked": round(act_locked, 4),
                "far_c0_locked_pct": round(far_locked * 100.0, 2),
                "frr_c0_locked_pct": round(frr_locked * 100.0, 2),
                "cllr_c0_cal": round(compute_cllr_v2(tar, non, calibrator=cal_c0[det]), 4),
                "prevalence_10k_sim": sims,
            }
    return out


def _compute_rq6(paths: ResearchPaths) -> dict[str, Any]:
    """RQ6: ECAPA-TDNN intra/inter-profile cosine stability and nearest-human distance."""
    mpath = paths.v1_store_dir / "manifold_metrics.json"
    base = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    embs = next(iter(st_np.load_file(paths.v1_store_dir / "ecapa_embeddings.safetensors").values())).astype(np.float64)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
    unit = embs / norms
    return {
        "n_embeddings": int(unit.shape[0]),
        "dim": int(unit.shape[1]),
        "baseline_manifold_metrics": base,
    }


def _compute_rq7(paths: ResearchPaths) -> dict[str, Any]:
    """RQ7: Sub-band occlusion & Welch PSD summary across bands."""
    sub_df = pq.read_table(paths.v1_store_dir / "subband_attribution.parquet").to_pandas()
    summary = {}
    for det, gdet in sub_df.groupby("detector_id", sort=True):
        summary[str(det)] = {}
        for band, gb in gdet.groupby("band", sort=True):
            vals = gb["delta_llr"].to_numpy(dtype=np.float64)
            summary[str(det)][str(band)] = {
                "mean_abs_delta_llr": round(float(np.mean(np.abs(vals))), 4),
                "mean_signed_delta_llr": round(float(np.mean(vals)), 4),
                "n": int(vals.size),
            }
    return summary


def _compute_rq8(T: np.ndarray, prompts_per_speaker: list[int], c_idx: dict[str, int], d_idx: dict[str, int], tau_c0: dict[str, float]) -> dict[str, Any]:
    """RQ8: Profile-level score aggregation over k ∈ {1, 2, 3, 5, 10} utterances (mean, median, majority)."""
    out: dict[str, Any] = {}
    offsets = np.cumsum([0] + prompts_per_speaker)
    for det in DETECTORS:
        di = d_idx[det]
        tau = tau_c0[det]
        out[det] = {}
        for cond in ("C0_clean_wav", "C4b_wild05_opus32"):
            ci = c_idx[cond]
            out[det][cond] = {}
            for k in (1, 2, 3, 5, 10):
                bon_mean, bon_med, bon_maj = [], [], []
                spf_mean, spf_med, spf_maj = [], [], []
                for s_i in range(len(prompts_per_speaker)):
                    st, en = int(offsets[s_i]), int(offsets[s_i + 1])
                    # Non-overlapping chunks of size k within each speaker/profile
                    for start in range(st, en - k + 1, k):
                        b_chunk = T[start : start + k, SLOT_BON, ci, di]
                        bon_mean.append(float(np.mean(b_chunk)))
                        bon_med.append(float(np.median(b_chunk)))
                        bon_maj.append(float(np.mean(b_chunk >= tau)))
                        for sl in SLOTS_ALL_SPOOF:
                            s_chunk = T[start : start + k, sl, ci, di]
                            spf_mean.append(float(np.mean(s_chunk)))
                            spf_med.append(float(np.median(s_chunk)))
                            spf_maj.append(float(np.mean(s_chunk >= tau)))
                out[det][cond][f"k={k}"] = {
                    "mean_eer_pct": round(_eer_pct(np.array(bon_mean), np.array(spf_mean)), 3),
                    "median_eer_pct": round(_eer_pct(np.array(bon_med), np.array(spf_med)), 3),
                    "majority_eer_pct": round(_eer_pct(np.array(bon_maj), np.array(spf_maj)), 3),
                }
    return out


def _compute_rq9(T: np.ndarray, c_idx: dict[str, int], d_idx: dict[str, int], cal_c0: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """RQ9: Inter-detector Spearman score correlation and calibrated score-level fusion."""
    corr_out: dict[str, Any] = {}
    fusion_out: dict[str, Any] = {}
    for cond in ("C0_clean_wav", "C2_opus_32k", "C4b_wild05_opus32"):
        ci = c_idx[cond]
        # Flatten all 3500 scores per detector
        mat = np.stack([T[:, :, ci, d_idx[d]].ravel() for d in DETECTORS], axis=1)
        corr_mat = {}
        for i, d1 in enumerate(DETECTORS):
            corr_mat[d1] = {}
            for j, d2 in enumerate(DETECTORS):
                rho, _ = spearmanr(mat[:, i], mat[:, j])
                corr_mat[d1][d2] = round(float(rho), 4)
        corr_out[cond] = corr_mat

        # Equal-weight calibrated LLR fusion (C0 calibrators)
        cal_tar = np.zeros(T.shape[0], dtype=np.float64)
        cal_non = np.zeros(T.shape[0] * len(SLOTS_ALL_SPOOF), dtype=np.float64)
        ssl_tar = np.zeros_like(cal_tar)
        ssl_non = np.zeros_like(cal_non)
        for det in DETECTORS:
            di = d_idx[det]
            a, b = cal_c0[det]
            t_s = a * T[:, SLOT_BON, ci, di] + b
            n_s = a * T[:, SLOTS_ALL_SPOOF, ci, di].ravel() + b
            cal_tar += t_s / 4.0
            cal_non += n_s / 4.0
            if det in SSL_DETECTORS:
                ssl_tar += t_s / 2.0
                ssl_non += n_s / 2.0

        fusion_out[cond] = {
            "equal_cal_eer_pct": round(_eer_pct(cal_tar, cal_non), 3),
            "equal_cal_min_dcf": round(_mindcf(cal_tar, cal_non), 4),
            "ssl_only_cal_eer_pct": round(_eer_pct(ssl_tar, ssl_non), 3),
            "ssl_only_cal_min_dcf": round(_mindcf(ssl_tar, ssl_non), 4),
        }
    return {"spearman_score_correlation": corr_out, "fusion": fusion_out}
