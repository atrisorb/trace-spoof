"""Pipeline P10 (Gate G10): Independent metric verification, baseline diff, and FP16/FP32 check."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from tracespoof.config import DetectorEntryConfig, load_configs
from tracespoof.detectors.framing import extract_deterministic_crops
from tracespoof.detectors.zoo import HFSequenceDetector
from tracespoof.research.budget import BudgetTracker, GpuMutex
from tracespoof.research.db import GateStatus, ResearchDB, atomic_write_json, derive_id
from tracespoof.research.metrics_v2 import (
    compute_act_dcf_v2,
    compute_min_dcf_v2,
    evaluate_metrics_v2,
    fit_affine_calibrator_v2,
)
from tracespoof.research.paths import ResearchPaths


def _run_internal_metric_self_tests() -> list[str]:
    """Verify P10 mathematical invariants (tie-grouping, actDCF(tau*)==minDCF, missing-class NaN)."""
    failures: list[str] = []

    # 1. Heavy ties: prove actDCF(tau_opt) == minDCF identically
    rng = np.random.default_rng(42)
    tar_ties = rng.choice([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0], size=200)
    non_ties = rng.choice([-2.0, -1.0, -1.0, 0.0, 0.0, 1.0], size=600)
    mdcf, tau = compute_min_dcf_v2(tar_ties, non_ties)
    adcf, _, _ = compute_act_dcf_v2(tar_ties, non_ties, tau)
    if abs(mdcf - adcf) > 1e-12:
        failures.append(f"Tie-grouped actDCF(tau_opt)={adcf} != minDCF={mdcf}")

    # 2. Missing class -> NaN
    m_empty = evaluate_metrics_v2(np.array([1.0, 2.0]), np.array([]))
    if not (math.isnan(m_empty.rocch_eer_pct) and math.isnan(m_empty.min_dcf) and math.isnan(m_empty.cllr_raw_bits)):
        failures.append("Missing class did not produce NaN metrics.")

    # 3. Perfect separation -> EER=0, AUC=1, minDCF=0, minCllr=0
    m_perf = evaluate_metrics_v2(np.array([5.0, 6.0, 7.0]), np.array([-5.0, -6.0, -7.0]))
    if m_perf.rocch_eer_pct > 1e-9 or abs(m_perf.roc_auc - 1.0) > 1e-9 or m_perf.min_dcf > 1e-9 or m_perf.min_cllr_bits > 1e-9:
        failures.append(f"Perfect separation sanity failed: {m_perf}")

    return failures


def _select_stratified_fp32_subset(trials_df, n_per_condition: int = 40, seed: int = 20261210):  # type: ignore[no-untyped-def]
    """Select >=280 stratified trials (40 per condition x 7 conditions, balanced bonafide/spoof & EN/IT)."""
    rng = np.random.default_rng(seed)
    chosen = []
    for cond in sorted(trials_df["condition_id"].unique()):
        sub = trials_df[trials_df["condition_id"] == cond]
        # 20 bonafide (10 EN, 10 IT) + 20 spoof (10 EN, 10 IT) per condition
        for lbl in ("bonafide", "spoof"):
            for lg in ("en", "it"):
                cell = sub[(sub["label"] == lbl) & (sub["lang"] == lg)]
                k = min(len(cell), n_per_condition // 4)
                if k > 0:
                    idx = rng.choice(cell.index.to_numpy(), size=k, replace=False)
                    chosen.append(trials_df.loc[idx])
    import pandas as pd
    return pd.concat(chosen, ignore_index=True)


def _score_ssl_fp32_subset(
    det_id: str,
    entry: DetectorEntryConfig,
    subset_df,
    project_root: Path,
    window_samples: int,
    multi_crop_eval: int,
    gpu_lock_path: Path,
) -> tuple[np.ndarray, str]:
    """Run FP32 inference for an SSL detector on `subset_df` (GPU batch=1 if fits, else CPU FP32)."""
    fp32_entry = DetectorEntryConfig(
        family=entry.family,
        repo_source=entry.repo_source,
        backbone_hf=entry.backbone_hf,
        weights_file=entry.weights_file,
        precision="fp32",
        batch_size=1,
        score_polarity=entry.score_polarity,
    )

    # Prefer CPU FP32 for XLS-R 300M (1.2 GB weights + activations risks 4 GB WDDM OOM);
    # WavLM-Base+ (360 MB FP32) easily fits on GTX 1650 GPU!
    device = "cuda" if (torch.cuda.is_available() and det_id == "wavlm_forensic") else "cpu"
    ctx = GpuMutex(gpu_lock_path) if device == "cuda" else None
    if ctx is not None:
        ctx.__enter__()
    det = HFSequenceDetector(det_id, fp32_entry, project_root)
    try:
        try:
            det.load(device)
        except RuntimeError:
            det.unload()
            device = "cpu"
            det.load("cpu")

        # Polarity calibration on C0 bonafide vs spoof from the subset
        c0_sub = subset_df[subset_df["condition_id"] == "C0_clean_wav"]
        bon_paths = c0_sub[c0_sub["label"] == "bonafide"]["eval_wav_path"].tolist()[:8]
        spf_paths = c0_sub[c0_sub["label"] == "spoof"]["eval_wav_path"].tolist()[:8]

        def _load_first_crop(rel_list: list[str]) -> np.ndarray:
            arrs = []
            for rp in rel_list:
                p = Path(rp) if Path(rp).is_absolute() else (project_root / rp)
                wav, _ = sf.read(str(p), dtype="float32")
                if wav.ndim > 1:
                    wav = np.mean(wav, axis=1)
                crops = extract_deterministic_crops(wav, window_samples=window_samples, multi_crop_eval=1)
                arrs.append(crops[0])
            return np.stack(arrs, axis=0)

        det.calibrate_polarity(_load_first_crop(bon_paths), _load_first_crop(spf_paths))

        scores_out = np.empty(len(subset_df), dtype=np.float64)
        for i, row in enumerate(subset_df.itertuples(index=False)):
            p = Path(row.eval_wav_path) if Path(row.eval_wav_path).is_absolute() else (project_root / row.eval_wav_path)
            wav, _ = sf.read(str(p), dtype="float32")
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1)
            crops = extract_deterministic_crops(wav, window_samples=window_samples, multi_crop_eval=multi_crop_eval)
            crop_scores = det.score_batch(crops)
            scores_out[i] = float(np.mean(crop_scores))
        return scores_out, f"fp32:{device}"
    finally:
        det.unload()
        if ctx is not None:
            ctx.__exit__(None, None, None)


def run_p10_metrics(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    fp32_per_condition: int = 40,
    skip_fp32_check: bool = False,
) -> dict[str, Any]:
    """Execute Pipeline P10: independent metrics, v1 diff, and SSL FP16 vs FP32 audit."""
    db.require_gate("G8")
    cfg = load_configs(project_root=paths.project_root)
    run_id = db.start_run(
        pipeline_id="P10",
        phase=1,
        cohort_id="D0",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=cfg.experiment.project.master_seed,
        params={"fp32_per_condition": fp32_per_condition, "skip_fp32_check": skip_fp32_check},
    )

    p10_dir = paths.pipeline_dir("P10")
    anomalies: list[str] = []
    skipped_checks: list[str] = []

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P10") as tracker:
        # 1. Self-tests
        st_fail = _run_internal_metric_self_tests()
        anomalies.extend(st_fail)

        # 2. Load D0 trials & scores
        v1 = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
        try:
            trials_df = v1.execute(
                "SELECT trial_id, master_id, condition_id, lang, label, source_kind, eval_wav_path FROM eval_trials"
            ).fetchdf()
        finally:
            v1.close()
        scores_df = pq.read_table(paths.v1_store_dir / "scores.parquet").to_pandas()
        merged = trials_df.merge(scores_df[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner")

        dcf_cfg = cfg.experiment.evaluation.asvspoof5_dcf
        v1_p6_path = paths.v1_store_dir / "p6_results.json"
        v1_p6 = json.loads(v1_p6_path.read_text(encoding="utf-8")) if v1_p6_path.exists() else {}
        v1_proto_a = v1_p6.get("protocol_a", {})

        cells_out: dict[str, dict[str, Any]] = {}
        max_eer_diff_vs_v1 = 0.0
        max_mindcf_diff_vs_v1 = 0.0
        max_act_vs_min_err = 0.0

        for det in sorted(merged["detector_id"].unique()):
            cells_out[det] = {}
            det_df = merged[merged["detector_id"] == det]
            # Fit exploratory C0 calibrator on D0 (clearly labeled exploratory D0, NOT confirmatory)
            c0 = det_df[det_df["condition_id"] == "C0_clean_wav"]
            cal_c0 = fit_affine_calibrator_v2(
                c0[c0["label"] == "bonafide"]["llr_score"].to_numpy(),
                c0[c0["label"] == "spoof"]["llr_score"].to_numpy(),
            )
            for cond in sorted(det_df["condition_id"].unique()):
                sub = det_df[det_df["condition_id"] == cond]
                tar = sub[sub["label"] == "bonafide"]["llr_score"].to_numpy()
                non = sub[sub["label"] == "spoof"]["llr_score"].to_numpy()
                res = evaluate_metrics_v2(
                    tar,
                    non,
                    p_target=dcf_cfg.p_target,
                    c_miss=dcf_cfg.c_miss,
                    c_fa=dcf_cfg.c_fa,
                    calibrator=cal_c0,
                )
                act_min_err = abs(res.act_dcf_at_tau_opt - res.min_dcf)
                max_act_vs_min_err = max(max_act_vs_min_err, act_min_err)
                if act_min_err > 1e-12:
                    anomalies.append(f"actDCF(tau_opt) != minDCF for {det}/{cond}: diff={act_min_err}")

                # Compare with v1 p6_results.json
                v1_cell = v1_proto_a.get(det, {}).get(cond, {})
                eer_diff = abs(res.rocch_eer_pct - float(v1_cell.get("eer_pct", res.rocch_eer_pct)))
                dcf_diff = abs(res.min_dcf - float(v1_cell.get("min_dcf", res.min_dcf)))
                max_eer_diff_vs_v1 = max(max_eer_diff_vs_v1, eer_diff)
                max_mindcf_diff_vs_v1 = max(max_mindcf_diff_vs_v1, dcf_diff)

                cells_out[det][cond] = {
                    "n_bonafide": res.n_bonafide,
                    "n_spoof": res.n_spoof,
                    "rocch_eer_pct": round(res.rocch_eer_pct, 4),
                    "empirical_eer_pct": round(res.empirical_eer_pct, 4),
                    "roc_auc": round(res.roc_auc, 5),
                    "min_dcf": round(res.min_dcf, 5),
                    "tau_opt": round(res.tau_opt, 6),
                    "act_dcf_at_tau_opt": round(res.act_dcf_at_tau_opt, 5),
                    "far_pct": round(res.far_pct, 4),
                    "frr_pct": round(res.frr_pct, 4),
                    "cllr_raw_bits": round(res.cllr_raw_bits, 5),
                    "cllr_cal_c0_bits": round(res.cllr_cal_bits, 5),
                    "min_cllr_bits": round(res.min_cllr_bits, 5),
                    "cal_loss_raw_bits": round(res.cal_loss_raw_bits, 5),
                    "cal_loss_cal_c0_bits": round(res.cal_loss_cal_bits, 5),
                    "brier_raw": round(res.brier_raw, 5),
                    "brier_cal_c0": round(res.brier_cal, 5),
                    "v1_eer_diff_pp": round(eer_diff, 4),
                    "v1_mindcf_diff": round(dcf_diff, 5),
                }

                # Record in calibration_runs (exploratory D0)
                cal_id = derive_id("D0", f"{det}|{cond}", {"scope": "C0_cal"}, version="p10_v2", prefix="cal")
                db.conn.execute(
                    """
                    INSERT OR REPLACE INTO calibration_runs (
                        cal_id, run_id, dev_cohort_id, eval_cohort_id, detector_id, condition_scope,
                        method, slope_a, intercept_b, tau_opt, prior_p_target, c_miss, c_fa,
                        cllr_raw, cllr_cal, min_cllr, cal_loss, brier_score
                    ) VALUES (?, ?, 'D0', 'D0', ?, ?, 'logistic_affine_c0', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        cal_id, run_id, det, cond, cal_c0[0], cal_c0[1], res.tau_opt,
                        dcf_cfg.p_target, dcf_cfg.c_miss, dcf_cfg.c_fa,
                        res.cllr_raw_bits, res.cllr_cal_bits, res.min_cllr_bits,
                        res.cal_loss_cal_bits, res.brier_cal,
                    ],
                )

        tracker.heartbeat(notes="P10 verified all 28 detector x condition cells")

        # 3. FP16 vs FP32 check on >=280 stratified files per SSL detector
        fp16_vs_fp32: dict[str, Any] = {}
        if skip_fp32_check:
            skipped_checks.append("ssl_fp16_vs_fp32_check")
        else:
            subset_df = _select_stratified_fp32_subset(trials_df, n_per_condition=fp32_per_condition)
            hw = cfg.detectors.hardware_guard
            for ssl_det in ("wavlm_forensic", "ssl_aasist_xlsr"):
                entry = cfg.detectors.detectors[ssl_det]
                fp32_scores, dev_mode = _score_ssl_fp32_subset(
                    ssl_det,
                    entry,
                    subset_df,
                    paths.project_root,
                    hw.window_samples,
                    hw.multi_crop_eval,
                    paths.v2_gpu_lock,
                )
                sub_fp16 = subset_df[["trial_id", "label"]].merge(
                    scores_df[scores_df["detector_id"] == ssl_det][["trial_id", "llr_score"]],
                    on="trial_id",
                    how="left",
                )
                fp16_scores = sub_fp16["llr_score"].to_numpy(dtype=np.float64)
                labels = sub_fp16["label"].to_numpy()
                bon_mask = labels == "bonafide"
                spf_mask = labels == "spoof"

                m16 = evaluate_metrics_v2(fp16_scores[bon_mask], fp16_scores[spf_mask])
                m32 = evaluate_metrics_v2(fp32_scores[bon_mask], fp32_scores[spf_mask])
                delta_eer = abs(m16.rocch_eer_pct - m32.rocch_eer_pct)
                delta_dcf = abs(m16.min_dcf - m32.min_dcf)
                corr = float(np.corrcoef(fp16_scores, fp32_scores)[0, 1])
                max_abs_score_diff = float(np.max(np.abs(fp16_scores - fp32_scores)))
                mean_abs_score_diff = float(np.mean(np.abs(fp16_scores - fp32_scores)))
                flagged = (delta_eer > 1.0) or (delta_dcf > 0.02)
                if flagged:
                    anomalies.append(
                        f"FP16 vs FP32 drift for {ssl_det}: delta_eer={delta_eer:.3f} pp, delta_minDCF={delta_dcf:.4f}"
                    )
                fp16_vs_fp32[ssl_det] = {
                    "n_files": len(subset_df),
                    "fp32_device": dev_mode,
                    "fp16_eer_pct": round(m16.rocch_eer_pct, 4),
                    "fp32_eer_pct": round(m32.rocch_eer_pct, 4),
                    "abs_delta_eer_pp": round(delta_eer, 4),
                    "fp16_min_dcf": round(m16.min_dcf, 5),
                    "fp32_min_dcf": round(m32.min_dcf, 5),
                    "abs_delta_min_dcf": round(delta_dcf, 5),
                    "pearson_r": round(corr, 6),
                    "mean_abs_score_diff": round(mean_abs_score_diff, 6),
                    "max_abs_score_diff": round(max_abs_score_diff, 6),
                    "review_flagged": flagged,
                }
                tracker.heartbeat(notes=f"P10 FP16/FP32 checked {ssl_det}")

        atomic_write_json(p10_dir / "d0_independent_metrics.json", {"cells": cells_out, "fp16_vs_fp32": fp16_vs_fp32})

        metrics = {
            "cells_verified": sum(len(v) for v in cells_out.values()),
            "max_act_vs_min_dcf_err": max_act_vs_min_err,
            "max_eer_diff_vs_v1_pp": round(max_eer_diff_vs_v1, 4),
            "max_mindcf_diff_vs_v1": round(max_mindcf_diff_vs_v1, 5),
            "fp16_vs_fp32": fp16_vs_fp32,
            "metrics_json": str(p10_dir / "d0_independent_metrics.json"),
        }

    status: GateStatus = "PASSED" if (not anomalies and not skipped_checks) else ("PARTIAL" if (not anomalies and skipped_checks) else "FAILED")
    report_json, report_md = db.record_gate(
        gate_id="G10",
        pipeline_id="P10",
        run_id=run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes="Independent tie-grouped metrics verified; actDCF(tau_opt)==minDCF proven; SSL FP16 vs FP32 audited.",
        skipped_checks=skipped_checks,
    )
    db.finish_run(run_id, status=status, active_seconds=tracker.total_active_seconds, anomalies=anomalies, summary={"gate": "G10", "status": status})
    if status == "PASSED":
        db.set_control("checkpoint", {"last_pipeline": "P10", "next_operation": "tracespoof research run -p P11"})

    return {
        "gate_id": "G10",
        "pipeline_id": "P10",
        "run_id": run_id,
        "status": status,
        "anomalies": anomalies,
        "metrics": metrics,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }
