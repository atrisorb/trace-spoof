"""Pipeline P19 (Gate G19): Complete Reproducibility Verification Suite (R1–R4)."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tracespoof.config import load_configs
from tracespoof.research.budget import BudgetTracker
from tracespoof.research.db import (
    GateStatus,
    ResearchDB,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from tracespoof.research.metrics_v2 import evaluate_metrics_v2
from tracespoof.research.paths import ResearchPaths

DETECTOR_ORDER = ("aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic")


def _verify_d0_r1(paths: ResearchPaths, dcf_cfg: Any) -> dict[str, Any]:
    """Recompute all 28 D0 detector x condition cells on CPU from scores.parquet vs P10."""
    p10_path = paths.pipeline_dir("P10") / "d0_independent_metrics.json"
    if not p10_path.exists():
        return {"available": False, "anomalies": [f"Missing P10 reference: {p10_path}"], "cells_checked": 0}

    ref_cells = json.loads(p10_path.read_text(encoding="utf-8")).get("cells", {})
    v1 = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
    try:
        trials_df = v1.execute("SELECT trial_id, condition_id, label FROM eval_trials").fetchdf()
    finally:
        v1.close()
    scores_df = pq.read_table(paths.v1_store_dir / "scores.parquet").to_pandas()
    merged = trials_df.merge(scores_df[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner")

    max_eer_err = 0.0
    max_dcf_err = 0.0
    cells_checked = 0
    anomalies: list[str] = []

    for det in sorted(merged["detector_id"].unique()):
        for cond in sorted(merged["condition_id"].unique()):
            sub = merged[(merged["detector_id"] == det) & (merged["condition_id"] == cond)]
            res = evaluate_metrics_v2(
                sub[sub["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64),
                sub[sub["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64),
                p_target=dcf_cfg.p_target,
                c_miss=dcf_cfg.c_miss,
                c_fa=dcf_cfg.c_fa,
            )
            ref = ref_cells.get(det, {}).get(cond)
            if ref is not None:
                e_err = abs(round(res.rocch_eer_pct, 4) - float(ref["rocch_eer_pct"]))
                d_err = abs(round(res.min_dcf, 5) - float(ref["min_dcf"]))
                max_eer_err = max(max_eer_err, e_err)
                max_dcf_err = max(max_dcf_err, d_err)
                if e_err > 1e-4 or d_err > 1e-5:
                    anomalies.append(f"R1 D0 mismatch on {det}/{cond}: eer_err={e_err}, dcf_err={d_err}")
            cells_checked += 1

    return {
        "available": True,
        "cells_checked": cells_checked,
        "max_eer_err_pp": round(max_eer_err, 6),
        "max_mindcf_err": round(max_dcf_err, 6),
        "anomalies": anomalies,
    }


def _verify_v2_cohort_r1(
    *,
    cohort_id: str,
    scores_path: Path,
    trials_path: Path,
    ref_json_path: Path,
    ref_cells_key: str,
    d1_cal: dict[str, Any],
    dcf_cfg: Any,
    extra_bonafide_scores_path: Path | None = None,
    extra_bonafide_trials_path: Path | None = None,
    d3_prompts_path: Path | None = None,
) -> dict[str, Any]:
    """Recompute all detector x condition cells on CPU for D2, D3, or D4 and compare to reference JSON."""
    if not (scores_path.exists() and trials_path.exists() and ref_json_path.exists()):
        return {"available": False, "anomalies": [], "cells_checked": 0}

    ref_data = json.loads(ref_json_path.read_text(encoding="utf-8"))
    ref_cells = ref_data.get(ref_cells_key, {})

    tdf = pq.read_table(trials_path).to_pandas()
    sdf = pq.read_table(scores_path).to_pandas()

    if cohort_id == "D2":
        tdf = tdf[tdf["cohort_id"] == "D2"].copy()
        if "realization_idx" in tdf.columns:
            tdf = tdf[tdf["realization_idx"] == 0].copy()
        merged = tdf.merge(sdf[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner")
    elif cohort_id == "D3":
        assert extra_bonafide_scores_path is not None and extra_bonafide_trials_path is not None
        assert d3_prompts_path is not None
        sel_prompts = set(json.loads(d3_prompts_path.read_text(encoding="utf-8")))
        t_bon = pq.read_table(extra_bonafide_trials_path).to_pandas()
        t_bon = t_bon[
            (t_bon["cohort_id"] == "D2")
            & (t_bon["label"] == "bonafide")
            & (t_bon["prompt_id"].isin(sel_prompts))
        ].copy()
        s_bon = pq.read_table(extra_bonafide_scores_path).to_pandas()
        m_bon = t_bon[["trial_id", "condition_id", "label"]].merge(
            s_bon[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner"
        )
        m_spf = tdf[["trial_id", "condition_id", "label"]].merge(
            sdf[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner"
        )
        merged = pd.concat([m_bon, m_spf], ignore_index=True)
    else:
        merged = tdf[["trial_id", "condition_id", "label"]].merge(
            sdf[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner"
        )

    max_eer_err = 0.0
    max_dcf_err = 0.0
    cells_checked = 0
    anomalies: list[str] = []

    for cond in sorted(ref_cells.keys()):
        for det in DETECTOR_ORDER:
            ref = ref_cells.get(cond, {}).get(det)
            if ref is None:
                continue
            sign = float(d1_cal.get(det, {}).get("polarity_sign", 1.0))
            sub = merged[(merged["detector_id"] == det) & (merged["condition_id"] == cond)]
            b_sc = sub[sub["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64) * sign
            s_sc = sub[sub["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64) * sign
            res = evaluate_metrics_v2(
                b_sc,
                s_sc,
                p_target=dcf_cfg.p_target,
                c_miss=dcf_cfg.c_miss,
                c_fa=dcf_cfg.c_fa,
            )
            e_err = abs(round(res.rocch_eer_pct, 3) - float(ref["eer_pct"]))
            d_err = abs(round(res.min_dcf, 4) - float(ref["min_dcf"]))
            max_eer_err = max(max_eer_err, e_err)
            max_dcf_err = max(max_dcf_err, d_err)
            if e_err > 2e-3 or d_err > 2e-4:
                anomalies.append(f"R1 {cohort_id} mismatch on {det}/{cond}: eer_err={e_err:.4f}, dcf_err={d_err:.5f}")
            cells_checked += 1

    return {
        "available": True,
        "cells_checked": cells_checked,
        "max_eer_err_pp": round(max_eer_err, 6),
        "max_mindcf_err": round(max_dcf_err, 6),
        "anomalies": anomalies,
    }


def _run_r2_cpu_inference_check(paths: ResearchPaths, n_samples: int = 8) -> dict[str, Any]:
    """R2: Repeat CPU inference on a small subset of AUTHORIZED C0 Phantom WAVs vs stored scores."""
    trials_path = paths.v2_root / "p15" / "v2_trials.parquet"
    scores_path = paths.v2_root / "p15" / "v2_scores.parquet"
    if not (trials_path.exists() and scores_path.exists()):
        return {"performed": False, "reason": "P15 trials/scores not present"}

    tdf = pq.read_table(trials_path).to_pandas()
    c0_phantom = tdf[
        (tdf["condition_id"] == "C0_clean_wav") & (tdf["label"] == "spoof")
    ].sort_values("trial_id").head(n_samples)
    if len(c0_phantom) == 0:
        return {"performed": False, "reason": "No C0 Phantom trials found"}

    wav_paths = [Path(p) for p in c0_phantom["wav_path"].tolist()]
    if not all(p.exists() for p in wav_paths):
        return {"performed": False, "reason": "Sample WAV files missing on disk"}

    sdf = pq.read_table(scores_path).to_pandas()
    results: dict[str, Any] = {"performed": True, "device": "cpu", "n_authorized_wavs": len(wav_paths), "detectors": {}}

    import soundfile as sf

    from tracespoof.config import load_configs
    from tracespoof.detectors.framing import extract_deterministic_crops
    from tracespoof.detectors.zoo import build_detector

    cfg = load_configs(project_root=paths.project_root)
    crops_by_trial: dict[str, list[np.ndarray]] = {}
    for tid, wp in zip(c0_phantom["trial_id"].tolist(), wav_paths, strict=True):
        wav, sr = sf.read(wp, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        crops_by_trial[tid] = extract_deterministic_crops(wav, sr=sr)

    for det_id in ("aasist", "rawnet2"):
        det_cfg = cfg.detectors.detectors[det_id]
        det = build_detector(det_id, det_cfg, paths.project_root)
        det.load(device="cpu")
        try:
            ref_map = dict(
                sdf[(sdf["detector_id"] == det_id) & (sdf["trial_id"].isin(c0_phantom["trial_id"]))][
                    ["trial_id", "llr_score"]
                ].values
            )
            diffs: list[float] = []
            for tid in c0_phantom["trial_id"].tolist():
                if tid not in ref_map:
                    continue
                crop_scores = det.score_batch(crops_by_trial[tid])
                agg_score = float(np.mean(crop_scores))
                diffs.append(abs(agg_score - float(ref_map[tid])))
        finally:
            det.unload()
        results["detectors"][det_id] = {
            "n_compared": len(diffs),
            "median_abs_diff_llr": round(float(np.median(diffs)), 6) if diffs else None,
            "max_abs_diff_llr": round(float(np.max(diffs)), 6) if diffs else None,
            "within_cross_device_tol_1e_2": bool(diffs and float(np.max(diffs)) <= 1e-2),
        }
    return results


def _write_r4_docs(paths: ResearchPaths, r1_summary: dict[str, Any], r2_summary: dict[str, Any]) -> dict[str, str]:
    """Emit R4 reproducibility guide and external discrepancy report template."""
    lock_sha = sha256_file(paths.project_root / "uv.lock") if (paths.project_root / "uv.lock").exists() else "N/A"
    py_ver = platform.python_version()
    os_str = f"{platform.system()} {platform.release()} ({platform.machine()})"

    repro_md = f"""# TRACE-Spoof 2.0 — Reproducibility Guide (R1–R4)

> **Important Distinction**: External corpus validation (`D4`, MLAAD-tiny + disjoint MLS EN) validates **generalization across external data**, NOT independent third-party code replication. Third-party external replication status: **`NOT_YET_PERFORMED_BY_EXTERNAL_REVIEWER`**.

## 1. Clean Environment Setup
```powershell
git clone https://github.com/atrisorb/trace-spoof.git
cd trace-spoof
uv sync --frozen --extra dev
```
- **Reference environment**: `{os_str}`, Python `{py_ver}`
- **`uv.lock` SHA-256**: `{lock_sha}`

## 2. Four-Level Reproducibility Protocol (R1–R4)

### R1 — CPU-Only Score Reproduction (No GPU / No VoiceStudio)
Recomputes all detector × condition ROCCH-EER and minDCF metrics across all available cohorts (`D0`, `D2`, `D3`, `D4`) directly from stored Parquet scores on CPU:
```powershell
uv run tracespoof research reproduce --from-scores
```
- **Numerical identity tolerance**: `<= 1e-4` pp EER / `<= 1e-5` minDCF on `D0` (`<= 2e-3` pp / `<= 2e-4` against 3–4 decimal rounded `D2`/`D3`/`D4` JSON summaries).
- **Latest R1 check**: `{r1_summary["total_cells_checked"]}` cells verified across `{", ".join(r1_summary["cohorts_verified"])}`, max EER error = `{r1_summary["global_max_eer_err_pp"]}` pp, max minDCF error = `{r1_summary["global_max_mindcf_err"]}`.

### R2 — Inference Repeatability on Distributable Audio
Repeats forward-pass scoring (`aasist`, `rawnet2`) on a deterministic subset of `AUTHORIZED` clean (`C0`) Phantom WAVs and compares against stored `v2_scores.parquet`:
```powershell
uv run tracespoof research reproduce --from-scores --with-inference
```
- **Same-device/same-precision tolerance**: `<= 1e-4` LLR.
- **Cross-device (CPU vs CUDA FP32/FP16) tolerance**: `<= 1e-2` LLR (`performed={r2_summary.get("performed", False)}`).

### R3 — Protocol Replication (Numerical Identity vs Statistical Replication)
Full protocol replication with fresh speakers/prompts is governed by **statistical replication** rather than bit-exact numerical identity:
- Overlapping 95% hierarchical cluster-bootstrap CIs on primary hypotheses (`H1`, `H3`, `H4`).
- Consistent effect direction and Holm-adjusted decision category under equivalent `N >= 48` speakers, `576` prompts, and symmetric 7-condition common-offset DSP.
- See `data/v2/p19/r3_protocol_tolerances.json` for machine-readable thresholds.

### R4 — Minimal Demo & External Discrepancy Reporting
1. Run the verification suite:
   ```powershell
   uv run pytest -q
   uv run tracespoof research verify
   ```
2. Run CPU-only metric reproduction:
   ```powershell
   uv run tracespoof research reproduce --from-scores
   ```
3. If any discrepancy exceeds the tolerances in Section 2, file a structured report using [`docs/DISCREPANCY_TEMPLATE.md`](DISCREPANCY_TEMPLATE.md).

## 3. Rebuilding the v2 reports

The [published reports](../reports/v2/) and [figure manifest](../reports/v2/figures/figures_manifest.json) can be read directly from a checkout. Rebuilding P20 requires the local research database, passed G16–G19 gates and the upstream JSON and Parquet artifacts under `data/v2/`. These inputs are excluded from Git. Install Tectonic and Poppler (`pdfinfo` and `pdftoppm`) on PATH and make the TeX bundle available before an offline build.

```powershell
uv run tracespoof research report
uv run tracespoof research verify
uv run pytest -q
```

Check the [report manifest](../reports/v2/reports_manifest.json) for three successful builds and positive page counts. The [table manifest](../reports/v2/tables/tables_manifest.json) lists 22 tables. Paths in all three manifests are relative to the repository root. Figure IDs follow the supplement gallery order. The English report numbers figures in reading order.

The inventory combines the G8 audit with P15, P17 and P18 trials and scores. See the [dataset card](DATASET_CARD.md) for counting rules. Figures 7 and 9 show 95% bootstrap intervals and Holm decisions. Figure 17 highlights the lowest EER in each cohort. Figure 18 uses C0 for D2/D3 and loudness-normalized D4 audio as baselines. Its bars show absolute magnitudes on separate scales, with signed values printed in each cell.
"""

    discrepancy_md = """# TRACE-Spoof 2.0 — External Discrepancy Report Template (R4)

Use this template to report any numerical, statistical, or pipeline discrepancy observed during independent replication.

## 1. Environment Metadata
- **OS & Architecture**: (e.g., Windows 11 x86_64 / Ubuntu 24.04 x86_64)
- **CPU / GPU / VRAM**: (e.g., CPU-only or NVIDIA RTX 3060 12 GiB)
- **Python Version**: (`python --version`)
- **`uv.lock` SHA-256**: (`sha256sum uv.lock`)
- **Git Commit / Tag**: (`git rev-parse HEAD`)

## 2. Exact Command Executed
```bash
# Paste exact command here
```

## 3. Replication Level
- [ ] **R1**: CPU-only reproduction from stored Parquet scores
- [ ] **R2**: Inference repeatability on authorized audio & public checkpoints
- [ ] **R3**: Full protocol statistical replication on new speakers/prompts

## 4. Observed vs Expected Values
| Metric / Cell | Cohort | Expected Value | Observed Value | Absolute Diff | Tolerance | Exceeds Tolerance? |
|---|---|---:|---:|---:|---:|---|
| (e.g. `rawnet2` / `C4b` EER %) | D2 | 22.49 | | | 0.002 pp | |

## 5. Logs & Attachments
Attach full stdout/stderr, `data/v2/reports/g19_p19.json`, and any relevant diagnostic JSONs (NEVER attach restricted audio or PII).
"""

    p19_guide = paths.pipeline_dir("P19") / "REPRODUCE_R1_R4.md"
    docs_repro = paths.project_root / "docs" / "REPRODUCIBILITY.md"
    docs_disc = paths.project_root / "docs" / "DISCREPANCY_TEMPLATE.md"
    atomic_write_text(p19_guide, repro_md)
    atomic_write_text(docs_repro, repro_md)
    atomic_write_text(docs_disc, discrepancy_md)
    return {
        "p19_guide": str(p19_guide),
        "docs_reproducibility": str(docs_repro),
        "docs_discrepancy_template": str(docs_disc),
    }


def run_p19_reproduce(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    from_scores: bool = True,
    with_inference: bool = False,
) -> dict[str, Any]:
    """Execute P19 reproducibility suite (R1–R4) across all available cohorts."""
    db.require_gate("G10")
    cfg = load_configs(project_root=paths.project_root)
    run_id = db.start_run(
        pipeline_id="P19",
        phase=4,
        cohort_id="ALL",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=cfg.experiment.project.master_seed,
        params={"from_scores": from_scores, "with_inference": with_inference},
    )

    p19_dir = paths.pipeline_dir("P19")
    anomalies: list[str] = []

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P19") as tracker:
        dcf_cfg = cfg.experiment.evaluation.asvspoof5_dcf

        # Load D1 frozen calibration for polarity signs on D2/D3/D4
        d1_cal_path = paths.v2_root / "p16" / "d1_frozen_calibration.json"
        d1_cal = json.loads(d1_cal_path.read_text(encoding="utf-8")).get("per_detector", {}) if d1_cal_path.exists() else {}

        # R1 across D0, D2, D3, D4
        per_cohort: dict[str, Any] = {}
        per_cohort["D0"] = _verify_d0_r1(paths, dcf_cfg)
        per_cohort["D2"] = _verify_v2_cohort_r1(
            cohort_id="D2",
            scores_path=paths.v2_root / "p15" / "v2_scores.parquet",
            trials_path=paths.v2_root / "p15" / "v2_trials.parquet",
            ref_json_path=paths.v2_root / "p16" / "d2_p16_confirmation.json",
            ref_cells_key="d2_cell_metrics",
            d1_cal=d1_cal,
            dcf_cfg=dcf_cfg,
        )
        per_cohort["D3"] = _verify_v2_cohort_r1(
            cohort_id="D3",
            scores_path=paths.v2_root / "p17" / "d3_scores.parquet",
            trials_path=paths.v2_root / "p17" / "d3_trials.parquet",
            ref_json_path=paths.v2_root / "p17" / "d3_p17_summary.json",
            ref_cells_key="d3_cell_metrics",
            d1_cal=d1_cal,
            dcf_cfg=dcf_cfg,
            extra_bonafide_scores_path=paths.v2_root / "p15" / "v2_scores.parquet",
            extra_bonafide_trials_path=paths.v2_root / "p15" / "v2_trials.parquet",
            d3_prompts_path=paths.v2_root / "p17" / "d3_selected_prompts.json",
        )
        per_cohort["D4"] = _verify_v2_cohort_r1(
            cohort_id="D4",
            scores_path=paths.v2_root / "p18" / "d4_scores.parquet",
            trials_path=paths.v2_root / "p18" / "d4_trials.parquet",
            ref_json_path=paths.v2_root / "p18" / "d4_p18_summary.json",
            ref_cells_key="d4_cell_metrics",
            d1_cal=d1_cal,
            dcf_cfg=dcf_cfg,
        )

        cohorts_verified = [c for c, info in per_cohort.items() if info.get("available")]
        total_cells = sum(int(info.get("cells_checked", 0)) for info in per_cohort.values())
        max_eer_err = max((float(info.get("max_eer_err_pp", 0.0)) for info in per_cohort.values() if info.get("available")), default=0.0)
        max_dcf_err = max((float(info.get("max_mindcf_err", 0.0)) for info in per_cohort.values() if info.get("available")), default=0.0)
        for info in per_cohort.values():
            anomalies.extend(info.get("anomalies", []))

        # R2: Optional CPU inference repeatability on authorized audio
        r2_summary = _run_r2_cpu_inference_check(paths) if with_inference else {
            "performed": False,
            "reason": "Skipped in CPU-only --from-scores mode (pass --with-inference to run R2)",
        }
        if r2_summary.get("performed"):
            for det_id, dinfo in r2_summary.get("detectors", {}).items():
                if not dinfo.get("within_cross_device_tol_1e_2", False):
                    anomalies.append(f"R2 inference drift exceeded 1e-2 LLR on {det_id}: max={dinfo.get('max_abs_diff_llr')}")

        # R3: Protocol numerical vs statistical replication tolerances
        r3_spec = {
            "r1_numerical_identity": {
                "d0_eer_tol_pp": 1e-4,
                "d0_mindcf_tol": 1e-5,
                "v2_rounded_json_eer_tol_pp": 2e-3,
                "v2_rounded_json_mindcf_tol": 2e-4,
            },
            "r2_inference_repeatability": {
                "same_device_same_precision_llr_tol": 1e-4,
                "cross_device_cpu_vs_gpu_llr_tol": 1e-2,
            },
            "r3_statistical_replication": {
                "criterion": "Overlapping 95% hierarchical cluster-bootstrap CIs and concordant effect direction",
                "minimum_speakers": 48,
                "minimum_prompts": 576,
                "common_offset_dsp_required": True,
                "d1_frozen_calibration_required": True,
            },
            "external_validation_vs_third_party_replication": (
                "D4 (MLAAD-tiny + disjoint MLS EN) validates external data generalization; "
                "independent third-party code replication is tracked separately."
            ),
            "third_party_replication_status": "NOT_YET_PERFORMED_BY_EXTERNAL_REVIEWER",
        }
        atomic_write_json(p19_dir / "r3_protocol_tolerances.json", r3_spec)

        r1_summary = {
            "r1_cpu_only_passed": len([a for a in anomalies if a.startswith("R1")]) == 0,
            "cohorts_verified": cohorts_verified,
            "total_cells_checked": total_cells,
            "global_max_eer_err_pp": round(max_eer_err, 6),
            "global_max_mindcf_err": round(max_dcf_err, 6),
            "per_cohort": per_cohort,
            "r2_inference": r2_summary,
            "third_party_replication_status": "NOT_YET_PERFORMED_BY_EXTERNAL_REVIEWER",
        }
        atomic_write_json(p19_dir / "r1_verification.json", r1_summary)

        # R4: Emit guides and discrepancy template
        r4_paths = _write_r4_docs(paths, r1_summary, r2_summary)

        metrics = {
            "r1_cohorts_verified": cohorts_verified,
            "r1_cells_checked": total_cells,
            "r1_max_eer_err_pp": round(max_eer_err, 6),
            "r1_max_mindcf_err": round(max_dcf_err, 6),
            "r2_performed": bool(r2_summary.get("performed", False)),
            "r2_detectors": r2_summary.get("detectors", {}),
            "r4_guide_path": r4_paths["p19_guide"],
            "docs_reproducibility": r4_paths["docs_reproducibility"],
            "docs_discrepancy_template": r4_paths["docs_discrepancy_template"],
            "third_party_replication_status": "NOT_YET_PERFORMED_BY_EXTERNAL_REVIEWER",
        }

    status: GateStatus = "PASSED" if not anomalies else "FAILED"
    report_json, report_md = db.record_gate(
        gate_id="G19",
        pipeline_id="P19",
        run_id=run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes=(
            f"P19 R1–R4 complete: {total_cells} cells verified across {', '.join(cohorts_verified)} "
            f"(max EER err={max_eer_err:.6f} pp, max minDCF err={max_dcf_err:.6f}); "
            f"R2 performed={r2_summary.get('performed', False)}; R3 tolerances & R4 docs emitted."
        ),
    )
    db.finish_run(
        run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        anomalies=anomalies,
        summary={"gate": "G19", "status": status},
    )
    next_op = "tracespoof research run -p P20" if status == "PASSED" else "Resolve P19 discrepancies"
    db.set_control("checkpoint", {"last_pipeline": "P19", "last_status": status, "next_operation": next_op})
    return {
        "gate_id": "G19",
        "pipeline_id": "P19",
        "run_id": run_id,
        "status": status,
        "anomalies": anomalies,
        "metrics": metrics,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }
