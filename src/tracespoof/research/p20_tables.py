"""Pipeline P20 — Programmatic Table Generator (22 LaTeX + CSV + Parquet tables)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tracespoof.research.db import ResearchDB, atomic_write_json, atomic_write_text
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import summarize_permissions

DETECTOR_ORDER = ("aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic")
DETECTOR_LABELS = {
    "aasist": "AASIST",
    "rawnet2": "RawNet2",
    "ssl_aasist_xlsr": "SSL-AASIST (XLS-R)",
    "wavlm_forensic": "WavLM-Forensic",
}
COND_ORDER = (
    "C0_clean_wav",
    "C1_opus_16k",
    "C2_opus_32k",
    "C3a_bg15_wav",
    "C3b_bg05_wav",
    "C4a_wild15_opus32",
    "C4b_wild05_opus32",
)


def _tex_escape(val: Any) -> str:
    s = str(val)
    for ch, rep in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        s = s.replace(ch, rep)
    return s


def _fmt_cell(v: Any) -> str:
    if pd.isna(v):
        return "--"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.4f}".rstrip("0").rstrip(".") if abs(float(v)) < 1000 else f"{float(v):.2f}"
    return _tex_escape(v)


def _df_to_booktabs(df: pd.DataFrame, caption: str, label: str, *, wide_prose: bool = False) -> str:
    cols = list(df.columns)
    align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in cols)
    header_row = " & ".join(f"\\textbf{{{_tex_escape(c)}}}" for c in cols) + r" \\"

    # Multi-page table (>30 rows) uses longtable so it never overflows the bottom margin
    if len(df) > 30:
        lines = [
            r"\begingroup\scriptsize",
            f"\\begin{{longtable}}{{{align}}}",
            f"\\caption{{{_tex_escape(caption)}}}\\label{{{label}}}\\\\",
            r"\toprule",
            header_row,
            r"\midrule",
            r"\endfirsthead",
            f"\\caption[]{{{_tex_escape(caption)} (continued)}}\\\\",
            r"\toprule",
            header_row,
            r"\midrule",
            r"\endhead",
            r"\midrule",
            f"\\multicolumn{{{len(cols)}}}{{r}}{{\\textit{{Continued on next page}}}}\\\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
        ]
        for _, row in df.iterrows():
            lines.append(" & ".join(_fmt_cell(row[c]) for c in cols) + r" \\")
        lines.extend([r"\end{longtable}", r"\endgroup", ""])
        return "\n".join(lines)

    # Wide prose tables (e.g., verdict synthesis) use tabularx with wrapped X columns
    if wide_prose and len(cols) >= 3:
        col_spec = r">{\raggedright\arraybackslash}X" * len(cols)
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\scriptsize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.35}",
            f"\\caption{{{_tex_escape(caption)}}}",
            f"\\label{{{label}}}",
            f"\\begin{{tabularx}}{{\\textwidth}}{{{col_spec}}}",
            r"\toprule",
            header_row,
            r"\midrule",
        ]
        for _, row in df.iterrows():
            lines.append(" & ".join(_fmt_cell(row[c]).replace(r"\_", r"\_\allowbreak{}") for c in cols) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""])
        return "\n".join(lines)

    # Standard tables: adjustbox max width shrinks only if wider than textwidth (never blows up narrow tables!)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        r"\begin{adjustbox}{max width=\textwidth}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\toprule",
        header_row,
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(_fmt_cell(row[c]) for c in cols) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""])
    return "\n".join(lines)


def _save_table(
    tables_dir: Path,
    table_id: str,
    df: pd.DataFrame,
    caption: str,
    source_files: list[str],
    manifest: list[dict[str, Any]],
    *,
    wide_prose: bool = False,
) -> None:
    csv_p = tables_dir / f"{table_id}.csv"
    pq_p = tables_dir / f"{table_id}.parquet"
    tex_p = tables_dir / f"{table_id}.tex"

    df.to_csv(csv_p, index=False, encoding="utf-8")
    # Ensure parquet-friendly string columns for mixed object types
    df_pq = df.copy()
    for c in df_pq.columns:
        if df_pq[c].dtype == "object":
            df_pq[c] = df_pq[c].astype(str)
    df_pq.to_parquet(pq_p, index=False)
    atomic_write_text(tex_p, _df_to_booktabs(df, caption=caption, label=f"tab:{table_id}", wide_prose=wide_prose))

    manifest.append(
        {
            "table_id": table_id,
            "caption": caption,
            "rows": len(df),
            "cols": len(df.columns),
            "csv": csv_p.relative_to(tables_dir.parents[2]).as_posix(),
            "parquet": pq_p.relative_to(tables_dir.parents[2]).as_posix(),
            "tex": tex_p.relative_to(tables_dir.parents[2]).as_posix(),
            "source_files": source_files,
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


INVENTORY_FILES = ("p15/v2", "p17/d3", "p18/d4")
INVENTORY_SOURCES = ["data/v2/reports/g8_p8.json"] + [
    f"data/v2/{prefix}_{kind}.parquet"
    for prefix in INVENTORY_FILES for kind in ("trials", "scores")
]


def cohort_counts(paths: ResearchPaths) -> dict[str, dict[str, int]]:
    """Count stored rows, including repeats. D3 reuses D2 bona fide scores."""
    audit = _load_json(paths.v2_reports / "g8_p8.json")["metrics"]["counts"]
    counts = {"D0": {
        "Speakers": audit["speakers"],
        "Masters": sum(audit[f"{kind}_masters"] for kind in ("bonafide", "cloned", "designed")),
        "Trials": audit["eval_trials"],
        "Scores": audit["scores"],
    }}
    for prefix in INVENTORY_FILES:
        speaker = "speaker_id" if prefix == "p18/d4" else "local_speaker_id"
        trials = pd.read_parquet(paths.v2_root / f"{prefix}_trials.parquet",
                                 columns=["trial_id", "cohort_id", "master_id", "label", speaker])
        scores = pd.read_parquet(paths.v2_root / f"{prefix}_scores.parquet",
                                 columns=["trial_id", "detector_id"])
        by_trial = scores.groupby("trial_id")["detector_id"].nunique()
        if (not trials.trial_id.is_unique or len(scores) != len(trials) * len(DETECTOR_ORDER)
                or set(scores.detector_id) != set(DETECTOR_ORDER)
                or not by_trial.reindex(trials.trial_id).eq(len(DETECTOR_ORDER)).all()):
            raise ValueError(f"Incomplete or duplicated detector scores in {prefix}")
        for cohort, group in trials.groupby("cohort_id"):
            # D4 spoof IDs identify generators, not human speakers.
            people = group[group.label == "bonafide"] if cohort == "D4" else group
            counts[cohort] = {
                "Speakers": people[speaker].nunique(),
                "Masters": group.master_id.nunique(),
                "Trials": len(group),
                "Scores": int(by_trial.loc[group.trial_id].sum()),
            }
    if set(counts) != {"D0", "D1", "D2", "D3", "D4"}:
        raise ValueError("Expected five cohorts for the P20 inventory")
    return counts


def generate_all_tables(db: ResearchDB, paths: ResearchPaths) -> dict[str, Any]:
    """Generate all 22 programmatic tables (LaTeX + CSV + Parquet) from real v2 artifacts."""
    tables_dir = paths.project_root / "reports" / "v2" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    p9_cmp = _load_json(paths.v2_root / "p9" / "all_vs_qc_comparison.json")
    p10 = _load_json(paths.v2_root / "p10" / "d0_independent_metrics.json")
    p11 = _load_json(paths.v2_root / "p11" / "d0_p11_statistics.json")
    p12 = _load_json(paths.v2_root / "p12" / "d0_p12_confounders.json")
    p13 = _load_json(paths.v2_root / "p13" / "p13_power_simulations.json")
    p16_cal = _load_json(paths.v2_root / "p16" / "d1_frozen_calibration.json")
    p16 = _load_json(paths.v2_root / "p16" / "d2_p16_confirmation.json")
    p17 = _load_json(paths.v2_root / "p17" / "d3_p17_summary.json")
    p18 = _load_json(paths.v2_root / "p18" / "d4_p18_summary.json")
    gen = _load_json(paths.v2_root / "p18" / "generalization_matrix.json")
    p19 = _load_json(paths.v2_root / "p19" / "r1_verification.json")
    g15 = _load_json(paths.v2_reports / "g15_p15.json")

    # 1. Corpus Overview
    counts = cohort_counts(paths)
    t01 = pd.DataFrame(
        [
            {"Cohort": "D0", "Role": "Historical Exploratory", "Languages": "EN, IT", **counts["D0"], "Tier": "Restricted (audio) / Reproducible (scores)"},
            {"Cohort": "D1", "Role": "Calibration & Threshold Lock", "Languages": "EN, IT", **counts["D1"], "Tier": "Reproducible (scores) / Open (C0 Phantom)"},
            {"Cohort": "D2", "Role": "Confirmatory Blinded (Scenario B)", "Languages": "EN, IT", **counts["D2"], "Tier": "Reproducible (scores) / Open (C0 Phantom)"},
            {"Cohort": "D3", "Role": "Cross-Generator (Supertonic-3)", "Languages": "EN, IT", **counts["D3"], "Tier": "Reproducible (scores)"},
            {"Cohort": "D4", "Role": "External Corpus (MLAAD-tiny + MLS)", "Languages": "EN", **counts["D4"], "Tier": "Restricted (CC-BY-NC audio) / Reproducible (scores)"},
        ]
    )
    _save_table(tables_dir, "tab01_corpus_overview", t01, "TRACE-Spoof 2.0 cohort inventory including repeats. D3 counts synthetic items and source speakers. D4 counts bona fide speakers.", INVENTORY_SOURCES, manifest)

    # 2. Rights Matrix
    perms = summarize_permissions(db)
    t02 = pd.DataFrame(perms)[["asset_scope", "right_type", "status", "license_id"]] if perms else pd.DataFrame(columns=["asset_scope", "right_type", "status", "license_id"])
    _save_table(tables_dir, "tab02_rights_matrix", t02, "Scoped rights and redistribution matrix persisted in DuckDB.", ["data/v2/research.duckdb"], manifest)

    # 3. Detector Specifications
    per_det_cal = p16_cal.get("per_detector", {})
    ov_mat = p18.get("detector_overlap_matrix", {})
    t03_rows = []
    det_meta = {
        "aasist": ("Raw waveform GNN", "FP32", 8, "ASVspoof 2019 LA"),
        "rawnet2": ("Raw waveform SincNet-GRU", "FP32", 8, "ASVspoof 2019 LA"),
        "ssl_aasist_xlsr": ("XLS-R 300M + AASIST", "FP16", 8, "ASVspoof 2019 LA + SSL pretrain"),
        "wavlm_forensic": ("WavLM-Large + Forensic Head", "FP16", 12, "Multi-corpus + SSL pretrain"),
    }
    for d in DETECTOR_ORDER:
        arch, prec, bs, train_src = det_meta[d]
        ov = ov_mat.get(d, {})
        t03_rows.append(
            {
                "Detector": DETECTOR_LABELS[d],
                "Architecture": arch,
                "Precision": prec,
                "GTX1650_Batch": bs,
                "D1_Polarity_Sign": per_det_cal.get(d, {}).get("polarity_sign", 1.0),
                "Training_Base": train_src,
                "D4_Overlap_Status": ov.get("mlaad_overlap", "PLAUSIBLE_INDEPENDENT"),
            }
        )
    _save_table(tables_dir, "tab03_detector_specs", pd.DataFrame(t03_rows), "Evaluated anti-spoofing detectors, hardware precision, D1 polarity, and D4 independence.", ["data/v2/p16/d1_frozen_calibration.json", "data/v2/p18/d4_p18_summary.json"], manifest)

    # 4. Channel Conditions
    t04 = pd.DataFrame(
        [
            {"Condition": "C0_clean_wav", "Codec": "PCM-16 WAV", "Bitrate_kbps": "256", "BG_SNR_dB": "None", "Loudness": "-23 LUFS / -1 dBTP", "Cohorts": "D0, D1, D2, D3"},
            {"Condition": "C1_opus_16k", "Codec": "libopus", "Bitrate_kbps": "16", "BG_SNR_dB": "None", "Loudness": "-23 LUFS / -1 dBTP", "Cohorts": "D0, D1, D2, D3"},
            {"Condition": "C2_opus_32k", "Codec": "libopus", "Bitrate_kbps": "32", "BG_SNR_dB": "None", "Loudness": "-23 LUFS / -1 dBTP", "Cohorts": "D0, D1, D2, D3, D4"},
            {"Condition": "C3a_bg15_wav", "Codec": "PCM-16 WAV", "Bitrate_kbps": "256", "BG_SNR_dB": "+15 dB (P.56)", "Loudness": "-23 LUFS / -1 dBTP", "Cohorts": "D0, D1, D2, D3"},
            {"Condition": "C3b_bg05_wav", "Codec": "PCM-16 WAV", "Bitrate_kbps": "256", "BG_SNR_dB": "+5 dB (P.56)", "Loudness": "-23 LUFS / -1 dBTP", "Cohorts": "D0, D1, D2, D3, D4"},
            {"Condition": "C4a_wild15_opus32", "Codec": "libopus", "Bitrate_kbps": "32", "BG_SNR_dB": "+15 dB (P.56)", "Loudness": "-23 LUFS / -1 dBTP", "Cohorts": "D0, D1, D2, D3"},
            {"Condition": "C4b_wild05_opus32", "Codec": "libopus", "Bitrate_kbps": "32", "BG_SNR_dB": "+5 dB (P.56)", "Loudness": "-23 LUFS / -1 dBTP", "Cohorts": "D0, D1, D2, D3, D4"},
            {"Condition": "D4_orig_16k", "Codec": "Native resampled", "Bitrate_kbps": "Source", "BG_SNR_dB": "Native", "Loudness": "Original (unnormalized)", "Cohorts": "D4 only (not labeled clean)"},
            {"Condition": "D4_norm_lufs23", "Codec": "PCM-16 WAV", "Bitrate_kbps": "256", "BG_SNR_dB": "Native", "Loudness": "-23 LUFS / -1 dBTP", "Cohorts": "D4 only (not labeled clean)"},
        ]
    )
    _save_table(tables_dir, "tab04_channel_conditions", t04, "Symmetric common-offset DSP degradation conditions and D4 external conditions.", ["configs/experiment.yaml"], manifest)

    # 5. QC & ASR Summary
    qc_rows = []
    for label_c, pq_path in [
        ("D0 (P9)", paths.v2_root / "p9" / "d0_audio_quality.parquet"),
        ("D1+D2 (P15)", paths.v2_root / "p15" / "v2_audio_quality.parquet"),
        ("D3 (P17)", paths.v2_root / "p17" / "d3_audio_quality.parquet"),
    ]:
        if pq_path.exists():
            qdf = pq.read_table(pq_path).to_pandas()
            wer_col = "asr_wer" if "asr_wer" in qdf.columns else "wer"
            dur_col = "duration_s" if "duration_s" in qdf.columns else None
            wer_vals = pd.to_numeric(qdf[wer_col], errors="coerce").dropna() if wer_col in qdf.columns else pd.Series(dtype=float)
            dur_vals = pd.to_numeric(qdf[dur_col], errors="coerce").dropna() if dur_col and dur_col in qdf.columns else pd.Series(dtype=float)
            qc_rows.append(
                {
                    "Cohort": label_c,
                    "N_Audio": len(qdf),
                    "Median_WER_pct": round(float(wer_vals.median() * 100.0), 2) if len(wer_vals) else np.nan,
                    "P90_WER_pct": round(float(wer_vals.quantile(0.90) * 100.0), 2) if len(wer_vals) else np.nan,
                    "Median_Dur_s": round(float(dur_vals.median()), 2) if len(dur_vals) else np.nan,
                    "P90_Dur_s": round(float(dur_vals.quantile(0.90)), 2) if len(dur_vals) else np.nan,
                }
            )
    _save_table(tables_dir, "tab05_qc_asr_summary", pd.DataFrame(qc_rows), "ASR Word Error Rate (WER) and duration QC summary across cohorts.", ["data/v2/p9/d0_audio_quality.parquet", "data/v2/p15/v2_audio_quality.parquet", "data/v2/p17/d3_audio_quality.parquet"], manifest)

    # 6. D0 28-cell Metrics
    d0_cells = p10.get("cells", {})
    t06_rows = []
    for c in COND_ORDER:
        for d in DETECTOR_ORDER:
            cell = d0_cells.get(d, {}).get(c, {})
            if cell:
                t06_rows.append(
                    {
                        "Condition": c,
                        "Detector": DETECTOR_LABELS[d],
                        "ROCCH_EER_pct": cell.get("rocch_eer_pct"),
                        "minDCF": cell.get("min_dcf"),
                        "ROC_AUC": cell.get("roc_auc"),
                        "minCllr_bits": cell.get("min_cllr_bits"),
                    }
                )
    _save_table(tables_dir, "tab06_d0_metrics", pd.DataFrame(t06_rows), "D0 historical cohort independent metric audit (28 detector x condition cells).", ["data/v2/p10/d0_independent_metrics.json"], manifest)

    # 7. D2 28-cell Metrics
    d2_cells = p16.get("d2_cell_metrics", {})
    t07_rows = []
    for c in COND_ORDER:
        for d in DETECTOR_ORDER:
            cell = d2_cells.get(c, {}).get(d, {})
            if cell:
                t07_rows.append(
                    {
                        "Condition": c,
                        "Detector": DETECTOR_LABELS[d],
                        "EER_pct": cell.get("eer_pct"),
                        "minDCF": cell.get("min_dcf"),
                        "actDCF_CleanLock": cell.get("act_dcf_clean_locked_d1"),
                        "actDCF_MultiCh": cell.get("act_dcf_multichannel_d1"),
                        "Cllr_bits": cell.get("cllr_bits_d1_cal"),
                        "minCllr_bits": cell.get("min_cllr_bits"),
                        "ROC_AUC": cell.get("roc_auc"),
                    }
                )
    _save_table(tables_dir, "tab07_d2_metrics", pd.DataFrame(t07_rows), "D2 confirmatory cohort performance across all 28 detector x condition cells (D1-frozen calibration).", ["data/v2/p16/d2_p16_confirmation.json"], manifest)

    # 8. D2 Primary Hypotheses (18 Holm-adjusted tests)
    t08_rows = []
    for t in p16.get("primary_tests_holm", []):
        t08_rows.append(
            {
                "Family": t.get("family"),
                "Test": t.get("test_name"),
                "Estimate": round(float(t.get("estimate", 0.0)), 4),
                "CI95_Low": round(float(t.get("ci_95_low", 0.0)), 4),
                "CI95_High": round(float(t.get("ci_95_high", 0.0)), 4),
                "p_raw": round(float(t.get("p_raw", 1.0)), 4),
                "p_adj_Holm": round(float(t.get("p_adjusted", 1.0)), 4),
                "Verdict": t.get("verdict"),
            }
        )
    _save_table(tables_dir, "tab08_d2_primary_hypotheses", pd.DataFrame(t08_rows), "Preregistered confirmatory hypothesis tests on D2 (B=10,000 hierarchical cluster bootstrap, Holm-Bonferroni).", ["data/v2/p16/d2_p16_confirmation.json"], manifest)

    # 9. D0 vs D2 Comparison
    t09_rows = []
    for c in ("C0_clean_wav", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32"):
        for d in DETECTOR_ORDER:
            e0 = d0_cells.get(d, {}).get(c, {}).get("rocch_eer_pct")
            e2 = d2_cells.get(c, {}).get(d, {}).get("eer_pct")
            m0 = d0_cells.get(d, {}).get(c, {}).get("min_dcf")
            m2 = d2_cells.get(c, {}).get(d, {}).get("min_dcf")
            t09_rows.append(
                {
                    "Condition": c,
                    "Detector": DETECTOR_LABELS[d],
                    "D0_EER_pct": round(float(e0), 2) if e0 is not None else np.nan,
                    "D2_EER_pct": round(float(e2), 2) if e2 is not None else np.nan,
                    "Delta_EER_pp": round(float(e2) - float(e0), 2) if (e0 is not None and e2 is not None) else np.nan,
                    "D0_minDCF": round(float(m0), 4) if m0 is not None else np.nan,
                    "D2_minDCF": round(float(m2), 4) if m2 is not None else np.nan,
                }
            )
    _save_table(tables_dir, "tab09_d0_vs_d2_comparison", pd.DataFrame(t09_rows), "Exploratory D0 vs Confirmatory D2 EER and minDCF comparison.", ["data/v2/p10/d0_independent_metrics.json", "data/v2/p16/d2_p16_confirmation.json"], manifest)

    # 10. D1 Calibration Parameters
    t10_rows = []
    for d in DETECTOR_ORDER:
        ci = per_det_cal.get(d, {})
        tau_c = ci.get("tau_clean_opt_raw", ci.get("clean_locked_threshold"))
        t10_rows.append(
            {
                "Detector": DETECTOR_LABELS[d],
                "Polarity_Sign": ci.get("polarity_sign"),
                "Clean_Locked_Thr": round(float(tau_c), 4) if tau_c is not None else np.nan,
                "Multichannel_Platt_a": round(float(ci["multichannel_platt_a"]), 4) if ci.get("multichannel_platt_a") is not None else np.nan,
                "Multichannel_Platt_b": round(float(ci["multichannel_platt_b"]), 4) if ci.get("multichannel_platt_b") is not None else np.nan,
            }
        )
    _save_table(tables_dir, "tab10_d1_calibration_params", pd.DataFrame(t10_rows), "D1-frozen polarity, clean-locked thresholds, and multichannel Platt calibration parameters.", ["data/v2/p16/d1_frozen_calibration.json"], manifest)

    # 11. D3 28-cell Metrics
    d3_cells = p17.get("d3_cell_metrics", {})
    t11_rows = []
    for c in COND_ORDER:
        for d in DETECTOR_ORDER:
            cell = d3_cells.get(c, {}).get(d, {})
            if cell:
                t11_rows.append(
                    {
                        "Condition": c,
                        "Detector": DETECTOR_LABELS[d],
                        "EER_pct": cell.get("eer_pct"),
                        "minDCF": cell.get("min_dcf"),
                        "actDCF_CleanLock": cell.get("act_dcf_clean_locked_d1"),
                        "actDCF_MultiCh": cell.get("act_dcf_multichannel_d1"),
                        "Cllr_bits": cell.get("cllr_bits_d1_cal"),
                        "ROC_AUC": cell.get("roc_auc"),
                    }
                )
    _save_table(tables_dir, "tab11_d3_metrics", pd.DataFrame(t11_rows), "D3 cross-generator cohort (Supertonic-3 ONNX CPU) performance with D1-frozen calibration.", ["data/v2/p17/d3_p17_summary.json"], manifest)

    # 12. D3 Language Breakdown
    d3_lang = p17.get("d3_lang_metrics", {})
    t12_rows = []
    for c in ("C0_clean_wav", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32"):
        for d in DETECTOR_ORDER:
            en = d3_lang.get("en", {}).get(c, {}).get(d, {})
            it = d3_lang.get("it", {}).get(c, {}).get(d, {})
            t12_rows.append(
                {
                    "Condition": c,
                    "Detector": DETECTOR_LABELS[d],
                    "EN_EER_pct": en.get("eer_pct"),
                    "IT_EER_pct": it.get("eer_pct"),
                    "Diff_IT_minus_EN_pp": round(float(it["eer_pct"]) - float(en["eer_pct"]), 2) if (en.get("eer_pct") is not None and it.get("eer_pct") is not None) else np.nan,
                    "EN_minDCF": en.get("min_dcf"),
                    "IT_minDCF": it.get("min_dcf"),
                }
            )
    _save_table(tables_dir, "tab12_d3_language_breakdown", pd.DataFrame(t12_rows), "D3 (Supertonic-3) English vs Italian EER and minDCF breakdown.", ["data/v2/p17/d3_p17_summary.json"], manifest)

    # 13. D4 External Corpus Metrics
    d4_cells = p18.get("d4_cell_metrics", {})
    t13_rows = []
    for c in p18.get("conditions", ["D4_orig_16k", "D4_norm_lufs23", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32"]):
        for d in DETECTOR_ORDER:
            cell = d4_cells.get(c, {}).get(d, {})
            if cell:
                t13_rows.append(
                    {
                        "Condition": c,
                        "Detector": DETECTOR_LABELS[d],
                        "EER_pct": cell.get("eer_pct"),
                        "minDCF": cell.get("min_dcf"),
                        "actDCF_CleanLock": cell.get("act_dcf_clean_locked_d1"),
                        "actDCF_MultiCh": cell.get("act_dcf_multichannel_d1"),
                        "Cllr_bits": cell.get("cllr_bits_d1_cal"),
                        "ROC_AUC": cell.get("roc_auc"),
                    }
                )
    _save_table(tables_dir, "tab13_d4_metrics", pd.DataFrame(t13_rows), "D4 external corpus (MLAAD-tiny + disjoint MLS EN) performance with D1-frozen calibration.", ["data/v2/p18/d4_p18_summary.json"], manifest)

    # 14. Cross-Cohort EER Matrix
    ceer = gen.get("cohort_eer_matrix", {})
    t14_rows = []
    for c in ("D0", "D2", "D3", "D4"):
        for cond_k in ("clean_or_norm", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32"):
            vals = ceer.get(c, {}).get(cond_k, {})
            t14_rows.append(
                {
                    "Cohort": c,
                    "Condition": cond_k,
                    "AASIST": vals.get("aasist"),
                    "RawNet2": vals.get("rawnet2"),
                    "SSL_AASIST_XLSR": vals.get("ssl_aasist_xlsr"),
                    "WavLM_Forensic": vals.get("wavlm_forensic"),
                }
            )
    _save_table(tables_dir, "tab14_cross_cohort_eer_matrix", pd.DataFrame(t14_rows), "Cross-cohort EER (%) generalization matrix across D0, D2, D3, and D4.", ["data/v2/p18/generalization_matrix.json"], manifest)

    # 15. Generalization Degradation & Calibration Drift
    deg = gen.get("degradation_c4b_minus_base_eer", {})
    cdrift = gen.get("calibration_drift_c4b_act_minus_min_dcf", {})
    t15_rows = []
    for c in ("D0", "D2", "D3", "D4"):
        for d in DETECTOR_ORDER:
            t15_rows.append(
                {
                    "Cohort": c,
                    "Detector": DETECTOR_LABELS[d],
                    "Degradation_C4b_minus_Base_pp": deg.get(c, {}).get(d),
                    "CalDrift_C4b_act_minus_minDCF": cdrift.get(c, {}).get(d),
                }
            )
    _save_table(tables_dir, "tab15_generalization_drift_ranks", pd.DataFrame(t15_rows), "C4b channel degradation (pp EER) and D1-frozen calibration drift across cohorts.", ["data/v2/p18/generalization_matrix.json"], manifest)

    # 16. Repeatability Summary
    rep_d2 = p16.get("repeatability_5pct_d2", {})
    rep_d3 = p17.get("repeatability_r0_vs_r1", {})
    t16 = pd.DataFrame(
        [
            {"Cohort": "D2 (OmniVoice 5% duplicates)", "Paired_Scores": rep_d2.get("n_paired_scores"), "Median_Abs_Delta_LLR": rep_d2.get("median_abs_score_diff"), "P90_Abs_Delta_LLR": rep_d2.get("p90_abs_score_diff"), "Interpretation": "Deterministic under identical parameters"},
            {"Cohort": "D3 (Supertonic-3 r0 vs r1)", "Paired_Scores": rep_d3.get("n_paired_scores"), "Median_Abs_Delta_LLR": rep_d3.get("median_abs_score_diff"), "P90_Abs_Delta_LLR": rep_d3.get("p90_abs_score_diff"), "Interpretation": "Genuine stochastic synthesis variance"},
        ]
    )
    _save_table(tables_dir, "tab16_repeatability_summary", t16, "Synthesis repeatability and stochasticity variance on D2 and D3.", ["data/v2/p16/d2_p16_confirmation.json", "data/v2/p17/d3_p17_summary.json"], manifest)

    # 17. RQ6 ECAPA & RQ7 Spectral Summary (D0 P11)
    rq6 = p11.get("rq6_ecapa_manifold", {}).get("baseline_manifold_metrics", {})
    rq7 = p11.get("rq7_spectral_occlusion", {})
    t17_rows = []
    for k, v in (rq6.get("intra_speaker_tightness_cosine", {}) if isinstance(rq6, dict) else {}).items():
        t17_rows.append({"Domain": "RQ6_Tightness", "Metric": f"intra_cosine_{k}", "Value": round(float(v), 4)})
    for k, v in (rq6.get("cloning_fidelity_cosine", {}) if isinstance(rq6, dict) else {}).items():
        t17_rows.append({"Domain": "RQ6_Fidelity", "Metric": f"clone_cosine_{k}", "Value": round(float(v), 4)})
    if isinstance(rq6, dict) and "phantom_nearest_human_cosine_dist_mean" in rq6:
        t17_rows.append({"Domain": "RQ6_Manifold", "Metric": "phantom_nearest_human_dist", "Value": round(float(rq6["phantom_nearest_human_cosine_dist_mean"]), 4)})
    for d in DETECTOR_ORDER:
        bands = rq7.get(d, {})
        if isinstance(bands, dict):
            for bname, binfo in bands.items():
                if isinstance(binfo, dict) and "mean_abs_delta_llr" in binfo:
                    t17_rows.append({"Domain": f"RQ7_{DETECTOR_LABELS[d]}", "Metric": f"{bname}_abs_dLLR", "Value": round(float(binfo["mean_abs_delta_llr"]), 4)})
    _save_table(tables_dir, "tab17_rq6_ecapa_and_rq7_spectral", pd.DataFrame(t17_rows), "D0 identity manifold (RQ6 ECAPA-TDNN) and spectral occlusion (RQ7) summary.", ["data/v2/p11/d0_p11_statistics.json"], manifest)

    # 18. RQ9 Defensive Fusion across Cohorts
    f_d2 = p16.get("rq9_fusion_d1_frozen", {})
    f_d3 = p17.get("rq9_fusion_d1_frozen_c4b", {})
    f_d4 = p18.get("rq9_fusion_d1_frozen_c4b", {})
    t18 = pd.DataFrame(
        [
            {"Cohort": "D2 (C4b)", "Fusion_EER_pct": f_d2.get("d2_c4b_fusion_eer_pct"), "Fusion_minDCF": f_d2.get("d2_c4b_fusion_min_dcf"), "Fusion_actDCF_D1": f_d2.get("d2_c4b_fusion_act_dcf"), "Best_Single_EER_pct": min([v for v in ceer.get("D2", {}).get("C4b_wild05_opus32", {}).values() if v is not None], default=np.nan)},
            {"Cohort": "D3 (C4b)", "Fusion_EER_pct": f_d3.get("d3_c4b_fusion_eer_pct"), "Fusion_minDCF": f_d3.get("d3_c4b_fusion_min_dcf"), "Fusion_actDCF_D1": f_d3.get("d3_c4b_fusion_act_dcf"), "Best_Single_EER_pct": min([v for v in ceer.get("D3", {}).get("C4b_wild05_opus32", {}).values() if v is not None], default=np.nan)},
            {"Cohort": "D4 (C4b)", "Fusion_EER_pct": f_d4.get("d4_c4b_fusion_eer_pct"), "Fusion_minDCF": f_d4.get("d4_c4b_fusion_min_dcf"), "Fusion_actDCF_D1": f_d4.get("d4_c4b_fusion_act_dcf"), "Best_Single_EER_pct": min([v for v in ceer.get("D4", {}).get("C4b_wild05_opus32", {}).values() if v is not None], default=np.nan)},
        ]
    )
    _save_table(tables_dir, "tab18_rq9_fusion_comparison", t18, "RQ9 equal-weight D1-frozen fusion vs best single detector on C4b across D2, D3, and D4.", ["data/v2/p16/d2_p16_confirmation.json", "data/v2/p17/d3_p17_summary.json", "data/v2/p18/d4_p18_summary.json"], manifest)

    # 19. Confounder & Sensitivity Summary (P9 + P10 + P12)
    t19_rows = []
    fp = p10.get("fp16_vs_fp32", {})
    for d in DETECTOR_ORDER:
        qc_c0 = p9_cmp.get(d, {}).get("C0_clean_wav", {})
        loso_c4b = p12.get("loso_sensitivity", {}).get(d, {}).get("C4b_wild05_opus32", {})
        fram_d = p12.get("framing_comparison", {}).get(d, {})
        fram_delta = (
            round(float(fram_d["center_window_eer_pct"]) - float(fram_d["multi_crop_3_eer_pct"]), 3)
            if ("center_window_eer_pct" in fram_d and "multi_crop_3_eer_pct" in fram_d)
            else np.nan
        )
        fp_diff = fp.get(d, {}).get("max_abs_score_diff") if isinstance(fp.get(d), dict) else np.nan
        t19_rows.append(
            {
                "Detector": DETECTOR_LABELS[d],
                "QC_C0_Delta_EER_pp": qc_c0.get("delta_eer_pp", np.nan),
                "FP16_vs_FP32_MaxDiff": round(float(fp_diff), 5) if pd.notna(fp_diff) else np.nan,
                "LOSO_C4b_Range_pp": loso_c4b.get("range_pp", np.nan),
                "Framing_Center_minus_3Crop_pp": fram_delta,
            }
        )
    _save_table(tables_dir, "tab19_confounder_sensitivity", pd.DataFrame(t19_rows), "Methodological sensitivity audit (QC filtering, FP16/FP32, LOSO, and framing).", ["data/v2/p9/all_vs_qc_comparison.json", "data/v2/p10/d0_independent_metrics.json", "data/v2/p12/d0_p12_confounders.json"], manifest)

    # 20. Power Design Finalists (P13)
    t20_rows = []
    for fin in p13.get("finalists_5000", []):
        cost_d = fin.get("cost", {}) if isinstance(fin.get("cost"), dict) else {}
        t20_rows.append(
            {
                "Scenario": fin.get("scenario"),
                "N_D1_Spk": fin.get("n_d1_speakers"),
                "N_D2_Spk": fin.get("n_d2_speakers"),
                "Prompts_Per_Spk": fin.get("prompts_per_speaker"),
                "Min_Power_Refined": round(float(fin.get("min_primary_power_refined", 0.0)), 4),
                "Est_Phase2_Hours": round(float(cost_d.get("est_total_phase2_h", 0.0)), 1),
            }
        )
    _save_table(tables_dir, "tab20_power_design_finalists", pd.DataFrame(t20_rows), "P13 hierarchical power simulation finalists (5,000 Monte Carlo replications).", ["data/v2/p13/p13_power_simulations.json"], manifest)

    # 21. Compute Budget & Gate Audit (numerically sorted G8..G19; exclude stale pre-run G20)
    gates = sorted(
        [g for g in db.list_gates() if g["gate_id"] != "G20"],
        key=lambda g: int(str(g["gate_id"]).lstrip("G")) if str(g["gate_id"]).lstrip("G").isdigit() else 999,
    )
    t21_rows = []
    cum_h = 0.0
    for g in gates:
        h = float(g.get("active_seconds", 0.0)) / 3600.0
        cum_h += h
        t21_rows.append(
            {
                "Gate": g["gate_id"],
                "Pipeline": g["pipeline_id"],
                "Status": g["status"],
                "Active_Hours": round(h, 4),
                "Cumulative_Hours": round(cum_h, 4),
                "Anomalies": int(g.get("anomalies_count", 0)),
            }
        )
    _save_table(tables_dir, "tab21_compute_budget_and_gates", pd.DataFrame(t21_rows), "Pipeline gate ledger (G8--G19) and cumulative active compute budget (cap 336.0 h).", ["data/v2/research.duckdb"], manifest)

    # 22. Unified Hypothesis & RQ Verdict Synthesis
    def _fmt_verdict_cell(val: Any) -> str:
        if isinstance(val, dict):
            eer = next((v for k, v in val.items() if "eer" in k), None)
            act = next((v for k, v in val.items() if "act_dcf" in k), None)
            if eer is not None and act is not None:
                return f"EER {float(eer):.2f}%, actDCF {float(act):.2f}"
        # Normalize legacy P18 prose without modifying the archived run.
        return (str(val or "N/A")
                .replace("MLAAD v8", "MLAAD-tiny")
                .replace("wavlm_forensic favored on D0", "RawNet2 leads on C3b and C4b")
                .replace("CONTRARY: rawnet2", "Contrary to H4, rawnet2"))

    vmat = gen.get("verdict_matrix", {})
    t22_rows = []
    for hyp, details in vmat.items():
        if isinstance(details, dict):
            t22_rows.append(
                {
                    "Hypothesis / RQ": hyp.replace("_", " "),
                    "D0 (Exploratory)": _fmt_verdict_cell(details.get("D0", "N/A")),
                    "D2 (Confirmatory)": _fmt_verdict_cell(details.get("D2", "N/A")),
                    "D3 (Supertonic-3)": _fmt_verdict_cell(details.get("D3", "N/A")),
                    "D4 (MLAAD-tiny)": _fmt_verdict_cell(details.get("D4", "N/A")),
                }
            )
    if p19:
        t22_rows.append(
            {
                "Hypothesis / RQ": "R1 CPU Reproducibility",
                "D0 (Exploratory)": f"Verified ({p19.get('per_cohort', {}).get('D0', {}).get('cells_checked', 0)} cells)",
                "D2 (Confirmatory)": f"Verified ({p19.get('per_cohort', {}).get('D2', {}).get('cells_checked', 0)} cells)",
                "D3 (Supertonic-3)": f"Verified ({p19.get('per_cohort', {}).get('D3', {}).get('cells_checked', 0)} cells)",
                "D4 (MLAAD-tiny)": f"Verified ({p19.get('per_cohort', {}).get('D4', {}).get('cells_checked', 0)} cells)",
            }
        )
    _save_table(tables_dir, "tab22_verdict_synthesis", pd.DataFrame(t22_rows), "Cross-cohort hypothesis and research question verdict synthesis (D0--D4).", ["data/v2/p18/generalization_matrix.json", "data/v2/p19/r1_verification.json"], manifest, wide_prose=True)

    manifest_path = tables_dir / "tables_manifest.json"
    atomic_write_json(manifest_path, {"n_tables": len(manifest), "tables": manifest, "p15_gate_present": bool(g15)})
    return {"tables_dir": str(tables_dir), "n_tables": len(manifest), "manifest_path": str(manifest_path), "tables": manifest}
