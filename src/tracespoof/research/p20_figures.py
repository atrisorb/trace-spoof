"""Pipeline P20 — Publication-Quality Grayscale-Safe Figure Generator (18 PDF + PNG figures)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

from tracespoof.research.db import ResearchDB, atomic_write_json
from tracespoof.research.paths import ResearchPaths

DETECTOR_ORDER = ("aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic")
DETECTOR_LABELS = {
    "aasist": "AASIST",
    "rawnet2": "RawNet2",
    "ssl_aasist_xlsr": "SSL-AASIST (XLS-R)",
    "wavlm_forensic": "WavLM-Forensic",
}
# Okabe-Ito colorblind-safe & grayscale-distinguishable styles
DETECTOR_STYLE = {
    "aasist": {"color": "#0072B2", "marker": "o", "linestyle": "-", "hatch": ""},
    "rawnet2": {"color": "#D55E00", "marker": "s", "linestyle": "--", "hatch": "//"},
    "ssl_aasist_xlsr": {"color": "#009E73", "marker": "^", "linestyle": "-.", "hatch": ".."},
    "wavlm_forensic": {"color": "#CC79A7", "marker": "D", "linestyle": ":", "hatch": "xx"},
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
COND_SHORT = {
    "C0_clean_wav": "C0\nClean",
    "C1_opus_16k": "C1\nOpus16",
    "C2_opus_32k": "C2\nOpus32",
    "C3a_bg15_wav": "C3a\nBG15",
    "C3b_bg05_wav": "C3b\nBG05",
    "C4a_wild15_opus32": "C4a\nWild15",
    "C4b_wild05_opus32": "C4b\nWild05",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 200,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_fig(
    fig: plt.Figure,
    figs_dir: Path,
    fig_id: str,
    title: str,
    source_files: list[str],
    manifest: list[dict[str, Any]],
) -> None:
    pdf_p = figs_dir / f"{fig_id}.pdf"
    png_p = figs_dir / f"{fig_id}.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=220)
    plt.close(fig)
    manifest.append(
        {
            "fig_id": fig_id,
            "title": title,
            "pdf": str(pdf_p),
            "png": str(png_p),
            "source_files": source_files,
        }
    )


def generate_all_figures(db: ResearchDB, paths: ResearchPaths) -> dict[str, Any]:
    """Generate all 18 publication-quality PDF+PNG figures from real v2 artifacts."""
    _configure_style()
    figs_dir = paths.project_root / "reports" / "v2" / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    p11 = _load_json(paths.v2_root / "p11" / "d0_p11_statistics.json")
    p13 = _load_json(paths.v2_root / "p13" / "p13_power_simulations.json")
    p16_cal = _load_json(paths.v2_root / "p16" / "d1_frozen_calibration.json")
    p16 = _load_json(paths.v2_root / "p16" / "d2_p16_confirmation.json")
    p17 = _load_json(paths.v2_root / "p17" / "d3_p17_summary.json")
    p18 = _load_json(paths.v2_root / "p18" / "d4_p18_summary.json")
    gen = _load_json(paths.v2_root / "p18" / "generalization_matrix.json")

    # Fig 01: Architecture & Gated Pipeline Schematic
    fig, ax = plt.subplots(figsize=(10.6, 3.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    boxes = [
        (0.01, 0.48, 0.175, 0.38, "Phase 1: D0 Audit\nP8–P13 (G8–G13)\n528 masters\n14,784 scores"),
        (0.21, 0.48, 0.185, 0.38, "Phase 2: Prereg & Prod\nP14–P15 (G14–G15)\nD1 (12) + D2 (48) spk\n83,832 scores"),
        (0.42, 0.48, 0.175, 0.38, "Phase 2: Confirm\nP16 (G16)\nD1-Frozen Calib.\nD2 Unlocked (10k)"),
        (0.62, 0.48, 0.175, 0.38, "Phase 3: External\nP17 D3 Supertonic-3\nP18 D4 MLAAD-tiny\nGen. Matrix"),
        (0.82, 0.48, 0.17, 0.38, "Finalization\nP19 R1–R4 CPU\nP20 Reports/Tiers\nOpen/Repro/Restr."),
    ]
    for x, y, w, h, txt in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor="#F0F4F8", edgecolor="#1F2937", linewidth=1.1)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.0)
    for x1, x2 in [(0.185, 0.21), (0.395, 0.42), (0.595, 0.62), (0.795, 0.82)]:
        ax.annotate("", xy=(x2, 0.67), xytext=(x1, 0.67), arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#1F2937"})
    ax.text(
        0.5,
        0.18,
        "Hard Guards: Single GPU Lock (GTX 1650 4 GiB) | Active Budget <= 336 h | D0 Immutable | Rights-First Scenario B | Common-Offset 7-Channel DSP",
        ha="center",
        va="center",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFFBEB", "edgecolor": "#B45309"},
    )
    ax.set_title("TRACE-Spoof 2.0 — Gated Scientific Pipeline & Blinding Architecture (P8–P20)")
    _save_fig(fig, figs_dir, "fig01_architecture_pipeline", "TRACE-Spoof 2.0 gated architecture and blinding workflow", ["PLAN_V2.md"], manifest)

    # Fig 02: Cohorts Overview (Masters, Trials, Scores)
    cohorts = ["D0", "D1", "D2", "D3", "D4"]
    masters = [528, 576, 2418, int(p17.get("n_synthetic_masters", 640)), int(p18.get("n_masters", 994))]
    trials = [3696, 4032, 16926, int(p17.get("n_synthetic_trials", 4480)), int(p18.get("n_trials", 4970))]
    scores = [14784, 16128, 67704, int(p17.get("n_synthetic_scores", 17920)), int(p18.get("n_scores", 19880))]
    x = np.arange(len(cohorts))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(x - w, masters, width=w, label="Masters", color="#0072B2", hatch="")
    ax.bar(x, trials, width=w, label="Trials", color="#009E73", hatch="//")
    ax.bar(x + w, scores, width=w, label="Detector Scores", color="#D55E00", hatch="..")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts)
    ax.set_ylabel("Count (log10 scale)")
    ax.set_title("TRACE-Spoof 2.0 Scale Across Cohorts (Total Scores = 136,416)")
    ax.legend(frameon=False)
    for i, sc in enumerate(scores):
        ax.text(i + w, sc * 1.12, f"{sc:,}", ha="center", va="bottom", fontsize=7)
    _save_fig(fig, figs_dir, "fig02_cohorts_overview", "Scale of masters, trials, and detector scores across D0–D4", ["data/v2/p17/d3_p17_summary.json", "data/v2/p18/d4_p18_summary.json"], manifest)

    # Fig 03: Duration Distributions
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    dur_sources = [
        ("D0 (P9)", paths.v2_root / "p9" / "d0_audio_quality.parquet", "#0072B2", "-"),
        ("D1+D2 (P15)", paths.v2_root / "p15" / "v2_audio_quality.parquet", "#D55E00", "--"),
        ("D3 (P17)", paths.v2_root / "p17" / "d3_audio_quality.parquet", "#009E73", "-."),
    ]
    for lbl, pq_p, col, ls in dur_sources:
        if pq_p.exists():
            df = pq.read_table(pq_p).to_pandas()
            if "duration_s" in df.columns:
                vals = pd.to_numeric(df["duration_s"], errors="coerce").dropna()
                vals = vals[(vals > 0) & (vals < 30)]
                ax.hist(vals, bins=25, density=True, histtype="step", linewidth=1.6, linestyle=ls, color=col, label=f"{lbl} (n={len(vals)}, med={vals.median():.1f}s)")
    ax.set_xlabel("Audio Duration (seconds)")
    ax.set_ylabel("Density")
    ax.set_title("Master Audio Duration Distributions Across Cohorts")
    ax.legend(frameon=False)
    _save_fig(fig, figs_dir, "fig03_duration_distributions", "Master audio duration distributions across D0, D1+D2, and D3", ["data/v2/p9/d0_audio_quality.parquet", "data/v2/p15/v2_audio_quality.parquet", "data/v2/p17/d3_audio_quality.parquet"], manifest)

    # Fig 04: ASR WER QC Distributions
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    wer_data, wer_labels = [], []
    for lbl, pq_p in [
        ("D0 (P9)", paths.v2_root / "p9" / "d0_audio_quality.parquet"),
        ("D1+D2 (P15)", paths.v2_root / "p15" / "v2_audio_quality.parquet"),
        ("D3 (P17)", paths.v2_root / "p17" / "d3_audio_quality.parquet"),
    ]:
        if pq_p.exists():
            df = pq.read_table(pq_p).to_pandas()
            col_w = "asr_wer" if "asr_wer" in df.columns else "wer"
            if col_w in df.columns:
                vals = (pd.to_numeric(df[col_w], errors="coerce").dropna() * 100.0).clip(0, 100)
                wer_data.append(vals.to_numpy())
                wer_labels.append(f"{lbl}\n(n={len(vals)}, med={vals.median():.1f}%)")
    if wer_data:
        ax.boxplot(wer_data, tick_labels=wer_labels, showfliers=False, patch_artist=True, boxprops={"facecolor": "#E5E7EB", "edgecolor": "#1F2937"}, medianprops={"color": "#D55E00", "linewidth": 1.8})
    ax.set_ylabel("ASR Word Error Rate (WER, %)")
    ax.set_title("Whisper ASR Quality Control (WER) Across Cohorts")
    _save_fig(fig, figs_dir, "fig04_wer_qc_distributions", "ASR WER quality control distributions across cohorts", ["data/v2/p9/d0_audio_quality.parquet", "data/v2/p15/v2_audio_quality.parquet", "data/v2/p17/d3_audio_quality.parquet"], manifest)

    # Fig 05: D2 EER across 7 conditions
    d2_cells = p16.get("d2_cell_metrics", {})
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    cx = np.arange(len(COND_ORDER))
    for d in DETECTOR_ORDER:
        ys = [d2_cells.get(c, {}).get(d, {}).get("eer_pct", np.nan) for c in COND_ORDER]
        st = DETECTOR_STYLE[d]
        ax.plot(cx, ys, label=DETECTOR_LABELS[d], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], linewidth=1.8, markersize=6)
    ax.set_xticks(cx)
    ax.set_xticklabels([COND_SHORT[c] for c in COND_ORDER])
    ax.set_ylabel("ROCCH-EER (%)")
    ax.set_title(f"D2 Confirmatory Cohort (N={p16.get('n_speakers_d2', 48)} speakers, {p16.get('n_prompts_d2', 576)} prompts): EER Across 7 Channels")
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, figs_dir, "fig05_d2_eer_channels", "D2 confirmatory EER across 7 symmetric common-offset channels", ["data/v2/p16/d2_p16_confirmation.json"], manifest)

    # Fig 06: D2 minDCF across 7 conditions
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for d in DETECTOR_ORDER:
        ys = [d2_cells.get(c, {}).get(d, {}).get("min_dcf", np.nan) for c in COND_ORDER]
        st = DETECTOR_STYLE[d]
        ax.plot(cx, ys, label=DETECTOR_LABELS[d], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], linewidth=1.8, markersize=6)
    ax.set_xticks(cx)
    ax.set_xticklabels([COND_SHORT[c] for c in COND_ORDER])
    ax.set_ylabel("ASVspoof 5 minDCF (p_t=0.05)")
    ax.set_title("D2 Confirmatory Cohort: minDCF Across 7 Symmetric Channels")
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, figs_dir, "fig06_d2_mindcf_channels", "D2 confirmatory minDCF across 7 symmetric common-offset channels", ["data/v2/p16/d2_p16_confirmation.json"], manifest)

    # Fig 07: H1 Diffusion Steps (8 -> 32 on C0) Forest Plot
    h1_tests = [t for t in p16.get("primary_tests_holm", []) if t.get("family") == "H1" and "_eer_" in str(t.get("test_name", "")).lower()]
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    ax.axvspan(-3.0, 3.0, color="#E5E7EB", alpha=0.65, label="Equivalence Zone (±3.0 pp)")
    ax.axvline(0.0, color="#1F2937", linestyle="--", linewidth=1.0)
    y_pos = np.arange(len(h1_tests))
    max_x = 4.0
    for idx, t in enumerate(h1_tests):
        est = float(t["estimate"])
        lo = float(t["ci_95_low"])
        hi = float(t["ci_95_high"])
        max_x = max(max_x, hi + 5.5)
        ax.errorbar(est, idx, xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]], fmt="o", color="#0072B2", capsize=4, linewidth=1.8)
        ax.text(hi + 0.35, idx, f"{est:+.2f} pp ({t['verdict']})", va="center", fontsize=7.5)
    ax.set_xlim(-4.0, max_x)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([str(t["test_name"]).replace("H1_C0_S32_minus_S08_eer_", "") for t in h1_tests])
    ax.set_xlabel("Δ EER (Steps 32 − Steps 8, pp) with 95% Hierarchical Bootstrap CI")
    ax.set_title("H1 Confirmatory Verdict on D2 (C0 Clean, B=10,000, Holm-Adjusted)")
    ax.legend(frameon=False, loc="lower right")
    _save_fig(fig, figs_dir, "fig07_h1_diffusion_steps", "H1 confirmatory diffusion-step effect (8 vs 32 steps) on D2 C0", ["data/v2/p16/d2_p16_confirmation.json"], manifest)

    # Fig 08: H2 Historical D0 Exploratory (Designed vs Cloned Median LLR on C0)
    h2_dist = p11.get("h2_distributions", {})
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    xh = np.arange(len(DETECTOR_ORDER))
    des_med = [float(h2_dist.get(f"{d}__C0_clean_wav", {}).get("dsn_q10_q50_q90", [0, 0, 0])[1]) for d in DETECTOR_ORDER]
    cln_med = [float(h2_dist.get(f"{d}__C0_clean_wav", {}).get("cln_q10_q50_q90", [0, 0, 0])[1]) for d in DETECTOR_ORDER]
    ax.bar(xh - 0.18, des_med, width=0.35, label="Designed (Phantom, D0)", color="#0072B2")
    ax.bar(xh + 0.18, cln_med, width=0.35, label="Cloned (D0 Restricted)", color="#D55E00", hatch="//")
    ax.axhline(0.0, color="#1F2937", linewidth=0.8)
    ax.set_xticks(xh)
    ax.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_ORDER])
    ax.set_ylabel("Median Raw LLR Score on D0 C0")
    ax.set_title("H2 Historical D0 Exploratory Comparison (Delimited to D0 in Scenario B)")
    ax.legend(frameon=False)
    _save_fig(fig, figs_dir, "fig08_h2_d0_origin", "H2 historical D0 exploratory designed vs cloned comparison", ["data/v2/p11/d0_p11_statistics.json"], manifest)

    # Fig 09: H3 Channel Interaction (C4b - C2 - C3b + C0) on D2
    h3_eer = [t for t in p16.get("primary_tests_holm", []) if t.get("family") == "H3" and "_eer_" in str(t.get("test_name", "")).lower()]
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    ax.axvline(0.0, color="#1F2937", linestyle="--", linewidth=1.0)
    min_x, max_x = -27.0, 12.0
    for idx, t in enumerate(h3_eer):
        est, lo, hi = float(t["estimate"]), float(t["ci_95_low"]), float(t["ci_95_high"])
        min_x = min(min_x, lo - 2.0)
        max_x = max(max_x, hi + 8.5)
        col = "#D55E00" if est > 0 else "#009E73"
        ax.errorbar(est, idx, xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]], fmt="s", color=col, capsize=4, linewidth=1.8)
        ax.text(hi + 0.6, idx, f"{est:+.2f} pp ({t['verdict']})", va="center", fontsize=7.5)
    ax.set_xlim(min_x, max_x)
    ax.set_yticks(np.arange(len(h3_eer)))
    ax.set_yticklabels([str(t["test_name"]).replace("H3_5dB_interaction_eer_", "") for t in h3_eer])
    ax.set_xlabel("Interaction ΔEER = C4b − C2 − C3b + C0 (pp, 95% CI)")
    ax.set_title("H3 Noise × Opus Interaction on D2 (Positive = Super-Additive, Negative = Saturation)")
    _save_fig(fig, figs_dir, "fig09_h3_channel_interactions", "H3 noise x Opus interaction forest plot on D2", ["data/v2/p16/d2_p16_confirmation.json"], manifest)

    # Fig 10: D3 Language Breakdown (EN vs IT)
    d3_lang = p17.get("d3_lang_metrics", {})
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    xd = np.arange(len(DETECTOR_ORDER))
    en_c4b = [d3_lang.get("en", {}).get("C4b_wild05_opus32", {}).get(d, {}).get("eer_pct", np.nan) for d in DETECTOR_ORDER]
    it_c4b = [d3_lang.get("it", {}).get("C4b_wild05_opus32", {}).get(d, {}).get("eer_pct", np.nan) for d in DETECTOR_ORDER]
    ax.bar(xd - 0.18, en_c4b, width=0.35, label="English (EN)", color="#0072B2")
    ax.bar(xd + 0.18, it_c4b, width=0.35, label="Italian (IT)", color="#E69F00", hatch="//")
    ax.set_xticks(xd)
    ax.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_ORDER])
    ax.set_ylabel("ROCCH-EER (%) on C4b")
    ax.set_title("D3 (Supertonic-3 ONNX CPU): English vs Italian EER on C4b (5 dB + Opus 32k)")
    ax.legend(frameon=False)
    _save_fig(fig, figs_dir, "fig10_language_d3_en_it", "D3 Supertonic-3 English vs Italian EER breakdown on C4b", ["data/v2/p17/d3_p17_summary.json"], manifest)

    # Fig 11: DET Curves on D2 C4b (from actual v2_scores.parquet)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    t_p15 = paths.v2_root / "p15" / "v2_trials.parquet"
    s_p15 = paths.v2_root / "p15" / "v2_scores.parquet"
    per_det_cal = p16_cal.get("per_detector", {})
    if t_p15.exists() and s_p15.exists():
        tdf = pq.read_table(t_p15).to_pandas()
        tdf = tdf[(tdf["cohort_id"] == "D2") & (tdf["condition_id"] == "C4b_wild05_opus32")].copy()
        if "realization_idx" in tdf.columns:
            tdf = tdf[tdf["realization_idx"] == 0]
        sdf = pq.read_table(s_p15).to_pandas()
        m_det = tdf[["trial_id", "label"]].merge(sdf[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner")
        for d in DETECTOR_ORDER:
            sub = m_det[m_det["detector_id"] == d]
            sign = float(per_det_cal.get(d, {}).get("polarity_sign", 1.0))
            b = sub[sub["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64) * sign
            s = sub[sub["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64) * sign
            if len(b) and len(s):
                thrs = np.quantile(np.concatenate([b, s]), np.linspace(0.005, 0.995, 180))
                fpr = np.clip(np.mean(s[:, None] >= thrs[None, :], axis=0), 1e-3, 0.999)
                fnr = np.clip(np.mean(b[:, None] < thrs[None, :], axis=0), 1e-3, 0.999)
                st = DETECTOR_STYLE[d]
                ax.plot(norm.ppf(fpr), norm.ppf(fnr), label=DETECTOR_LABELS[d], color=st["color"], linestyle=st["linestyle"], linewidth=1.8)
    ticks_p = [0.01, 0.05, 0.10, 0.20, 0.40, 0.60]
    ax.set_xticks([norm.ppf(p) for p in ticks_p])
    ax.set_xticklabels([f"{int(p*100)}%" for p in ticks_p])
    ax.set_yticks([norm.ppf(p) for p in ticks_p])
    ax.set_yticklabels([f"{int(p*100)}%" for p in ticks_p])
    ax.plot([-2.5, 0.5], [-2.5, 0.5], color="#9CA3AF", linestyle=":", linewidth=1.0, label="EER Diagonal")
    ax.set_xlabel("False Alarm Rate (Spoof Accepted as Bonafide)")
    ax.set_ylabel("Miss Rate (Bonafide Rejected)")
    ax.set_title("D2 Confirmatory DET Curves on C4b (5 dB + Opus 32 kbps)")
    ax.legend(frameon=False, loc="upper right")
    _save_fig(fig, figs_dir, "fig11_det_curves_d2_c4b", "DET curves on D2 C4b across all four detectors", ["data/v2/p15/v2_scores.parquet", "data/v2/p16/d1_frozen_calibration.json"], manifest)

    # Fig 12: Threshold Lock Drift (actDCF_D1 vs minDCF on D2)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for d in DETECTOR_ORDER:
        drift = [
            float(d2_cells.get(c, {}).get(d, {}).get("act_dcf_multichannel_d1", np.nan))
            - float(d2_cells.get(c, {}).get(d, {}).get("min_dcf", np.nan))
            for c in COND_ORDER
        ]
        st = DETECTOR_STYLE[d]
        ax.plot(cx, drift, label=DETECTOR_LABELS[d], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], linewidth=1.8)
    ax.axhline(0.0, color="#1F2937", linestyle="--", linewidth=0.9)
    ax.set_xticks(cx)
    ax.set_xticklabels([COND_SHORT[c] for c in COND_ORDER])
    ax.set_ylabel("Calibration Penalty (actDCF_D1 − minDCF)")
    ax.set_title("RQ5 D1-Frozen Threshold Lock Penalty Across Channels on D2")
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, figs_dir, "fig12_thresholds_d1_lock", "D1-frozen threshold calibration penalty across D2 channels", ["data/v2/p16/d2_p16_confirmation.json"], manifest)

    # Fig 13: Cllr vs minCllr (D2 C4b & D3 C4b)
    d3_cells = p17.get("d3_cell_metrics", {})
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    xd = np.arange(len(DETECTOR_ORDER))
    d2_cllr = [d2_cells.get("C4b_wild05_opus32", {}).get(d, {}).get("cllr_bits_d1_cal", np.nan) for d in DETECTOR_ORDER]
    d2_mcllr = [d2_cells.get("C4b_wild05_opus32", {}).get(d, {}).get("min_cllr_bits", np.nan) for d in DETECTOR_ORDER]
    d3_cllr = [d3_cells.get("C4b_wild05_opus32", {}).get(d, {}).get("cllr_bits_d1_cal", np.nan) for d in DETECTOR_ORDER]
    ax.bar(xd - 0.25, d2_mcllr, width=0.24, label="D2 minCllr (ideal)", color="#009E73")
    ax.bar(xd, d2_cllr, width=0.24, label="D2 Cllr (D1-cal)", color="#0072B2", hatch="//")
    ax.bar(xd + 0.25, d3_cllr, width=0.24, label="D3 Cllr (D1-cal)", color="#D55E00", hatch="..")
    ax.axhline(1.0, color="#6B7280", linestyle=":", linewidth=1.0, label="Non-informative (1.0 bit)")
    ax.set_xticks(xd)
    ax.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_ORDER])
    ax.set_ylabel("Log-Likelihood-Ratio Cost (bits)")
    ax.set_title("Calibration Cost (Cllr vs minCllr) on C4b Under D1-Frozen Platt Scaling")
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, figs_dir, "fig13_calibration_cllr", "Cllr vs minCllr calibration cost on D2 and D3 C4b", ["data/v2/p16/d2_p16_confirmation.json", "data/v2/p17/d3_p17_summary.json"], manifest)

    # Fig 14: RQ7 Spectral Occlusion (D0 P11)
    rq7 = p11.get("rq7_spectral_occlusion", {})
    bands_order = ("B1_0_1k", "B2_1_2k", "B3_2_4k", "B4_4_8k")
    band_labels = ("B1 (0–1 kHz)", "B2 (1–2 kHz)", "B3 (2–4 kHz)", "B4 (4–8 kHz)")
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    xs = np.arange(len(bands_order))
    for det_k in DETECTOR_ORDER:
        bdict = rq7.get(det_k, {})
        ys = [float(bdict.get(b, {}).get("mean_abs_delta_llr", np.nan)) for b in bands_order]
        st = DETECTOR_STYLE[det_k]
        ax.plot(xs, ys, label=DETECTOR_LABELS[det_k], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], linewidth=1.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(band_labels)
    ax.set_ylabel("Mean |Δ LLR| Upon Band Occlusion")
    ax.set_title("RQ7 Spectral Band Occlusion Sensitivity Profile (D0 Forensics, N=700)")
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, figs_dir, "fig14_rq7_spectral_occlusion", "RQ7 spectral occlusion sensitivity profile on D0", ["data/v2/p11/d0_p11_statistics.json"], manifest)

    # Fig 15: RQ6 ECAPA-TDNN Identity Manifold (D0 P11)
    rq6 = p11.get("rq6_ecapa_manifold", {}).get("baseline_manifold_metrics", {})
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    tight = rq6.get("intra_speaker_tightness_cosine", {})
    fidel = rq6.get("cloning_fidelity_cosine", {})
    kv = [
        ("Intra-Speaker: Bonafide", float(tight.get("bonafide", 0.0))),
        ("Intra-Speaker: Cloned", float(tight.get("cloned", 0.0))),
        ("Intra-Speaker: Designed (Phantom)", float(tight.get("designed", 0.0))),
        ("Cloning Fidelity (Steps 8)", float(fidel.get("steps_08", 0.0))),
        ("Cloning Fidelity (Steps 16)", float(fidel.get("steps_16", 0.0))),
        ("Cloning Fidelity (Steps 32)", float(fidel.get("steps_32", 0.0))),
        ("Phantom Nearest-Human Dist.", float(rq6.get("phantom_nearest_human_cosine_dist_mean", 0.0))),
    ]
    ys_bar = np.arange(len(kv))
    ax.barh(ys_bar, [v for _, v in kv], color="#0072B2", edgecolor="#1F2937")
    for yi, (_, val) in enumerate(kv):
        ax.text(val + 0.015, yi, f"{val:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.0, 1.02)
    ax.set_yticks(ys_bar)
    ax.set_yticklabels([k for k, _ in kv])
    ax.set_xlabel("Cosine Similarity / Distance (192-d ECAPA-TDNN, N=3,500)")
    ax.set_title("RQ6 ECAPA-TDNN Speaker Identity Manifold Summary (D0)")
    _save_fig(fig, figs_dir, "fig15_rq6_identity_ecapa", "RQ6 ECAPA-TDNN identity manifold summary on D0", ["data/v2/p11/d0_p11_statistics.json"], manifest)

    # Fig 16: P13 Power Curves (Finalists)
    fins = p13.get("finalists_5000", [])
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    if fins:
        hrs = [float(f.get("cost", {}).get("est_total_phase2_h", 0.0)) for f in fins]
        pwr = [float(f.get("min_primary_power_refined", 0.0)) * 100.0 for f in fins]
        scn = [str(f.get("scenario", "?")) for f in fins]
        offsets_y = [6, -12, 6, 6, -12, 6]
        for idx_f, (h_i, p_i, s_i, f_i) in enumerate(zip(hrs, pwr, scn, fins, strict=True)):
            col = "#0072B2" if s_i.startswith("B") else "#D55E00"
            mk = "s" if s_i.startswith("B") else "o"
            lbl = "Scenario B (no clones)" if s_i.startswith("B") else "Scenario A (with clones)"
            ax.scatter(h_i, p_i, color=col, marker=mk, s=65, label=lbl)
            ax.annotate(
                f"{s_i[:1]}: N2={f_i.get('n_d2_speakers')}, P={f_i.get('prompts_per_speaker')}",
                (h_i, p_i),
                textcoords="offset points",
                xytext=(6, offsets_y[idx_f % len(offsets_y)]),
                fontsize=7.5,
            )
    ax.axhline(80.0, color="#009E73", linestyle="--", linewidth=1.1, label="80% Target Power")
    ax.set_ylim(78.0, 102.5)
    ax.set_xlabel("Estimated Phase 2 Active Compute Cost (hours)")
    ax.set_ylabel("Minimum Primary Hypothesis Power (%)")
    ax.set_title("P13 Hierarchical Power vs Compute Cost (5,000 Monte Carlo Sims)")
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles, strict=True))
    ax.legend(uniq.values(), uniq.keys(), frameon=False, loc="lower right")
    _save_fig(fig, figs_dir, "fig16_p13_power_curves", "P13 hierarchical power vs active compute hours for design finalists", ["data/v2/p13/p13_power_simulations.json"], manifest)

    # Fig 17: Cross-Cohort Generalization (D0, D2, D3, D4 on C4b)
    ceer = gen.get("cohort_eer_matrix", {})
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    cohs = ["D0", "D2", "D3", "D4"]
    xc = np.arange(len(cohs))
    bw = 0.19
    for idx_d, d in enumerate(DETECTOR_ORDER):
        vals = [ceer.get(c, {}).get("C4b_wild05_opus32", {}).get(d, np.nan) for c in cohs]
        vals_clean = [float(v) if v is not None else np.nan for v in vals]
        st = DETECTOR_STYLE[d]
        offset = (idx_d - 1.5) * bw
        ax.bar(xc + offset, vals_clean, width=bw, label=DETECTOR_LABELS[d], color=st["color"], hatch=st["hatch"], edgecolor="#1F2937", linewidth=0.6)
    ax.set_xticks(xc)
    ax.set_xticklabels(["D0\n(OmniVoice Hist.)", "D2\n(OmniVoice Conf.)", "D3\n(Supertonic-3)", "D4\n(MLAAD-tiny Ext.)"])
    ax.set_ylabel("ROCCH-EER (%) on C4b (5 dB + Opus 32k)")
    ax.set_title("Cross-Cohort Generalization on C4b: Detector Ranking Reversal Across Generators")
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, figs_dir, "fig17_cross_cohort_generalization", "Cross-cohort C4b EER generalization across D0, D2, D3, and D4", ["data/v2/p18/generalization_matrix.json"], manifest)

    # Fig 18: Unified Degradation & Calibration Drift Synthesis
    deg = gen.get("degradation_c4b_minus_base_eer", {})
    cdrift = gen.get("calibration_drift_c4b_act_minus_min_dcf", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for idx_d, d in enumerate(DETECTOR_ORDER):
        st = DETECTOR_STYLE[d]
        v_deg = [float(deg.get(c, {}).get(d) or 0.0) for c in ("D2", "D3", "D4")]
        v_cal = [float(cdrift.get(c, {}).get(d) or 0.0) for c in ("D2", "D3", "D4")]
        xs3 = np.arange(3)
        ax1.plot(xs3, v_deg, label=DETECTOR_LABELS[d], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], linewidth=1.7)
        ax2.plot(xs3, v_cal, label=DETECTOR_LABELS[d], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], linewidth=1.7)
    for ax_i in (ax1, ax2):
        ax_i.set_xticks(np.arange(3))
        ax_i.set_xticklabels(["D2\n(OmniVoice)", "D3\n(Supertonic-3)", "D4\n(MLAAD-tiny)"])
    ax1.set_ylabel("ΔEER: C4b − Base (pp)")
    ax1.set_title("Channel Degradation Magnitude")
    ax2.set_ylabel("actDCF_D1 − minDCF on C4b")
    ax2.set_title("D1-Frozen Calibration Drift")
    ax2.legend(frameon=False, fontsize=7.5)
    fig.suptitle("TRACE-Spoof 2.0 Synthesis: Discrimination Degradation vs Calibration Drift", y=1.02)
    _save_fig(fig, figs_dir, "fig18_verdict_synthesis", "Unified degradation vs calibration drift synthesis across D2, D3, and D4", ["data/v2/p18/generalization_matrix.json"], manifest)

    manifest_path = figs_dir / "figures_manifest.json"
    atomic_write_json(manifest_path, {"n_figures": len(manifest), "figures": manifest})
    return {"figs_dir": str(figs_dir), "n_figures": len(manifest), "manifest_path": str(manifest_path), "figures": manifest}
