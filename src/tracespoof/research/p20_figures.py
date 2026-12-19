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
from matplotlib.ticker import StrMethodFormatter
from scipy.stats import norm

from tracespoof.research.db import ResearchDB, atomic_write_json
from tracespoof.research.p20_tables import INVENTORY_SOURCES, cohort_counts
from tracespoof.research.paths import ResearchPaths

DETECTOR_ORDER = ("aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic")
DETECTOR_LABELS = {
    "aasist": "AASIST",
    "rawnet2": "RawNet2",
    "ssl_aasist_xlsr": "SSL-AASIST",
    "wavlm_forensic": "WavLM",
}
# Darkened Okabe–Ito colors with redundant shape and line encodings
DETECTOR_STYLE = {
    "aasist": {"color": "#0072B2", "marker": "o", "linestyle": "-", "hatch": ""},
    "rawnet2": {"color": "#BF5000", "marker": "s", "linestyle": "--", "hatch": "//"},
    "ssl_aasist_xlsr": {"color": "#007C62", "marker": "^", "linestyle": "-.", "hatch": ".."},
    "wavlm_forensic": {"color": "#984A82", "marker": "D", "linestyle": ":", "hatch": "xx"},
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
            "font.size": 10,
            "text.color": "#172D42",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.edgecolor": "#A7B6C2",
            "axes.labelcolor": "#30495F",
            "axes.axisbelow": True,
            "axes.grid.axis": "y",
            "axes.labelpad": 7,
            "xtick.color": "#30495F",
            "ytick.color": "#30495F",
            "xtick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "ytick.major.size": 0,
            "pdf.fonttype": 42,
            "savefig.pad_inches": 0.15,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 200,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#DFE6EB",
            "grid.linestyle": "-",
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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
    fig.savefig(pdf_p, format="pdf", metadata={"CreationDate": None, "Title": title})
    fig.savefig(png_p, format="png", dpi=220)
    plt.close(fig)
    manifest.append(
        {
            "fig_id": fig_id,
            "title": title,
            "pdf": pdf_p.relative_to(figs_dir.parents[2]).as_posix(),
            "png": png_p.relative_to(figs_dir.parents[2]).as_posix(),
            "source_files": source_files,
        }
    )


def _legend(ax, columns=4, *, bottom=-0.23):
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, bottom),
        ncol=columns,
        frameon=False,
        handlelength=2.7,
        columnspacing=1.6,
        borderaxespad=0,
    )


def _profile(labels, series, title, ylabel):
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for detector in DETECTOR_ORDER:
        st = DETECTOR_STYLE[detector]
        ax.plot(
            labels,
            series[detector],
            label=DETECTOR_LABELS[detector],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=2,
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.7,
        )
    ax.set(title=title, ylabel=ylabel)
    ax.margins(y=0.09)
    _legend(ax)
    return fig


def _forest(tests, family, title, xlabel):
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    ax.set_title(title)
    ax.grid(False)
    ax.xaxis.grid(True)
    if family == "H1":
        ax.axvspan(-3, 3, color="#E7EFF4", zorder=0)
    ax.axvline(0, color="#516677", linestyle="--", linewidth=1)
    for i, detector in enumerate(DETECTOR_ORDER):
        (test,) = [
            t
            for t in tests
            if t["family"] == family and t["test_name"].endswith("_eer_" + detector)
        ]
        est, low, high = (test[k] for k in ("estimate", "ci_95_low", "ci_95_high"))
        st = DETECTOR_STYLE[detector]
        ax.hlines(i, low, high, color=st["color"], linewidth=2)
        ax.plot([low, high], [i, i], "|", color=st["color"], markersize=10)
        ax.plot(est, i, st["marker"], color=st["color"], markersize=7)
        transform = ax.get_yaxis_transform()
        ax.text(1.04, i, f"{est:+.2f}", transform=transform, va="center", weight="bold")
        ax.text(1.24, i, test["verdict"].capitalize(), transform=transform, va="center")
    ax.set_yticks(range(4), list(DETECTOR_LABELS.values()))
    ax.set_ylim(3.55, -0.55)
    ax.text(1.04, 1.03, "Δ (pp)", transform=ax.transAxes, weight="bold", fontsize=9)
    ax.text(1.24, 1.03, "Holm decision", transform=ax.transAxes, weight="bold", fontsize=9)
    ax.set_xlabel(xlabel)
    return fig


def _matrix(ax, values, labels, title, *, highlight_min=False, precision=2):
    """Fixed numeric labels keep ranks and signs readable without color."""
    if not np.isfinite(values.astype(float)).all():
        raise ValueError(f"Missing values in {title}")
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=16)
    n = len(labels)
    scale = max(np.abs(values).max(), 1e-12)
    for j, label in enumerate(labels):
        ax.text(j + 0.5, -0.42, label, ha="center", va="center", weight="bold")
    for i, row in enumerate(values):
        ax.text(-0.12, i + 0.5, list(DETECTOR_LABELS.values())[i], va="center", ha="right")
        for j, value in enumerate(row):
            best = highlight_min and value == values[:, j].min()
            fill = "#154F65" if best else ("#E7EFF4" if i % 2 == 0 else "#F3F6F8")
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=fill, ec="white", lw=2))
            if not highlight_min:
                width = 0.92 * abs(value) / scale
                ax.add_patch(
                    plt.Rectangle(
                        (j + 0.04, i + 0.84),
                        width,
                        0.085,
                        color="#994301" if value < 0 else "#237392",
                    )
                )
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{value:.{precision}f}",
                va="center",
                ha="center",
                weight="bold" if best else "normal",
                color="white" if best else "#142D42",
                fontsize=12,
            )
    ax.set(xlim=(0, n), ylim=(4, -0.85))


@plt.rc_context()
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
    gen = _load_json(paths.v2_root / "p18" / "generalization_matrix.json")

    counts = cohort_counts(paths)
    fig, ax = plt.subplots(figsize=(9.4, 3.25))
    ax.axis("off")
    ax.set_title("TRACE-Spoof 2.0   /   From historical audit to release")
    stages = [
        ("P8–P13", "Audit", "D0 snapshot", f"{counts['D0']['Scores']:,} scores"),
        ("P14–P15", "Production", "D1 + D2", "Scenario B"),
        ("P16", "Confirmation", "Lock on D1", "Unblind D2"),
        ("P17–P18", "Validation", "D3 Supertonic", "D4 MLAAD-tiny"),
        ("P19–P20", "Release", "CPU checks", "Reports + tiers"),
    ]
    for i, (code, heading, line1, line2) in enumerate(stages):
        x = i * 0.206
        ax.add_patch(plt.Rectangle((x, 0.28), 0.176, 0.69, color="#ECF2F6"))
        ax.add_patch(plt.Rectangle((x, 0.76), 0.176, 0.21, color="#154F65"))
        ax.text(x + 0.088, 0.865, code, ha="center", va="center", color="white", weight="bold")
        ax.text(x + 0.088, 0.64, heading, ha="center", va="center", weight="bold", fontsize=9)
        ax.text(
            x + 0.088,
            0.44,
            f"{line1}\n{line2}",
            ha="center",
            va="center",
            linespacing=1.5,
            fontsize=9,
        )
        if i:
            ax.annotate(
                "", (x, 0.6), (x - 0.03, 0.6), arrowprops={"arrowstyle": "->", "color": "#154F65"}
            )
    ax.text(
        0.5,
        0.1,
        "Immutable D0     /     No new clones     /     One GPU     /     336 active hours maximum",
        ha="center",
        va="center",
        color="#30495F",
    )
    _save_fig(
        fig,
        figs_dir,
        "fig01_architecture_pipeline",
        "TRACE-Spoof 2.0 gated architecture and blinding workflow",
        ["PLAN_V2.md", *INVENTORY_SOURCES],
        manifest,
    )

    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.5), sharey=True)
    total = sum(row["Scores"] for row in counts.values())
    fig.suptitle(
        f"Cohort inventory   /   {total:,} detector scores including repeats",
        x=0.125,
        ha="left",
        weight="bold",
        fontsize=13,
        y=1.09,
    )
    for ax, key in zip(axes, ("Masters", "Trials", "Scores"), strict=True):
        vals = [row[key] for row in counts.values()]
        bars = ax.barh(list(counts), vals, height=0.55, color="#17698A")
        ax.bar_label(bars, labels=[f"{v:,}" for v in vals], padding=4, fontsize=9)
        ax.set_xlim(0, max(vals) * 1.48)
        ax.set_title(key, fontsize=11)
        ax.set_xticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    _save_fig(
        fig,
        figs_dir,
        "fig02_cohorts_overview",
        "Scale of masters, trials, and detector scores across D0–D4",
        INVENTORY_SOURCES,
        manifest,
    )

    # Fig 03: Duration Distributions
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    dur_sources = [
        ("D0 (P9)", paths.v2_root / "p9" / "d0_audio_quality.parquet", "#0072B2", "-"),
        ("D1+D2 (P15)", paths.v2_root / "p15" / "v2_audio_quality.parquet", "#BF5000", "--"),
        ("D3 (P17)", paths.v2_root / "p17" / "d3_audio_quality.parquet", "#007C62", "-."),
    ]
    quality = [pd.read_parquet(path) for _, path, _, _ in dur_sources]
    longest = max(df["duration_s"].max() for df in quality)
    bins = np.arange(1 + np.ceil(longest))
    for (lbl, _, col, ls), df in zip(dur_sources, quality, strict=True):
        vals = df["duration_s"].dropna()
        ax.hist(
            vals,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.6,
            linestyle=ls,
            color=col,
            label=f"{lbl} (n={len(vals)}, med={vals.median():.1f}s)",
        )
    ax.set_xlim(0, 1 + np.ceil(longest))
    ax.set_xticks(np.arange(2, longest + 2, 2))
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Density")
    ax.set_title("Master duration by cohort   /   1-second bins")
    _legend(ax, 1, bottom=-0.25)
    _save_fig(
        fig,
        figs_dir,
        "fig03_duration_distributions",
        "Master audio duration distributions across D0, D1+D2, and D3",
        [
            "data/v2/p9/d0_audio_quality.parquet",
            "data/v2/p15/v2_audio_quality.parquet",
            "data/v2/p17/d3_audio_quality.parquet",
        ],
        manifest,
    )

    # Fig 04: ASR WER QC Distributions
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    wer_data, wer_labels = [], []
    for (lbl, *_), df in zip(dur_sources, quality, strict=True):
        col_w = "asr_wer" if "asr_wer" in df.columns else "wer"
        vals = df[col_w].dropna() * 100
        wer_data.append(vals.to_numpy())
        wer_labels.append(f"{lbl}\n(n={len(vals)}, med={vals.median():.1f}%)")
    if wer_data:
        ax.boxplot(
            wer_data,
            tick_labels=wer_labels,
            showfliers=False,
            widths=0.45,
            patch_artist=True,
            boxprops={"facecolor": "#D8E9F1", "edgecolor": "#1F2937"},
            medianprops={"color": "#BF5000", "linewidth": 1.8},
        )
    ax.set_ylabel("Word error rate (%)")
    ax.set_title("Whisper word error rate by cohort")
    _save_fig(
        fig,
        figs_dir,
        "fig04_wer_qc_distributions",
        "ASR WER quality control distributions across cohorts",
        [
            "data/v2/p9/d0_audio_quality.parquet",
            "data/v2/p15/v2_audio_quality.parquet",
            "data/v2/p17/d3_audio_quality.parquet",
        ],
        manifest,
    )

    d2_cells = p16["d2_cell_metrics"]
    channels = [COND_SHORT[c] for c in COND_ORDER]
    fig = _profile(
        channels,
        {d: [d2_cells[c][d]["eer_pct"] for c in COND_ORDER] for d in DETECTOR_ORDER},
        "D2   /   Equal error rate by channel",
        "ROCCH-EER (%)",
    )
    _save_fig(
        fig,
        figs_dir,
        "fig05_d2_eer_channels",
        "D2 confirmatory EER across 7 symmetric common-offset channels",
        ["data/v2/p16/d2_p16_confirmation.json"],
        manifest,
    )

    fig = _profile(
        channels,
        {d: [d2_cells[c][d]["min_dcf"] for c in COND_ORDER] for d in DETECTOR_ORDER},
        "D2   /   Minimum detection cost by channel",
        "minDCF (target prior 0.05)",
    )
    _save_fig(
        fig,
        figs_dir,
        "fig06_d2_mindcf_channels",
        "D2 confirmatory minDCF across 7 symmetric common-offset channels",
        ["data/v2/p16/d2_p16_confirmation.json"],
        manifest,
    )

    fig = _forest(
        p16["primary_tests_holm"],
        "H1",
        "H1   /   Diffusion steps on D2 clean audio",
        "EER change, 32 − 8 steps (pp)   ·   95% CI   ·   Shading: ±3 pp",
    )
    _save_fig(
        fig,
        figs_dir,
        "fig07_h1_diffusion_steps",
        "H1 confirmatory diffusion-step effect (8 vs 32 steps) on D2 C0",
        ["data/v2/p16/d2_p16_confirmation.json"],
        manifest,
    )

    # Fig 08: H2 Historical D0 Exploratory (Designed vs Cloned Median LLR on C0)
    h2_dist = p11.get("h2_distributions", {})
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    xh = np.arange(len(DETECTOR_ORDER))
    des_med = [float(h2_dist[f"{d}__C0_clean_wav"]["dsn_q10_q50_q90"][1]) for d in DETECTOR_ORDER]
    cln_med = [float(h2_dist[f"{d}__C0_clean_wav"]["cln_q10_q50_q90"][1]) for d in DETECTOR_ORDER]
    ax.bar(xh - 0.18, des_med, width=0.35, label="Designed (Phantom, D0)", color="#0072B2")
    ax.bar(
        xh + 0.18, cln_med, width=0.35, label="Cloned (D0 Restricted)", color="#BF5000", hatch="//"
    )
    ax.axhline(0.0, color="#1F2937", linewidth=0.8)
    ax.set_xticks(xh)
    ax.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_ORDER])
    ax.set_ylabel("Median raw LLR")
    ax.margins(y=0.16)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_title("H2   /   Voice origin on D0 clean audio")
    _legend(ax, 2, bottom=-0.12)
    _save_fig(
        fig,
        figs_dir,
        "fig08_h2_d0_origin",
        "H2 historical D0 exploratory designed vs cloned comparison",
        ["data/v2/p11/d0_p11_statistics.json"],
        manifest,
    )

    fig = _forest(
        p16["primary_tests_holm"],
        "H3",
        "H3   /   Noise × Opus interaction on D2",
        "EER contrast, C4b − C2 − C3b + C0 (pp)   ·   95% CI",
    )
    _save_fig(
        fig,
        figs_dir,
        "fig09_h3_channel_interactions",
        "H3 noise x Opus interaction forest plot on D2",
        ["data/v2/p16/d2_p16_confirmation.json"],
        manifest,
    )

    # Fig 10: D3 Language Breakdown (EN vs IT)
    d3_lang = p17.get("d3_lang_metrics", {})
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    xd = np.arange(len(DETECTOR_ORDER))
    en_c4b = [d3_lang["en"]["C4b_wild05_opus32"][d]["eer_pct"] for d in DETECTOR_ORDER]
    it_c4b = [d3_lang["it"]["C4b_wild05_opus32"][d]["eer_pct"] for d in DETECTOR_ORDER]
    ax.bar(xd - 0.18, en_c4b, width=0.35, label="English (EN)", color="#0072B2")
    ax.bar(xd + 0.18, it_c4b, width=0.35, label="Italian (IT)", color="#E69F00", hatch="//")
    ax.set_xticks(xd)
    ax.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_ORDER])
    ax.set_ylabel("ROCCH-EER (%)")
    ax.margins(y=0.14)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_title("D3   /   English and Italian on C4b")
    _legend(ax, 2, bottom=-0.12)
    _save_fig(
        fig,
        figs_dir,
        "fig10_language_d3_en_it",
        "D3 Supertonic-3 English vs Italian EER breakdown on C4b",
        ["data/v2/p17/d3_p17_summary.json"],
        manifest,
    )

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
        m_det = tdf[["trial_id", "label"]].merge(
            sdf[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner"
        )
        for d in DETECTOR_ORDER:
            sub = m_det[m_det["detector_id"] == d]
            sign = float(per_det_cal[d]["polarity_sign"])
            b = sub[sub["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64) * sign
            s = sub[sub["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64) * sign
            if len(b) and len(s):
                thrs = np.quantile(np.concatenate([b, s]), np.linspace(0.005, 0.995, 180))
                fpr = np.clip(np.mean(s[:, None] >= thrs[None, :], axis=0), 1e-3, 0.999)
                fnr = np.clip(np.mean(b[:, None] < thrs[None, :], axis=0), 1e-3, 0.999)
                st = DETECTOR_STYLE[d]
                ax.plot(
                    norm.ppf(fpr),
                    norm.ppf(fnr),
                    label=DETECTOR_LABELS[d],
                    color=st["color"],
                    linestyle=st["linestyle"],
                    linewidth=1.8,
                )
    ticks_p = [0.001, 0.01, 0.05, 0.20, 0.50, 0.80, 0.95, 0.99, 0.999]
    ax.set_xticks([norm.ppf(p) for p in ticks_p])
    ax.set_xticklabels([f"{p * 100:g}" for p in ticks_p])
    ax.set_yticks([norm.ppf(p) for p in ticks_p])
    ax.set_yticklabels([f"{p * 100:g}" for p in ticks_p])
    ax.plot(
        [-3.1, 3.1],
        [-3.1, 3.1],
        color="#9CA3AF",
        linestyle=":",
        linewidth=1.0,
        label="EER Diagonal",
    )
    ax.set_xlabel("Spoof accepted (%)")
    ax.set_ylabel("Bona fide rejected (%)")
    ax.set_title("D2   /   Detection error trade-off on C4b")
    ax.grid(True, axis="both")
    _legend(ax, 3, bottom=-0.18)
    _save_fig(
        fig,
        figs_dir,
        "fig11_det_curves_d2_c4b",
        "DET curves on D2 C4b across all four detectors",
        [
            "data/v2/p15/v2_trials.parquet",
            "data/v2/p15/v2_scores.parquet",
            "data/v2/p16/d1_frozen_calibration.json",
        ],
        manifest,
    )

    drift = {
        d: [
            d2_cells[c][d]["act_dcf_multichannel_d1"] - d2_cells[c][d]["min_dcf"]
            for c in COND_ORDER
        ]
        for d in DETECTOR_ORDER
    }
    fig = _profile(
        channels,
        drift,
        "D2   /   Calibration penalty with thresholds fixed on D1",
        "actDCF − minDCF",
    )
    _save_fig(
        fig,
        figs_dir,
        "fig12_thresholds_d1_lock",
        "D1-frozen threshold calibration penalty across D2 channels",
        ["data/v2/p16/d2_p16_confirmation.json"],
        manifest,
    )

    c4b = "C4b_wild05_opus32"
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.grid(False)
    ax.xaxis.grid(True)
    ax.axvline(1, color="#516677", linestyle="--")
    for cells, metric, offset, label, marker, color in [
        (d2_cells, "min_cllr_bits", -0.22, "D2 minCllr", "o", "#007C62"),
        (d2_cells, "cllr_bits_d1_cal", 0, "D2 Cllr", "s", "#0072B2"),
        (p17["d3_cell_metrics"], "cllr_bits_d1_cal", 0.22, "D3 Cllr", "D", "#BF5000"),
    ]:
        values = [cells[c4b][d][metric] for d in DETECTOR_ORDER]
        ax.scatter(
            values, np.arange(4) + offset, color=color, marker=marker, s=52, label=label, zorder=3
        )
    ax.set_yticks(range(4), list(DETECTOR_LABELS.values()))
    ax.invert_yaxis()
    ax.set(
        title="C4b   /   Calibration cost under D1 Platt scaling",
        xlabel="LLR cost (bits)   ·   Dashed line: uninformative score",
    )
    _legend(ax, 3)
    _save_fig(
        fig,
        figs_dir,
        "fig13_calibration_cllr",
        "Cllr vs minCllr calibration cost on D2 and D3 C4b",
        ["data/v2/p16/d2_p16_confirmation.json", "data/v2/p17/d3_p17_summary.json"],
        manifest,
    )

    bands = ("B1_0_1k", "B2_1_2k", "B3_2_4k", "B4_4_8k")
    rq7 = p11["rq7_spectral_occlusion"]
    fig = _profile(
        ["0–1 kHz", "1–2 kHz", "2–4 kHz", "4–8 kHz"],
        {d: [rq7[d][b]["mean_abs_delta_llr"] for b in bands] for d in DETECTOR_ORDER},
        "D0   /   Spectral occlusion across 700 clips",
        "Mean absolute change in LLR",
    )
    _save_fig(
        fig,
        figs_dir,
        "fig14_rq7_spectral_occlusion",
        "RQ7 spectral occlusion sensitivity profile on D0",
        ["data/v2/p11/d0_p11_statistics.json"],
        manifest,
    )

    # Fig 15: RQ6 ECAPA-TDNN Identity Manifold (D0 P11)
    rq6 = p11.get("rq6_ecapa_manifold", {}).get("baseline_manifold_metrics", {})
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    tight = rq6.get("intra_speaker_tightness_cosine", {})
    fidel = rq6.get("cloning_fidelity_cosine", {})
    kv = [
        ("Intra-speaker: Bonafide", float(tight["bonafide"])),
        ("Intra-speaker: Cloned", float(tight["cloned"])),
        ("Intra-speaker: Designed", float(tight["designed"])),
        ("Cloning fidelity (steps 8)", float(fidel["steps_08"])),
        ("Cloning fidelity (steps 16)", float(fidel["steps_16"])),
        ("Cloning fidelity (steps 32)", float(fidel["steps_32"])),
        ("Nearest human to Phantom", float(rq6["phantom_nearest_human_cosine_dist_mean"])),
    ]
    ys_bar = np.arange(len(kv))
    ax.barh(ys_bar, [v for _, v in kv], color=["#17698A"] * 6 + ["#BF5000"], height=0.65)
    ax.grid(False)
    ax.xaxis.grid(True)
    ax.invert_yaxis()
    ax.patches[-1].set_hatch("//")
    for yi, (_, val) in enumerate(kv):
        ax.text(val + 0.015, yi, f"{val:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.0, 1.02)
    ax.set_yticks(ys_bar)
    ax.set_yticklabels([k for k, _ in kv])
    ax.set_xlabel("Cosine similarity   ·   Hatched bar: cosine distance")
    ax.set_title("D0   /   ECAPA-TDNN speaker identity")
    _save_fig(
        fig,
        figs_dir,
        "fig15_rq6_identity_ecapa",
        "RQ6 ECAPA-TDNN identity manifold summary on D0",
        ["data/v2/p11/d0_p11_statistics.json"],
        manifest,
    )

    fig, ax = plt.subplots(figsize=(8.8, 4.25))
    for f in p13["finalists_5000"]:
        hours = f["cost"]["est_total_phase2_h"]
        power = 100 * f["min_primary_power_refined"]
        scenario = f["scenario"][0]
        color, marker = ("#0072B2", "s") if scenario == "B" else ("#BF5000", "o")
        ax.scatter(hours, power, color=color, marker=marker, s=65)
        label = f"{scenario}   {f['n_d2_speakers']} × {f['prompts_per_speaker']}"
        ax.annotate(
            label,
            (hours, power),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            weight="bold",
        )
    ax.margins(x=0.1, y=0.23)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    ax.set(
        title="P13   /   Power and compute cost for six candidate designs",
        xlabel="Estimated active hours   ·   A: with clones   /   B: no new clones",
        ylabel="Minimum primary power (%)",
    )
    _save_fig(
        fig,
        figs_dir,
        "fig16_p13_power_curves",
        "P13 hierarchical power vs active compute hours for design finalists",
        ["data/v2/p13/p13_power_simulations.json"],
        manifest,
    )

    ceer = gen["cohort_eer_matrix"]
    cohs = ["D0", "D2", "D3", "D4"]
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    values = np.array([[ceer[c][c4b][d] for c in cohs] for d in DETECTOR_ORDER])
    _matrix(
        ax,
        values,
        ["D0\nOmniVoice", "D2\nOmniVoice", "D3\nSupertonic-3", "D4\nMLAAD-tiny"],
        "C4b   /   EER (%) with the lowest rate highlighted per cohort",
        highlight_min=True,
    )
    _save_fig(
        fig,
        figs_dir,
        "fig17_cross_cohort_generalization",
        "Cross-cohort C4b EER generalization across D0, D2, D3, and D4",
        ["data/v2/p18/generalization_matrix.json"],
        manifest,
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.45), gridspec_kw={"wspace": 0.55})
    for ax, key, title, precision in [
        (axes[0], "degradation_c4b_minus_base_eer", "C4b − baseline EER (pp)", 2),
        (axes[1], "calibration_drift_c4b_act_minus_min_dcf", "C4b actDCF (D1) − minDCF", 3),
    ]:
        values = np.array([[gen[key][c][d] for c in cohs[1:]] for d in DETECTOR_ORDER])
        _matrix(ax, values, cohs[1:], title, precision=precision)
    fig.text(
        0.5,
        0.01,
        "Baseline: C0 for D2/D3, normalized audio for D4   ·   Bars show absolute size within each panel",
        ha="center",
        fontsize=10,
    )
    _save_fig(
        fig,
        figs_dir,
        "fig18_verdict_synthesis",
        "Unified degradation vs calibration drift synthesis across D2, D3, and D4",
        ["data/v2/p18/generalization_matrix.json"],
        manifest,
    )

    manifest_path = figs_dir / "figures_manifest.json"
    atomic_write_json(manifest_path, {"n_figures": len(manifest), "figures": manifest})
    return {
        "figs_dir": str(figs_dir),
        "n_figures": len(manifest),
        "manifest_path": str(manifest_path),
        "figures": manifest,
    }
