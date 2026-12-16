"""Pipeline P6: Biometric Statistical Evaluation, Auto-LaTeX Compiler & Vector Figures (Gate G6)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rich.console import Console
from safetensors.numpy import load_file as load_safetensors

from tracespoof.config import load_configs
from tracespoof.db import ManifestDB
from tracespoof.metrics.biometric import (
    compute_min_dcf_and_threshold,
    compute_rocch_eer,
    evaluate_biometrics,
    fit_logistic_calibrator,
    holm_bonferroni,
    speaker_cluster_bootstrap,
)

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

console = Console()

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
    "gray": "#666666",
}

DETECTOR_LABELS = {
    "aasist": "AASIST",
    "rawnet2": "RawNet2",
    "ssl_aasist_xlsr": "XLS-R 300M",
    "wavlm_forensic": "WavLM-Base+",
}

DETECTOR_COLORS = {
    "aasist": OKABE_ITO["blue"],
    "rawnet2": OKABE_ITO["orange"],
    "ssl_aasist_xlsr": OKABE_ITO["green"],
    "wavlm_forensic": OKABE_ITO["vermilion"],
}

CONDITION_ORDER = [
    "C0_clean_wav",
    "C1_opus_16k",
    "C2_opus_32k",
    "C3a_bg15_wav",
    "C3b_bg05_wav",
    "C4a_wild15_opus32",
    "C4b_wild05_opus32",
]

CONDITION_SHORT = {
    "C0_clean_wav": "C0 (Clean)",
    "C1_opus_16k": "C1 (Opus 16k)",
    "C2_opus_32k": "C2 (Opus 32k)",
    "C3a_bg15_wav": "C3a (BG 15dB)",
    "C3b_bg05_wav": "C3b (BG 5dB)",
    "C4a_wild15_opus32": "C4a (15dB+Op32)",
    "C4b_wild05_opus32": "C4b (5dB+Op32)",
}


@dataclass(frozen=True)
class P6Result:
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _group_by_cluster(df: pd.DataFrame) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for spk, grp in df.groupby("speaker_cluster_id", sort=True):
        out[str(spk)] = grp["llr_score"].to_numpy(dtype=np.float64)
    return out


def _paired_cluster_bootstrap_diff(
    bon_a: dict[str, np.ndarray],
    spf_a: dict[str, np.ndarray],
    bon_b: dict[str, np.ndarray],
    spf_b: dict[str, np.ndarray],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261207,
) -> dict[str, float]:
    """Paired speaker-cluster bootstrap for EER(A) - EER(B) in percentage points."""
    bon_keys = sorted(set(bon_a.keys()) & set(bon_b.keys()))
    spf_keys_a = sorted(spf_a.keys())
    spf_keys_b = sorted(spf_b.keys())
    shared_spf = sorted(set(spf_keys_a) & set(spf_keys_b))

    all_bon_a = np.concatenate([bon_a[k] for k in bon_keys])
    all_spf_a = np.concatenate([spf_a[k] for k in spf_keys_a])
    all_bon_b = np.concatenate([bon_b[k] for k in bon_keys])
    all_spf_b = np.concatenate([spf_b[k] for k in spf_keys_b])

    eer_a = compute_rocch_eer(all_bon_a, all_spf_a) * 100.0
    eer_b = compute_rocch_eer(all_bon_b, all_spf_b) * 100.0
    point_diff = eer_a - eer_b

    rng = np.random.default_rng(seed)
    nb = len(bon_keys)
    diffs = np.empty(n_bootstrap, dtype=np.float64)

    use_paired_spf = len(shared_spf) == len(spf_keys_a) == len(spf_keys_b) and len(shared_spf) > 0
    ns_a = len(spf_keys_a)
    ns_b = len(spf_keys_b)

    for i in range(n_bootstrap):
        b_idx = rng.integers(0, nb, size=nb)
        ba_s = np.concatenate([bon_a[bon_keys[j]] for j in b_idx])
        bb_s = np.concatenate([bon_b[bon_keys[j]] for j in b_idx])
        if use_paired_spf:
            s_idx = rng.integers(0, len(shared_spf), size=len(shared_spf))
            sa_s = np.concatenate([spf_a[shared_spf[j]] for j in s_idx])
            sb_s = np.concatenate([spf_b[shared_spf[j]] for j in s_idx])
        else:
            sa_idx = rng.integers(0, ns_a, size=ns_a)
            sb_idx = rng.integers(0, ns_b, size=ns_b)
            sa_s = np.concatenate([spf_a[spf_keys_a[j]] for j in sa_idx])
            sb_s = np.concatenate([spf_b[spf_keys_b[j]] for j in sb_idx])
        diffs[i] = (compute_rocch_eer(ba_s, sa_s) - compute_rocch_eer(bb_s, sb_s)) * 100.0

    ci_lo = float(np.quantile(diffs, 0.025))
    ci_hi = float(np.quantile(diffs, 0.975))
    # Two-sided bootstrap p-value against H0: diff == 0
    p_pos = float(np.mean(diffs >= 0.0))
    p_neg = float(np.mean(diffs <= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    p_val = max(p_val, 1.0 / (n_bootstrap + 1))

    return {
        "eer_a_pct": round(eer_a, 3),
        "eer_b_pct": round(eer_b, 3),
        "delta_eer_pct": round(point_diff, 3),
        "ci_lo": round(ci_lo, 3),
        "ci_hi": round(ci_hi, 3),
        "p_value": round(p_val, 6),
    }


def _synergy_cluster_bootstrap(
    by_cond_bon: dict[str, dict[str, np.ndarray]],
    by_cond_spf: dict[str, dict[str, np.ndarray]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261207,
) -> dict[str, float]:
    """Bootstrap interaction H3: EER(C4b) - (EER(C2) + EER(C3b) - EER(C0)) in pp."""
    conds = ("C0_clean_wav", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32")
    bon_keys = sorted(set.intersection(*(set(by_cond_bon[c].keys()) for c in conds)))
    spf_keys = sorted(set.intersection(*(set(by_cond_spf[c].keys()) for c in conds)))

    def _eer_of(c: str, bk: list[str], sk: list[str]) -> float:
        b = np.concatenate([by_cond_bon[c][k] for k in bk])
        s = np.concatenate([by_cond_spf[c][k] for k in sk])
        return compute_rocch_eer(b, s) * 100.0

    e0 = _eer_of("C0_clean_wav", bon_keys, spf_keys)
    e2 = _eer_of("C2_opus_32k", bon_keys, spf_keys)
    e3b = _eer_of("C3b_bg05_wav", bon_keys, spf_keys)
    e4b = _eer_of("C4b_wild05_opus32", bon_keys, spf_keys)
    point_syn = e4b - (e2 + e3b - e0)

    rng = np.random.default_rng(seed)
    nb, ns = len(bon_keys), len(spf_keys)
    vals = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        bk = [bon_keys[j] for j in rng.integers(0, nb, size=nb)]
        sk = [spf_keys[j] for j in rng.integers(0, ns, size=ns)]
        vals[i] = (
            _eer_of("C4b_wild05_opus32", bk, sk)
            - (_eer_of("C2_opus_32k", bk, sk) + _eer_of("C3b_bg05_wav", bk, sk) - _eer_of("C0_clean_wav", bk, sk))
        )

    ci_lo = float(np.quantile(vals, 0.025))
    ci_hi = float(np.quantile(vals, 0.975))
    p_val = min(1.0, 2.0 * min(float(np.mean(vals >= 0.0)), float(np.mean(vals <= 0.0))))
    p_val = max(p_val, 1.0 / (n_bootstrap + 1))

    return {
        "eer_c0": round(e0, 3),
        "eer_c2": round(e2, 3),
        "eer_c3b": round(e3b, 3),
        "eer_c4b": round(e4b, 3),
        "synergy_pp": round(point_syn, 3),
        "ci_lo": round(ci_lo, 3),
        "ci_hi": round(ci_hi, 3),
        "p_value": round(p_val, 6),
    }


def _fmt_p(p: float) -> str:
    if p < 0.001:
        return "$<0.001$"
    if p < 0.01:
        return f"${p:.3f}$"
    return f"${p:.2f}$"


def _tex_safe_macro_name(raw: str) -> str:
    """Convert identifier to pure-alphabetic TeX command name (digits -> words)."""
    digit_map = {
        "0": "Zero",
        "1": "One",
        "2": "Two",
        "3": "Three",
        "4": "Four",
        "5": "Five",
        "6": "Six",
        "7": "Seven",
        "8": "Eight",
        "9": "Nine",
    }
    out = []
    for ch in raw:
        if ch.isalpha():
            out.append(ch)
        elif ch in digit_map:
            out.append(digit_map[ch])
    return "".join(out)


def _generate_macros(
    main_grid: dict[str, dict[str, dict[str, Any]]],
    proto_b: dict[str, dict[str, dict[str, Any]]],
    hypotheses: dict[str, Any],
    manifold: dict[str, Any],
    corpus_stats: dict[str, Any],
    out_path: Path,
) -> int:
    """Write paper/generated/results_macros.tex with zero NaN/TODO values."""
    lines = [
        "% Auto-generated by TRACE-Spoof Pipeline P6. Do not edit manually.",
        f"\\newcommand{{\\corpusSpeakers}}{{{corpus_stats['n_speakers']}}}",
        f"\\newcommand{{\\corpusPrompts}}{{{corpus_stats['n_prompts']}}}",
        f"\\newcommand{{\\corpusMasters}}{{{corpus_stats['n_masters']}}}",
        f"\\newcommand{{\\corpusTrials}}{{{corpus_stats['n_trials']}}}",
        f"\\newcommand{{\\corpusScores}}{{{corpus_stats['n_scores']}}}",
    ]

    det_short = {
        "aasist": "Aasist",
        "rawnet2": "Rawnet",
        "ssl_aasist_xlsr": "Xlsr",
        "wavlm_forensic": "Wavlm",
    }
    cond_short = {
        "C0_clean_wav": "Clean",
        "C1_opus_16k": "OpusSixteen",
        "C2_opus_32k": "OpusThirtyTwo",
        "C3a_bg15_wav": "BgFifteen",
        "C3b_bg05_wav": "BgFive",
        "C4a_wild15_opus32": "WildFifteen",
        "C4b_wild05_opus32": "WildFive",
    }

    for det_id, c_map in main_grid.items():
        d_tok = det_short.get(det_id, _tex_safe_macro_name(det_id))
        for cid, m in c_map.items():
            c_tok = cond_short.get(cid, _tex_safe_macro_name(cid))
            lines.append(f"\\newcommand{{\\eer{d_tok}{c_tok}}}{{{m['eer_pct']:.2f}}}")
            lines.append(f"\\newcommand{{\\mindcf{d_tok}{c_tok}}}{{{m['min_dcf']:.3f}}}")
            lines.append(f"\\newcommand{{\\cllr{d_tok}{c_tok}}}{{{m['cllr_bits']:.3f}}}")

    for det_id, c_map in proto_b.items():
        d_tok = det_short.get(det_id, _tex_safe_macro_name(det_id))
        m4 = c_map.get("C4b_wild05_opus32", {})
        if m4:
            lines.append(f"\\newcommand{{\\farLocked{d_tok}WildFive}}{{{m4['far_at_tau_pct']:.2f}}}")
            lines.append(f"\\newcommand{{\\actdcfLocked{d_tok}WildFive}}{{{m4['act_dcf']:.3f}}}")
            lines.append(f"\\newcommand{{\\cllrLocked{d_tok}WildFive}}{{{m4['cllr_bits']:.3f}}}")

    # Manifold macros
    fid = manifold.get("cloning_fidelity_cosine", {})
    tight = manifold.get("intra_profile_tightness_cosine", {})
    lines.append(f"\\newcommand{{\\ecapaFidEight}}{{{fid.get('steps_08', 0.0):.3f}}}")
    lines.append(f"\\newcommand{{\\ecapaFidSixteen}}{{{fid.get('steps_16', 0.0):.3f}}}")
    lines.append(f"\\newcommand{{\\ecapaFidThirtyTwo}}{{{fid.get('steps_32', 0.0):.3f}}}")
    lines.append(f"\\newcommand{{\\ecapaTightBonafide}}{{{tight.get('bonafide', 0.0):.3f}}}")
    lines.append(f"\\newcommand{{\\ecapaTightCloned}}{{{tight.get('cloned', 0.0):.3f}}}")
    lines.append(f"\\newcommand{{\\ecapaTightDesigned}}{{{tight.get('designed', 0.0):.3f}}}")
    lines.append(
        f"\\newcommand{{\\phantomBioDistMean}}{{{manifold.get('phantom_to_human_cosine_dist_mean', 0.0):.3f}}}"
    )

    # Hypothesis summary macros (C4b / C0)
    for h_key in ("H1_steps_32_vs_8", "H2_designed_vs_cloned"):
        for det_id, d_map in hypotheses.get(h_key, {}).items():
            d_tok = det_short.get(det_id, _tex_safe_macro_name(det_id))
            prefix = "hOne" if h_key.startswith("H1") else "hTwo"
            for cid in ("C0_clean_wav", "C4b_wild05_opus32"):
                if cid in d_map:
                    c_tok = cond_short[cid]
                    lines.append(
                        f"\\newcommand{{\\{prefix}Delta{d_tok}{c_tok}}}{{{d_map[cid]['delta_eer_pct']:+.2f}}}"
                    )

    for det_id, h3 in hypotheses.get("H3_synergy", {}).items():
        d_tok = det_short.get(det_id, _tex_safe_macro_name(det_id))
        lines.append(f"\\newcommand{{\\hThreeSyn{d_tok}}}{{{h3['synergy_pp']:+.2f}}}")

    h4_c4b = hypotheses.get("H4_wavlm_vs_xlsr", {}).get("C4b_wild05_opus32")
    if h4_c4b:
        lines.append(f"\\newcommand{{\\hFourDeltaWildFive}}{{{h4_c4b['delta_eer_pct']:+.2f}}}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines) - 1


def _generate_tables(
    corpus_stats: dict[str, Any],
    main_grid: dict[str, dict[str, dict[str, Any]]],
    genesis_grid: dict[str, dict[str, dict[str, Any]]],
    cross_lang: dict[str, dict[str, dict[str, Any]]],
    proto_b: dict[str, dict[str, dict[str, Any]]],
    hypotheses: dict[str, Any],
    tables_dir: Path,
) -> list[Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Table 1: Corpus statistics
    t1 = tables_dir / "tab1_corpus.tex"
    t1_lines = [
        "% Auto-generated by Pipeline P6",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Summary of the \\textsc{TRACE-Spoof} symmetric factorial benchmark (EN + IT).}",
        "\\label{tab:corpus}",
        "\\footnotesize",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "\\textbf{Dimension / Subset} & \\textbf{EN} & \\textbf{IT} & \\textbf{Total} \\\\",
        "\\midrule",
        f"Real Speakers (5M + 5F / lang) & {corpus_stats['speakers_en']} & {corpus_stats['speakers_it']} & {corpus_stats['n_speakers']} \\\\",
        f"Aligned Prompts (disjoint from enroll) & {corpus_stats['prompts_en']} & {corpus_stats['prompts_it']} & {corpus_stats['n_prompts']} \\\\",
        f"Bonafide Masters & {corpus_stats['bonafide_en']} & {corpus_stats['bonafide_it']} & {corpus_stats['bonafide_total']} \\\\",
        f"Zero-Shot Cloned Masters ($8/16/32$ steps) & {corpus_stats['cloned_en']} & {corpus_stats['cloned_it']} & {corpus_stats['cloned_total']} \\\\",
        f"Phantom Designed Masters ($8/16/32$ steps) & {corpus_stats['designed_en']} & {corpus_stats['designed_it']} & {corpus_stats['designed_total']} \\\\",
        "\\midrule",
        f"Total Master Utterances & {corpus_stats['masters_en']} & {corpus_stats['masters_it']} & {corpus_stats['n_masters']} \\\\",
        f"Symmetric Channel Trials ($\\times 7$ conds) & {corpus_stats['trials_en']} & {corpus_stats['trials_it']} & {corpus_stats['n_trials']} \\\\",
        f"Detector Inference Scores ($\\times 4$ models) & {corpus_stats['scores_en']} & {corpus_stats['scores_it']} & {corpus_stats['n_scores']} \\\\",
        f"Mean Trial Duration (s) & {corpus_stats['mean_dur_en']:.2f} & {corpus_stats['mean_dur_it']:.2f} & {corpus_stats['mean_dur_all']:.2f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    t1.write_text("\n".join(t1_lines) + "\n", encoding="utf-8")
    written.append(t1)

    # Table 2: Master Condition-Matched EER (%) and minDCF [CI 95%]
    t2 = tables_dir / "tab2_main_results.tex"
    det_ids = list(DETECTOR_LABELS.keys())
    t2_lines = [
        "% Auto-generated by Pipeline P6",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Protocol A (Condition-Matched): ROCCH-EER (\\%) [95\\% cluster CI] and normalized minDCF ($P_{\\text{tar}}=0.95$) across the 7 symmetric acoustic/Opus channels.}",
        "\\label{tab:main_results}",
        "\\scriptsize",
        "\\begin{tabular}{l" + "cc" * len(det_ids) + "}",
        "\\toprule",
        "\\textbf{Condition} & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{DETECTOR_LABELS[d]}}}}}" for d in det_ids)
        + " \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
        " & " + " & ".join("EER (\\%) [CI] & minDCF" for _ in det_ids) + " \\\\",
        "\\midrule",
    ]
    for cid in CONDITION_ORDER:
        cells = [CONDITION_SHORT[cid]]
        for d in det_ids:
            m = main_grid[d][cid]
            cells.append(f"{m['eer_pct']:.2f} [{m['eer_ci_lo']:.1f}, {m['eer_ci_hi']:.1f}]")
            cells.append(f"{m['min_dcf']:.3f}")
        t2_lines.append(" & ".join(cells) + " \\\\")
    t2_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ]
    )
    t2.write_text("\n".join(t2_lines) + "\n", encoding="utf-8")
    written.append(t2)

    # Table 3: Disaggregated Voice Genesis (Designed vs Cloned) x Diffusion Steps (8, 16, 32)
    t3 = tables_dir / "tab3_genesis_steps.tex"
    t3_lines = [
        "% Auto-generated by Pipeline P6",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Disaggregated ROCCH-EER (\\%) by Voice Genesis (Cloned vs.\\ Phantom Designed) and Diffusion Steps ($8, 16, 32$) with Holm-Bonferroni adjusted $p$-values for H1 ($32-8$) and H2 (Designed$-$Cloned).}",
        "\\label{tab:genesis_steps}",
        "\\scriptsize",
        "\\begin{tabular}{llccccccrr}",
        "\\toprule",
        "\\textbf{Detector} & \\textbf{Cond.} & \\textbf{Cln-8} & \\textbf{Cln-16} & \\textbf{Cln-32} & \\textbf{Dsn-8} & \\textbf{Dsn-16} & \\textbf{Dsn-32} & \\textbf{H1 $\\Delta$ ($p_{\\text{adj}}$)} & \\textbf{H2 $\\Delta$ ($p_{\\text{adj}}$)} \\\\",
        "\\midrule",
    ]
    for d in det_ids:
        for idx, cid in enumerate(("C0_clean_wav", "C2_opus_32k", "C4b_wild05_opus32")):
            g = genesis_grid[d][cid]
            h1 = hypotheses["H1_steps_32_vs_8"][d][cid]
            h2 = hypotheses["H2_designed_vs_cloned"][d][cid]
            d_lbl = DETECTOR_LABELS[d] if idx == 0 else ""
            row = [
                d_lbl,
                CONDITION_SHORT[cid],
                f"{g['cloned_8']:.2f}",
                f"{g['cloned_16']:.2f}",
                f"{g['cloned_32']:.2f}",
                f"{g['designed_8']:.2f}",
                f"{g['designed_16']:.2f}",
                f"{g['designed_32']:.2f}",
                f"{h1['delta_eer_pct']:+.2f} ({_fmt_p(h1['p_adj'])})",
                f"{h2['delta_eer_pct']:+.2f} ({_fmt_p(h2['p_adj'])})",
            ]
            t3_lines.append(" & ".join(row) + " \\\\")
        if d != det_ids[-1]:
            t3_lines.append("\\midrule")
    t3_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ]
    )
    t3.write_text("\n".join(t3_lines) + "\n", encoding="utf-8")
    written.append(t3)

    # Table 4: Cross-Lingual (EN vs IT) + Protocol B Cross-Condition Calibration Shift
    t4 = tables_dir / "tab4_crosslingual_calib.tex"
    t4_lines = [
        "% Auto-generated by Pipeline P6",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Cross-lingual EER (\\%, EN vs.\\ IT) and Protocol B Cross-Condition Calibration Shift at locked laboratory threshold $\\tau^*_{\\text{C0}}$ (actDCF, Spoof FAR \\%, and $C_{\\text{llr}}$ in bits).}",
        "\\label{tab:crosslingual_calib}",
        "\\scriptsize",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "\\textbf{Detector} & \\textbf{Condition} & \\textbf{EN EER (\\%)} & \\textbf{IT EER (\\%)} & \\textbf{actDCF ($\\tau^*_{\\text{C0}}$)} & \\textbf{FAR (\\%, $\\tau^*_{\\text{C0}}$)} & \\textbf{$C_{\\text{llr}}$ (bits)} \\\\",
        "\\midrule",
    ]
    for d in det_ids:
        for idx, cid in enumerate(("C0_clean_wav", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32")):
            cl = cross_lang[d][cid]
            pb = proto_b[d][cid]
            d_lbl = DETECTOR_LABELS[d] if idx == 0 else ""
            row = [
                d_lbl,
                CONDITION_SHORT[cid],
                f"{cl['en_eer_pct']:.2f}",
                f"{cl['it_eer_pct']:.2f}",
                f"{pb['act_dcf']:.3f}",
                f"{pb['far_at_tau_pct']:.2f}",
                f"{pb['cllr_bits']:.3f}",
            ]
            t4_lines.append(" & ".join(row) + " \\\\")
        if d != det_ids[-1]:
            t4_lines.append("\\midrule")
    t4_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ]
    )
    t4.write_text("\n".join(t4_lines) + "\n", encoding="utf-8")
    written.append(t4)

    return written


def _plot_fig1_protocol(out_pdf: Path) -> None:
    """Fig. 1: Architectural diagram of the symmetric 3-axis TRACE-Spoof factorial matrix."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, color: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=1.2,
            edgecolor=color,
            facecolor="#F9FAFB",
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontweight="bold", fontsize=8.5, color=color)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.5, color="#1F2937")

    _box(
        0.2,
        2.45,
        2.6,
        1.45,
        "1. Bonafide Masters",
        "20 Speakers (10 EN, 10 IT)\n25 disjoint prompts/spk\n= 500 clean masters",
        OKABE_ITO["blue"],
    )
    _box(
        0.2,
        0.35,
        2.6,
        1.75,
        "2. Diffusion Synthesis (P2)",
        "Zero-Shot Cloned (20 profiles)\nPhantom Designed (20 profiles)\n× Steps {8, 16, 32}\n= 3,000 spoof masters",
        OKABE_ITO["vermilion"],
    )
    _box(
        3.55,
        0.8,
        2.85,
        2.65,
        "3. Symmetric Channel Chain (P3)",
        "16 kHz VHQ soxr + -23 LUFS\nExact prompt-paired BG (P.56 SNR)\nDEMAND + HTDemucs Video Stems\nlibopus 48k -> 16k PCM16\nC0, C1, C2, C3a, C3b, C4a, C4b\n= 24,500 eval trials",
        OKABE_ITO["green"],
    )
    _box(
        7.15,
        0.8,
        2.65,
        2.65,
        "4. Zoo & Forensics (P4–P6)",
        "AASIST | RawNet2\nXLS-R 300M | WavLM-Base+\n= 98,000 LLR scores\nWelch PSD + Band Occlusion\nECAPA-TDNN Manifold\nCluster Bootstrap (B=2000)",
        OKABE_ITO["purple"],
    )

    arrow_kw = {"arrowstyle": "->", "lw": 1.3, "color": "#374151"}
    ax.annotate("", xy=(3.52, 2.7), xytext=(2.85, 3.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.52, 1.55), xytext=(2.85, 1.25), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.12, 2.12), xytext=(6.45, 2.12), arrowprops=arrow_kw)

    ax.set_title("TRACE-Spoof Symmetric Factorial Architecture (Zero Channel/Lexical Shortcut)", fontsize=10, fontweight="bold", pad=4)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def _plot_fig2_trajectory(
    genesis_ci: dict[str, dict[str, dict[str, tuple[float, float, float]]]],
    out_pdf: Path,
) -> None:
    """Fig. 2: EER curves (with 95% CI bands) along steps {8,16,32} for cloned vs designed across C0, C2, C4b."""
    det_ids = list(DETECTOR_LABELS.keys())
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.7), sharey=True)
    steps = [8, 16, 32]
    cond_styles = [
        ("C0_clean_wav", "C0 Clean", OKABE_ITO["blue"]),
        ("C2_opus_32k", "C2 Opus 32k", OKABE_ITO["orange"]),
        ("C4b_wild05_opus32", "C4b Wild 5dB+Op32", OKABE_ITO["vermilion"]),
    ]

    for ax, det_id in zip(axes, det_ids, strict=True):
        for cid, c_lbl, col in cond_styles:
            for src, ls, marker, s_lbl in (
                ("cloned", "-", "o", "Cloned"),
                ("designed", "--", "s", "Designed"),
            ):
                ys, lo, hi = [], [], []
                for st in steps:
                    pt, c_lo, c_hi = genesis_ci[det_id][cid][f"{src}_{st}"]
                    ys.append(pt)
                    lo.append(c_lo)
                    hi.append(c_hi)
                label = f"{c_lbl} ({s_lbl})" if det_id == det_ids[0] else None
                ax.plot(steps, ys, linestyle=ls, marker=marker, markersize=4, color=col, label=label, lw=1.4)
                ax.fill_between(steps, lo, hi, color=col, alpha=0.10)
        ax.set_title(DETECTOR_LABELS[det_id], fontweight="bold")
        ax.set_xticks(steps)
        ax.set_xlabel("Diffusion Steps")
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].set_ylabel("ROCCH-EER (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False)
    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def _plot_fig3_spectral_causality(
    acoustics_df: pd.DataFrame,
    trials_df: pd.DataFrame,
    subband_df: pd.DataFrame,
    out_pdf: Path,
) -> None:
    """Fig. 3: Differential Welch PSD (spoof - bonafide) + Sub-Band Causal Occlusion Heatmap."""
    merged = acoustics_df.merge(
        trials_df[["trial_id", "condition_id", "label"]], on="trial_id", how="inner"
    )
    bands = ["B1_0_1k", "B2_1_2k", "B3_2_4k", "B4_4_8k"]
    band_labels = ["0–1 kHz", "1–2 kHz", "2–4 kHz", "4–8 kHz"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.1), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Left: Delta PSD (spoof - bonafide) in dB across C0, C2, C4b
    x = np.arange(len(bands))
    width = 0.25
    for idx, (cid, lbl, col) in enumerate(
        [
            ("C0_clean_wav", "C0 Clean", OKABE_ITO["blue"]),
            ("C2_opus_32k", "C2 Opus 32k", OKABE_ITO["orange"]),
            ("C4b_wild05_opus32", "C4b 5dB+Op32", OKABE_ITO["vermilion"]),
        ]
    ):
        sub = merged[merged["condition_id"] == cid]
        bon = sub[sub["label"] == "bonafide"]
        spf = sub[sub["label"] == "spoof"]
        deltas = [float(spf[f"psd_db_{b}"].mean() - bon[f"psd_db_{b}"].mean()) for b in bands]
        ax1.bar(x + (idx - 1) * width, deltas, width=width, label=lbl, color=col, alpha=0.9)

    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(band_labels)
    ax1.set_ylabel(r"$\Delta$PSD (Spoof $-$ Bonafide, dB)")
    ax1.set_title("(a) Sub-Band Spectral Divergence", fontweight="bold")
    ax1.legend(frameon=False, loc="best")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Right: Causal occlusion heatmap (mean |delta_llr| on spoof clips)
    det_ids = list(DETECTOR_LABELS.keys())
    spf_occ = subband_df[subband_df["label"] == "spoof"]
    mat = np.zeros((len(det_ids), len(bands)), dtype=np.float64)
    for r, d in enumerate(det_ids):
        for c, b in enumerate(bands):
            s = spf_occ[(spf_occ["detector_id"] == d) & (spf_occ["band"] == b)]["delta_llr"]
            mat[r, c] = float(np.mean(np.abs(s))) if len(s) > 0 else 0.0

    im = ax2.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(np.arange(len(bands)))
    ax2.set_xticklabels(band_labels)
    ax2.set_yticks(np.arange(len(det_ids)))
    ax2.set_yticklabels([DETECTOR_LABELS[d] for d in det_ids])
    ax2.set_title(r"(b) Causal Occlusion ($|\Delta\mathrm{LLR}|$ on Spoof)", fontweight="bold")
    for r in range(len(det_ids)):
        for c in range(len(bands)):
            ax2.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def _plot_fig4_calibration_shift(
    scores_df: pd.DataFrame,
    tau_c0: dict[str, float],
    proto_b: dict[str, dict[str, dict[str, Any]]],
    out_pdf: Path,
) -> None:
    """Fig. 4: LLR distribution shift from C0 to C4b with locked C0 threshold tau*."""
    det_ids = list(DETECTOR_LABELS.keys())
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2))
    axes_flat = axes.ravel()

    for ax, det_id in zip(axes_flat, det_ids, strict=True):
        sub = scores_df[scores_df["detector_id"] == det_id]
        for cid, col_b, col_s, ls, prefix in (
            ("C0_clean_wav", OKABE_ITO["blue"], OKABE_ITO["orange"], "-", "C0"),
            ("C4b_wild05_opus32", OKABE_ITO["sky"], OKABE_ITO["vermilion"], "--", "C4b"),
        ):
            sc = sub[sub["condition_id"] == cid]
            bon = sc[sc["label"] == "bonafide"]["llr_score"].to_numpy()
            spf = sc[sc["label"] == "spoof"]["llr_score"].to_numpy()
            # Clip extreme outliers for readable histogram
            lo, hi = np.quantile(np.concatenate([bon, spf]), [0.01, 0.99])
            bins = np.linspace(lo, hi, 35)
            ax.hist(bon, bins=bins, density=True, histtype="step", lw=1.4, linestyle=ls, color=col_b, label=f"{prefix} Bonafide")
            ax.hist(spf, bins=bins, density=True, histtype="step", lw=1.4, linestyle=ls, color=col_s, label=f"{prefix} Spoof")

        tau = tau_c0[det_id]
        ax.axvline(tau, color="black", linestyle=":", lw=1.3, label=r"$\tau^*_{\mathrm{C0}}$")
        far_c4b = proto_b[det_id]["C4b_wild05_opus32"]["far_at_tau_pct"]
        cllr_c4b = proto_b[det_id]["C4b_wild05_opus32"]["cllr_bits"]
        ax.set_title(f"{DETECTOR_LABELS[det_id]}  (C4b FAR={far_c4b:.1f}%, $C_{{llr}}$={cllr_c4b:.2f})", fontweight="bold", fontsize=8.8)
        ax.set_xlabel("LLR Score (higher = bonafide)")
        ax.set_ylabel("Density")
        ax.grid(True, linestyle=":", alpha=0.35)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=False)
    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def _plot_fig5_phantom_manifold(
    ecapa_mat: np.ndarray,
    c0_meta: pd.DataFrame,
    manifold: dict[str, Any],
    out_pdf: Path,
) -> None:
    """Fig. 5: 2D SVD/PCA projection of ECAPA-TDNN embeddings + tightness/fidelity bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Deterministic 2D PCA via SVD (zero external dependencies)
    x_centered = ecapa_mat.astype(np.float64) - np.mean(ecapa_mat, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x_centered, full_matrices=False)
    proj = x_centered @ vt[:2].T

    for src, lbl, col, marker, alpha in (
        ("bonafide", "Bonafide (Human)", OKABE_ITO["blue"], "o", 0.55),
        ("cloned", "Zero-Shot Cloned", OKABE_ITO["orange"], "^", 0.25),
        ("designed", "Phantom Designed", OKABE_ITO["vermilion"], "s", 0.25),
    ):
        mask = (c0_meta["source_kind"] == src).to_numpy()
        ax1.scatter(proj[mask, 0], proj[mask, 1], s=10, c=col, marker=marker, alpha=alpha, label=lbl, edgecolors="none")

    ax1.set_xlabel("ECAPA-TDNN PC1")
    ax1.set_ylabel("ECAPA-TDNN PC2")
    ax1.set_title("(a) Speaker Identity Manifold (C0 Clean)", fontweight="bold")
    ax1.legend(frameon=False, markerscale=1.8, loc="best")
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Right: Identity Tightness & Cloning Fidelity
    tight = manifold.get("intra_profile_tightness_cosine", {})
    fid = manifold.get("cloning_fidelity_cosine", {})
    labels_bar = [
        "Tight.\nBonafide",
        "Tight.\nCloned",
        "Tight.\nPhantom",
        "Fidel.\n8 steps",
        "Fidel.\n16 steps",
        "Fidel.\n32 steps",
    ]
    vals_bar = [
        tight.get("bonafide", 0.0),
        tight.get("cloned", 0.0),
        tight.get("designed", 0.0),
        fid.get("steps_08", 0.0),
        fid.get("steps_16", 0.0),
        fid.get("steps_32", 0.0),
    ]
    cols_bar = [
        OKABE_ITO["blue"],
        OKABE_ITO["orange"],
        OKABE_ITO["vermilion"],
        OKABE_ITO["sky"],
        OKABE_ITO["green"],
        OKABE_ITO["purple"],
    ]
    bars = ax2.bar(np.arange(len(labels_bar)), vals_bar, color=cols_bar, alpha=0.9)
    ax2.set_xticks(np.arange(len(labels_bar)))
    ax2.set_xticklabels(labels_bar, fontsize=7.5)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Cosine Similarity")
    ax2.set_title("(b) Identity Tightness & Cloning Fidelity", fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    for b, v in zip(bars, vals_bar, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def run_p6(experiment_config: Path | None = None) -> P6Result:
    """Execute Pipeline P6: Biometric evaluation, cluster bootstrap, LaTeX & vector figures."""
    cfg = load_configs(experiment_config=experiment_config)
    root = cfg.root_dir
    db_path = root / cfg.experiment.paths.manifest_db
    store_dir = root / "data" / "store"
    gen_dir = root / "paper" / "generated"
    tables_dir = gen_dir / "tables"
    figures_dir = gen_dir / "figures"
    macros_path = gen_dir / "results_macros.tex"
    results_json_path = store_dir / "p6_results.json"

    _configure_matplotlib()

    db = ManifestDB(db_path)
    try:
        for req_gate in ("G4", "G5"):
            if not db.gate_passed(req_gate):
                return P6Result(
                    passed=False,
                    metrics={},
                    failures=[f"Prerequisite Gate {req_gate} has not passed yet."],
                )

        # Load eval_trials metadata & corpus stats
        trials_df = db.conn.execute(
            """
            SELECT trial_id, master_id, condition_id, lang, source_kind,
                   speaker_cluster_id, diffusion_steps, label, duration_s
            FROM eval_trials
            ORDER BY trial_id
            """
        ).df()

        n_speakers = int(db.conn.execute("SELECT COUNT(*) FROM speakers").fetchone()[0])
        spk_en = int(db.conn.execute("SELECT COUNT(*) FROM speakers WHERE lang='en'").fetchone()[0])
        spk_it = int(db.conn.execute("SELECT COUNT(*) FROM speakers WHERE lang='it'").fetchone()[0])
        n_prompts = int(db.conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0])
        prm_en = int(db.conn.execute("SELECT COUNT(*) FROM prompts WHERE lang='en'").fetchone()[0])
        prm_it = int(db.conn.execute("SELECT COUNT(*) FROM prompts WHERE lang='it'").fetchone()[0])
        n_masters = int(
            db.conn.execute("SELECT COUNT(*) FROM master_utterances WHERE status='VALIDATED'").fetchone()[0]
        )

        # Load Parquet & safetensors artifacts
        scores_raw = pq.read_table(store_dir / "scores.parquet").to_pandas()
        acoustics_df = pq.read_table(store_dir / "acoustics.parquet").to_pandas()
        subband_df = pq.read_table(store_dir / "subband_attribution.parquet").to_pandas()
        manifold = json.loads((store_dir / "manifold_metrics.json").read_text(encoding="utf-8"))
        ecapa_mat = load_safetensors(str(store_dir / "ecapa_embeddings.safetensors"))["ecapa_c0"]

        scores_df = scores_raw.merge(trials_df, on="trial_id", how="inner")
        c0_meta = trials_df[trials_df["condition_id"] == "C0_clean_wav"].sort_values("trial_id").reset_index(drop=True)

        dcf_cfg = cfg.experiment.evaluation.asvspoof5_dcf
        n_boot = cfg.experiment.evaluation.bootstrap_iterations
        seed = cfg.experiment.project.master_seed
        det_ids = list(DETECTOR_LABELS.keys())

        corpus_stats = {
            "n_speakers": n_speakers,
            "speakers_en": spk_en,
            "speakers_it": spk_it,
            "n_prompts": n_prompts,
            "prompts_en": prm_en,
            "prompts_it": prm_it,
            "n_masters": n_masters,
            "masters_en": int((c0_meta["lang"] == "en").sum()),
            "masters_it": int((c0_meta["lang"] == "it").sum()),
            "bonafide_en": int(((c0_meta["lang"] == "en") & (c0_meta["source_kind"] == "bonafide")).sum()),
            "bonafide_it": int(((c0_meta["lang"] == "it") & (c0_meta["source_kind"] == "bonafide")).sum()),
            "bonafide_total": int((c0_meta["source_kind"] == "bonafide").sum()),
            "cloned_en": int(((c0_meta["lang"] == "en") & (c0_meta["source_kind"] == "cloned")).sum()),
            "cloned_it": int(((c0_meta["lang"] == "it") & (c0_meta["source_kind"] == "cloned")).sum()),
            "cloned_total": int((c0_meta["source_kind"] == "cloned").sum()),
            "designed_en": int(((c0_meta["lang"] == "en") & (c0_meta["source_kind"] == "designed")).sum()),
            "designed_it": int(((c0_meta["lang"] == "it") & (c0_meta["source_kind"] == "designed")).sum()),
            "designed_total": int((c0_meta["source_kind"] == "designed").sum()),
            "n_trials": len(trials_df),
            "trials_en": int((trials_df["lang"] == "en").sum()),
            "trials_it": int((trials_df["lang"] == "it").sum()),
            "n_scores": len(scores_raw),
            "scores_en": int((scores_df["lang"] == "en").sum()),
            "scores_it": int((scores_df["lang"] == "it").sum()),
            "mean_dur_en": round(float(trials_df[trials_df["lang"] == "en"]["duration_s"].mean()), 3),
            "mean_dur_it": round(float(trials_df[trials_df["lang"] == "it"]["duration_s"].mean()), 3),
            "mean_dur_all": round(float(trials_df["duration_s"].mean()), 3),
        }

        console.print(f"[cyan]P6: Computing Protocol A/B metrics & B={n_boot} cluster bootstrap...[/cyan]")

        tau_c0: dict[str, float] = {}
        cal_c0: dict[str, tuple[float, float]] = {}
        main_grid: dict[str, dict[str, dict[str, Any]]] = {}
        proto_b: dict[str, dict[str, dict[str, Any]]] = {}
        genesis_grid: dict[str, dict[str, dict[str, float]]] = {}
        genesis_ci: dict[str, dict[str, dict[str, tuple[float, float, float]]]] = {}
        cross_lang: dict[str, dict[str, dict[str, float]]] = {}

        # Per-detector pre-grouped cluster dicts for fast hypothesis testing
        det_cond_bon: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        det_cond_spf: dict[str, dict[str, dict[str, np.ndarray]]] = {}

        for det_id in det_ids:
            ddf = scores_df[scores_df["detector_id"] == det_id]
            c0_df = ddf[ddf["condition_id"] == "C0_clean_wav"]
            c0_bon = c0_df[c0_df["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64)
            c0_spf = c0_df[c0_df["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64)

            _, tau_opt = compute_min_dcf_and_threshold(
                c0_bon,
                c0_spf,
                p_target=dcf_cfg.p_target,
                c_miss=dcf_cfg.c_miss,
                c_fa=dcf_cfg.c_fa,
            )
            tau_c0[det_id] = tau_opt
            cal_c0[det_id] = fit_logistic_calibrator(c0_bon, c0_spf)

            main_grid[det_id] = {}
            proto_b[det_id] = {}
            genesis_grid[det_id] = {}
            genesis_ci[det_id] = {}
            cross_lang[det_id] = {}
            det_cond_bon[det_id] = {}
            det_cond_spf[det_id] = {}

            for cid in CONDITION_ORDER:
                cdf = ddf[ddf["condition_id"] == cid]
                bon_df = cdf[cdf["label"] == "bonafide"]
                spf_df = cdf[cdf["label"] == "spoof"]
                bon_s = bon_df["llr_score"].to_numpy(dtype=np.float64)
                spf_s = spf_df["llr_score"].to_numpy(dtype=np.float64)

                bon_cl = _group_by_cluster(bon_df)
                spf_cl = _group_by_cluster(spf_df)
                det_cond_bon[det_id][cid] = bon_cl
                det_cond_spf[det_id][cid] = spf_cl

                # Protocol A: Condition-matched
                m_a = evaluate_biometrics(
                    bon_s,
                    spf_s,
                    p_target=dcf_cfg.p_target,
                    c_miss=dcf_cfg.c_miss,
                    c_fa=dcf_cfg.c_fa,
                    calibrator=cal_c0[det_id],
                )
                _, eer_lo, eer_hi = speaker_cluster_bootstrap(
                    bon_cl,
                    spf_cl,
                    lambda b, s: compute_rocch_eer(b, s) * 100.0,
                    n_bootstrap=n_boot,
                    seed=seed,
                )
                main_grid[det_id][cid] = {
                    "eer_pct": m_a.eer_pct,
                    "eer_ci_lo": round(eer_lo, 3),
                    "eer_ci_hi": round(eer_hi, 3),
                    "min_dcf": m_a.min_dcf,
                    "cllr_bits": m_a.cllr_bits,
                    "tau_opt": m_a.tau_opt,
                }

                # Protocol B: Locked C0 threshold
                m_b = evaluate_biometrics(
                    bon_s,
                    spf_s,
                    p_target=dcf_cfg.p_target,
                    c_miss=dcf_cfg.c_miss,
                    c_fa=dcf_cfg.c_fa,
                    fixed_threshold=tau_c0[det_id],
                    calibrator=cal_c0[det_id],
                )
                proto_b[det_id][cid] = {
                    "act_dcf": m_b.act_dcf,
                    "far_at_tau_pct": m_b.far_at_tau_pct,
                    "frr_at_tau_pct": m_b.frr_at_tau_pct,
                    "cllr_bits": m_b.cllr_bits,
                }

                # Cross-lingual EN vs IT
                en_bon = bon_df[bon_df["lang"] == "en"]["llr_score"].to_numpy(dtype=np.float64)
                en_spf = spf_df[spf_df["lang"] == "en"]["llr_score"].to_numpy(dtype=np.float64)
                it_bon = bon_df[bon_df["lang"] == "it"]["llr_score"].to_numpy(dtype=np.float64)
                it_spf = spf_df[spf_df["lang"] == "it"]["llr_score"].to_numpy(dtype=np.float64)
                cross_lang[det_id][cid] = {
                    "en_eer_pct": round(compute_rocch_eer(en_bon, en_spf) * 100.0, 3),
                    "it_eer_pct": round(compute_rocch_eer(it_bon, it_spf) * 100.0, 3),
                }

                # Disaggregated source x steps for key conditions
                if cid in ("C0_clean_wav", "C2_opus_32k", "C4b_wild05_opus32"):
                    genesis_grid[det_id][cid] = {}
                    genesis_ci[det_id][cid] = {}
                    for src in ("cloned", "designed"):
                        for st in (8, 16, 32):
                            sub_spf = spf_df[(spf_df["source_kind"] == src) & (spf_df["diffusion_steps"] == st)]
                            sub_cl = _group_by_cluster(sub_spf)
                            pt, clo, chi = speaker_cluster_bootstrap(
                                bon_cl,
                                sub_cl,
                                lambda b, s: compute_rocch_eer(b, s) * 100.0,
                                n_bootstrap=n_boot,
                                seed=seed,
                            )
                            key = f"{src}_{st}"
                            genesis_grid[det_id][cid][key] = round(pt, 3)
                            genesis_ci[det_id][cid][key] = (round(pt, 3), round(clo, 3), round(chi, 3))

        # Paired hypothesis tests H1..H4 + Holm-Bonferroni
        console.print("[cyan]P6: Running paired speaker-cluster hypothesis tests (H1–H4)...[/cyan]")
        h1_res: dict[str, dict[str, dict[str, float]]] = {}
        h2_res: dict[str, dict[str, dict[str, float]]] = {}
        h3_res: dict[str, dict[str, float]] = {}
        h4_res: dict[str, dict[str, float]] = {}

        p_collect: list[tuple[dict[str, float], float]] = []

        for det_id in det_ids:
            ddf = scores_df[scores_df["detector_id"] == det_id]
            h1_res[det_id] = {}
            h2_res[det_id] = {}
            for cid in ("C0_clean_wav", "C2_opus_32k", "C4b_wild05_opus32"):
                cdf = ddf[ddf["condition_id"] == cid]
                bon_cl = det_cond_bon[det_id][cid]
                spf_df = cdf[cdf["label"] == "spoof"]

                # H1: steps=32 vs steps=8
                s32_cl = _group_by_cluster(spf_df[spf_df["diffusion_steps"] == 32])
                s08_cl = _group_by_cluster(spf_df[spf_df["diffusion_steps"] == 8])
                r1 = _paired_cluster_bootstrap_diff(bon_cl, s32_cl, bon_cl, s08_cl, n_bootstrap=n_boot, seed=seed)
                h1_res[det_id][cid] = r1
                p_collect.append((r1, r1["p_value"]))

                # H2: designed vs cloned
                dsn_cl = _group_by_cluster(spf_df[spf_df["source_kind"] == "designed"])
                cln_cl = _group_by_cluster(spf_df[spf_df["source_kind"] == "cloned"])
                r2 = _paired_cluster_bootstrap_diff(bon_cl, dsn_cl, bon_cl, cln_cl, n_bootstrap=n_boot, seed=seed)
                h2_res[det_id][cid] = r2
                p_collect.append((r2, r2["p_value"]))

            # H3: Synergy C4b - (C2 + C3b - C0)
            r3 = _synergy_cluster_bootstrap(
                det_cond_bon[det_id], det_cond_spf[det_id], n_bootstrap=n_boot, seed=seed
            )
            h3_res[det_id] = r3
            p_collect.append((r3, r3["p_value"]))

        # H4: WavLM vs XLS-R across key conditions
        for cid in ("C0_clean_wav", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32"):
            r4 = _paired_cluster_bootstrap_diff(
                det_cond_bon["wavlm_forensic"][cid],
                det_cond_spf["wavlm_forensic"][cid],
                det_cond_bon["ssl_aasist_xlsr"][cid],
                det_cond_spf["ssl_aasist_xlsr"][cid],
                n_bootstrap=n_boot,
                seed=seed,
            )
            h4_res[cid] = r4
            p_collect.append((r4, r4["p_value"]))

        # Apply Holm-Bonferroni across all tested hypotheses
        adj_ps = holm_bonferroni([p for _, p in p_collect])
        for (target_dict, _), p_adj in zip(p_collect, adj_ps, strict=True):
            target_dict["p_adj"] = round(p_adj, 6)

        hypotheses = {
            "H1_steps_32_vs_8": h1_res,
            "H2_designed_vs_cloned": h2_res,
            "H3_synergy": h3_res,
            "H4_wavlm_vs_xlsr": h4_res,
        }

        # Generate LaTeX macros & tables
        console.print("[cyan]P6: Compiling LaTeX macros, booktabs tables & vector PDF figures...[/cyan]")
        n_macros = _generate_macros(main_grid, proto_b, hypotheses, manifold, corpus_stats, macros_path)
        table_paths = _generate_tables(
            corpus_stats, main_grid, genesis_grid, cross_lang, proto_b, hypotheses, tables_dir
        )

        # Generate 5 vector PDF figures
        fig_paths = [
            figures_dir / "fig1_protocol.pdf",
            figures_dir / "fig2_trajectory_eer.pdf",
            figures_dir / "fig3_spectral_causality.pdf",
            figures_dir / "fig4_calibration_shift.pdf",
            figures_dir / "fig5_phantom_manifold.pdf",
        ]
        _plot_fig1_protocol(fig_paths[0])
        _plot_fig2_trajectory(genesis_ci, fig_paths[1])
        _plot_fig3_spectral_causality(acoustics_df, trials_df, subband_df, fig_paths[2])
        _plot_fig4_calibration_shift(scores_df, tau_c0, proto_b, fig_paths[3])
        _plot_fig5_phantom_manifold(ecapa_mat, c0_meta, manifold, fig_paths[4])

        # Persist complete JSON summary
        full_summary = {
            "corpus": corpus_stats,
            "protocol_a_main": main_grid,
            "protocol_b_locked_c0": proto_b,
            "genesis_x_steps": genesis_grid,
            "cross_lingual": cross_lang,
            "hypotheses": hypotheses,
            "manifold": manifold,
        }
        results_json_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

        # Gate G6 verification
        failures: list[str] = []
        macro_text = macros_path.read_text(encoding="utf-8")
        if re.search(r"\b(NaN|nan|Inf|inf|TODO)\b", macro_text):
            failures.append("Found NaN/Inf/TODO in results_macros.tex")
        for tp in table_paths:
            if not tp.exists() or tp.stat().st_size < 100:
                failures.append(f"Table missing or too small: {tp.name}")
        for fp in fig_paths:
            if not fp.exists() or fp.stat().st_size < 1000:
                failures.append(f"Figure missing or too small: {fp.name}")

        passed = len(failures) == 0
        metrics = {
            "macros_count": n_macros,
            "tables_generated": len(table_paths),
            "figures_generated": len(fig_paths),
            "hypotheses_tested": len(p_collect),
            "results_json": str(results_json_path.relative_to(root)),
        }
        db.record_gate("G6", passed, metrics)
        return P6Result(passed=passed, metrics=metrics, failures=failures)
    finally:
        db.close()
