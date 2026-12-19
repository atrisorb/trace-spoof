"""Pipeline P20 — LaTeX Scientific Reports Generator & Tectonic PDF Compiler.

Generates and compiles:
1. EN Scientific Report (`reports/v2/trace_spoof_v2_report_en.{tex,pdf}`, target 25–40 pages)
2. IT Executive Synthesis (`reports/v2/trace_spoof_v2_sintesi_it.{tex,pdf}`, target 5–8 pages)
3. Technical Supplement (`reports/v2/trace_spoof_v2_supplement.{tex,pdf}`, target 20–50 pages)
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from tracespoof.research.db import ResearchDB, atomic_write_json, atomic_write_text
from tracespoof.research.p20_tables import cohort_counts
from tracespoof.research.paths import ResearchPaths


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _tex_esc(val: Any) -> str:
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


def _count_pdf_pages(pdf_path: Path) -> int:
    if not pdf_path.exists():
        return 0
    # Tectonic stores page dictionaries inside compressed object streams.
    if engine := shutil.which("pdfinfo"):
        info = subprocess.run([engine, str(pdf_path)], capture_output=True, timeout=30, check=False)
        if match := re.search(rb"^Pages:\s+(\d+)", info.stdout, re.MULTILINE):
            return int(match[1])
    raw = pdf_path.read_bytes()
    # Count PDF page objects (/Type /Page not followed by s)
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", raw))


def _compile_tex(tex_path: Path) -> dict[str, Any]:
    """Compile a .tex file to PDF using Tectonic (or fallback to xelatex/pdflatex)."""
    engine = shutil.which("tectonic") or shutil.which("xelatex") or shutil.which("pdflatex")
    if not engine:
        return {"compiled": False, "engine": None, "pdf": None, "pages": 0, "error": "No LaTeX engine found on PATH"}
    cmd = [engine, str(tex_path.name)]
    proc = subprocess.run(
        cmd,
        cwd=str(tex_path.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        check=False,
    )
    pdf_path = tex_path.with_suffix(".pdf")
    pages = _count_pdf_pages(pdf_path) if proc.returncode == 0 else 0
    diagnostics = proc.stderr or ""
    if proc.returncode == 0 and not pages:
        diagnostics += "\nCannot verify PDF page count. Check the output file and Poppler pdfinfo."
    return {
        "compiled": pages > 0,
        "engine": Path(engine).name,
        "pdf": str(pdf_path) if pdf_path.exists() else None,
        "pages": pages,
        "overfull_boxes": diagnostics.count("Overfull"),
        "returncode": proc.returncode,
        "stderr_tail": diagnostics[-600:],
    }


def _fig_block(fig_id: str, caption: str, width: str = "0.94\\textwidth") -> str:
    return (
        "\\begin{figure}[htbp]\n"
        "\\centering\n"
        f"\\includegraphics[width={width}]{{figures/{fig_id}.pdf}}\n"
        f"\\caption{{{_tex_esc(caption)}}}\n"
        f"\\label{{fig:{fig_id}}}\n"
        "\\end{figure}\n"
    )


def _tab_input(tab_id: str) -> str:
    return f"\\input{{tables/{tab_id}.tex}}\n"


def _fmt(val: Any, nd: int = 2) -> str:
    if val is None:
        return "N/A"
    try:
        return f"{float(val):.{nd}f}"
    except (TypeError, ValueError):
        return _tex_esc(val)


def _build_en_report_tex(ctx: dict[str, Any]) -> str:
    d0, d2 = ctx["counts"]["D0"], ctx["counts"]["D2"]
    p18 = ctx["p18"]
    gen = ctx["gen"]
    p19 = ctx["p19"]
    ceer = gen.get("cohort_eer_matrix", {})
    rc = gen.get("rank_correlations_c4b", {})

    d2_c4b_raw = _fmt(ceer.get("D2", {}).get("C4b_wild05_opus32", {}).get("rawnet2"))
    d2_c4b_wlm = _fmt(ceer.get("D2", {}).get("C4b_wild05_opus32", {}).get("wavlm_forensic"))
    d3_c4b_ssl = _fmt(ceer.get("D3", {}).get("C4b_wild05_opus32", {}).get("ssl_aasist_xlsr"))
    d3_c4b_raw = _fmt(ceer.get("D3", {}).get("C4b_wild05_opus32", {}).get("rawnet2"))
    d4_c4b_wlm = _fmt(ceer.get("D4", {}).get("C4b_wild05_opus32", {}).get("wavlm_forensic"))
    d4_c4b_ssl = _fmt(ceer.get("D4", {}).get("C4b_wild05_opus32", {}).get("ssl_aasist_xlsr"))
    d4_c4b_raw = _fmt(ceer.get("D4", {}).get("C4b_wild05_opus32", {}).get("rawnet2"))
    d4_n = p18.get("n_masters", 0)
    d4_gen = p18.get("n_mlaad_unique_generators", 0)
    r1_cells = p19.get("total_cells_checked", 0)

    return rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2.2cm]{{geometry}}
\usepackage{{booktabs,graphicx,amsmath,amssymb,xcolor,longtable,tabularx,array,adjustbox,placeins,float}}
\usepackage{{hyperref}}
\sloppy
\hypersetup{{colorlinks=true,linkcolor=blue!60!black,urlcolor=blue!60!black,citecolor=blue!60!black}}
\title{{\textbf{{TRACE-Spoof 2.0: Preregistered Confirmatory, Cross-Generator, and External-Corpus Evaluation of Audio Deepfake Detectors Under Realistic Channel Degradations}}}}
\author{{TRACE-Spoof 2.0 Research Program\\ \small Benchmark v2.0 / Toolkit target v1.0.0 / Report v2.0}}
\date{{December 2026}}

\begin{{document}}
\maketitle
\tableofcontents
\clearpage

\begin{{abstract}}
We present \textbf{{TRACE-Spoof 2.0}}, a preregistered, rights-first, multi-cohort evaluation of four open-weight audio deepfake detectors (\texttt{{AASIST}}, \texttt{{RawNet2}}, \texttt{{SSL-AASIST (XLS-R)}}, and \texttt{{WavLM-Forensic}}) across {ctx['total']:,} detector scores spanning five cohorts (\texttt{{D0}} historical exploratory, \texttt{{D1}} calibration lock, \texttt{{D2}} confirmatory blinded, \texttt{{D3}} cross-generator Supertonic-3 ONNX CPU, and \texttt{{D4}} external MLAAD-tiny + disjoint MLS English). Unlike single-corpus benchmarks that conflate exploratory tuning with confirmation, TRACE-Spoof 2.0 freezes all detector polarities, clean-locked thresholds, and multichannel Platt calibration parameters on \texttt{{D1}} ($N=12$ speakers) prior to unblinding \texttt{{D2}} ($N=48$ speakers, 576 prompts, Scenario B without unauthorized voice cloning), and applies zero recalibration across \texttt{{D3}} and \texttt{{D4}}. Three central findings emerge: (1) on \texttt{{D2}}, increasing OmniVoice diffusion steps ($8 \to 32$, H1) significantly degrades SSL detectors (\texttt{{SSL-AASIST}} $+8.91$ pp EER, \texttt{{WavLM}} $+6.21$ pp, $p_{{\text{{adj}}}}=0.0018$) while \texttt{{RawNet2}} remains step-invariant ($+0.37$ pp, equivalent within $\pm 3$ pp); (2) on \texttt{{D2}} \texttt{{C4b}} (5 dB background noise + Opus 32 kbps), \texttt{{RawNet2}} achieves {d2_c4b_raw}\% EER vs {d2_c4b_wlm}\% for \texttt{{WavLM-Forensic}} (contrary to the H4 prediction), yet suffers severe Opus calibration shift under \texttt{{D1}}-frozen thresholds ($\text{{actDCF}} \approx 1.66\text{{--}}1.77$); and (3) \textbf{{detector rankings reverse across every generator cohort}}: on \texttt{{D3}} (Supertonic-3, \texttt{{C4b}}), \texttt{{SSL-AASIST (XLS-R)}} leads at {d3_c4b_ssl}\% EER ahead of \texttt{{RawNet2}} ({d3_c4b_raw}\%), whereas on \texttt{{D4}} ({d4_n} external masters across {d4_gen} MLAAD-tiny models, \texttt{{C4b}}), \texttt{{WavLM-Forensic}} leads at {d4_c4b_wlm}\% ahead of \texttt{{RawNet2}} ({d4_c4b_raw}\%) and \texttt{{SSL-AASIST}} ({d4_c4b_ssl}\%), while SSL architectures consistently preserve low \texttt{{D1}}-frozen calibration drift ($\le 0.153$) compared to severe raw-waveform drift ($+0.65\text{{--}}1.19$). All {r1_cells} cohort$\times$detector$\times$condition cells are numerically verified on CPU (R1). Independent third-party code replication has not yet been performed and is explicitly separated from external data validation (\texttt{{D4}}).
\end{{abstract}}

\section{{Executive Summary and Scientific Contributions}}
Audio deepfake detection benchmarks frequently report near-zero Equal Error Rates (EER) on clean laboratory corpora while failing catastrophically under real-world acoustic noise, lossy telephony/messaging codecs (Opus 16--32 kbps), unseen neural speech generators, and fixed deployment thresholds. TRACE-Spoof 2.0 addresses these structural weaknesses through five methodological pillars:
\begin{{enumerate}}
\item \textbf{{Rights-First Governance (Scenario B)}}: Zero unauthorized voice cloning; every asset is governed by a machine-enforced DuckDB rights matrix separating \texttt{{Open}}, \texttt{{Reproducible}}, and \texttt{{Restricted}} tiers.
\item \textbf{{Strict Exploratory--Confirmatory Separation}}: Historical cohort \texttt{{D0}} ({d0['Speakers']} speakers, {d0['Scores']:,} scores) remains cryptographically immutable; confirmatory hypotheses (\texttt{{H1}}, \texttt{{H3}}, \texttt{{H4}}) are preregistered (tag \texttt{{prereg-v2.0}}) and evaluated on \texttt{{D2}} (48 speakers, 576 prompts, {d2['Scores']:,} scores) with \texttt{{D1}}-frozen calibration ($N=12$ speakers).
\item \textbf{{Common-Offset 7-Channel Symmetric DSP}}: Identical background stems, deterministic offsets, ITU-T P.56 active-speech SNR mixing (+15 dB, +5 dB), $-23$ LUFS / $-1$ dBTP normalization, and in-memory \texttt{{libopus}} (16/32 kbps) transcoding eliminate confounding between bonafide and spoofed trials.
\item \textbf{{Cross-Generator (\texttt{{D3}}) and External-Corpus (\texttt{{D4}}) Generalization}}: Independent testing on Supertonic-3 ONNX CPU (640 masters, 17,920 scores) and ungated \texttt{{mueller91/MLAAD-tiny}} + disjoint MLS English ({d4_n} masters, {d4_gen} TTS models) without any test-set recalibration.
\item \textbf{{Four-Level Reproducibility (R1--R4)}}: CPU-only verification of all {r1_cells} cells from stored Parquet scores, deterministic hardware guards (single GPU lock on GTX 1650 4 GiB, active compute cap 336 h), and transparent release tiers.
\end{{enumerate}}

{_fig_block("fig01_architecture_pipeline", "TRACE-Spoof 2.0 end-to-end gated research pipeline (P8--P20) with blinding and rights enforcement.")}
{_tab_input("tab01_corpus_overview")}

\clearpage
\section{{Literature Review and Primary Standards}}
Modern speech anti-spoofing research is anchored by the ASVspoof challenge series, culminating in ASVspoof 5 (Wang et al., 2024, \textit{{ASVspoof 5 Evaluation Plan}}, \url{{https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf}}), which introduced crowdsourced bonafide speech, adversarial codecs, and minimum Detection Cost Function (\texttt{{minDCF}}) alongside ROCCH-EER and \texttt{{Cllr}} (Br\"ummer \& du Preez, 2006, \textit{{Computer Speech \& Language}}, DOI: \texttt{{10.1016/j.csl.2005.08.003}}). End-to-end raw-waveform architectures such as RawNet2 (Tak et al., 2021, ICASSP, DOI: \texttt{{10.1109/ICASSP39728.2021.9414234}}) and AASIST (Jung et al., 2022, ICASSP, DOI: \texttt{{10.1109/ICASSP43922.2022.9747766}}) demonstrated strong performance on ASVspoof 2019 LA, while self-supervised learning (SSL) front-ends such as wav2vec 2.0 XLS-R (Babu et al., 2022, Interspeech, DOI: \texttt{{10.21437/Interspeech.2022-143}}; Tak et al., 2022, Odyssey, DOI: \texttt{{10.21437/Odyssey.2022-2}}) and WavLM (Chen et al., 2022, IEEE JSTSP, DOI: \texttt{{10.1109/JSTSP.2022.3188113}}) substantially improved cross-domain robustness.

Recent multilingual and multi-generator benchmarks---notably MLAAD (M\"uller et al., 2024, \url{{https://huggingface.co/datasets/mueller91/MLAAD}}) and Multilingual LibriSpeech (Pratap et al., 2020, Interspeech, DOI: \texttt{{10.21437/Interspeech.2020-2826}}, OpenSLR 94 CC-BY-4.0)---highlighted severe generalization gaps when detectors encounter unseen neural TTS engines such as flow-matching/diffusion models (OmniVoice, \url{{https://huggingface.co/k2-fsa/OmniVoice}}) or lightweight ONNX neural synthesizers (Supertonic-3, \url{{https://huggingface.co/Supertone/supertonic-3}}). Active speech level measurement follows ITU-T Recommendation P.56 (\url{{https://www.itu.int/rec/T-REC-P.56/en}}), and preregistration discipline follows Center for Open Science standards (\url{{https://www.cos.io/initiatives/prereg}}).

\section{{Experimental Design, Rights Governance, and Provenance}}
\subsection{{Rights-First Scenario B and Cohort Isolation}}
Every corpus and transformation is registered in \texttt{{data/v2/research.duckdb}} prior to execution. Because explicit written biometric consent (\texttt{{EXPLICIT\_CONSENT}}) was not available for creating new voice clones of external speakers, TRACE-Spoof 2.0 executed \textbf{{Scenario B}}: zero new voice clones were generated. Hypothesis \texttt{{H2}} (designed vs. cloned voice origin) is therefore explicitly delimited to historical cohort \texttt{{D0}} (\texttt{{Restricted}} tier). All 60 new speakers in \texttt{{D1}} (12 speakers: 6 EN, 6 IT) and \texttt{{D2}} (48 speakers: 24 EN, 24 IT) were sampled from OpenSLR 94 (MLS, CC-BY-4.0) with strict speaker-ID and SHA-256 disjointness from \texttt{{D0}} and \texttt{{D4}}.

{_tab_input("tab02_rights_matrix")}
{_fig_block("fig02_cohorts_overview", "Scale of masters, evaluation trials, and detector scores across all five cohorts (D0--D4).")}

\subsection{{Detector Portfolio and Hardware Constraints}}
All local inference was executed on a single consumer workstation (\texttt{{NVIDIA GeForce GTX 1650 4 GiB VRAM}}, Python 3.12, pinned \texttt{{uv.lock}}) enforced by an exclusive GPU lock (\texttt{{data/v2/.gpu.lock}}) and automatic batch-halving on OOM. Table~\ref{{tab:tab03_detector_specs}} summarizes the four detectors, their operating precision, D1-frozen polarity signs, and documented overlap status with external cohort \texttt{{D4}}.

{_tab_input("tab03_detector_specs")}

\clearpage
\section{{Symmetric Common-Offset DSP and Quality Control}}
To prevent channel-mixing artifacts from leaking class labels, every bonafide and synthetic master in \texttt{{D1}}, \texttt{{D2}}, and \texttt{{D3}} passes through an identical 7-condition pipeline: loudness normalization to $-23$ LUFS with $-1$ dBTP true-peak limiting, deterministic background track selection and sample offset derived from a salted SHA-256 hash of the prompt/master ID, ITU-T P.56 active-speech SNR mixing (+15 dB and +5 dB), and in-memory \texttt{{libopus}} transcoding (16 and 32 kbps). External corpus \texttt{{D4}} is evaluated across five conditions (\texttt{{D4\_orig\_16k}}, \texttt{{D4\_norm\_lufs23}}, \texttt{{C2}}, \texttt{{C3b}}, \texttt{{C4b}}) and is \emph{{never}} labeled ``clean'' because external web/TTS sources may carry prior compression.

{_tab_input("tab04_channel_conditions")}
{_tab_input("tab05_qc_asr_summary")}
{_fig_block("fig03_duration_distributions", "Master durations in one-second bins shared across cohorts.")}
{_fig_block("fig04_wer_qc_distributions", "Whisper word error rates. Boxes span the middle 50 percent, whiskers extend to 1.5 IQR and outliers are hidden.")}

\clearpage
\section{{Phase 1: Historical D0 Audit, Confounders, and Power Sizing}}
Before generating any new audio, Phase 1 (\texttt{{P8}}--\texttt{{P13}}) independently audited \texttt{{D0}} ({d0['Masters']:,} masters, {d0['Trials']:,} trials, {d0['Scores']:,} scores), verified cryptographic hashes, quantified ASR QC sensitivity, checked FP16 vs. FP32 numerical drift, audited leave-one-speaker-out (LOSO) and framing sensitivity, and ran 5,000-replication hierarchical power simulations (\texttt{{P13}}) to size \texttt{{D2}} ($N=48$ speakers, 12 prompts/speaker = 576 prompts, $>80\%$ power under conservative variance components and Holm-Bonferroni correction).

{_tab_input("tab06_d0_metrics")}
{_tab_input("tab19_confounder_sensitivity")}
{_tab_input("tab20_power_design_finalists")}
{_fig_block("fig16_p13_power_curves", "P13 design finalists (5,000 simulations each). Labels give D2 speakers and prompts per speaker. The deployed 48-speaker design is separate.")}

\clearpage
\section{{Phase 2: Confirmatory Results on Blinded Cohort D2 (P14--P16)}}
Following Gate \texttt{{G15}} (complete production of 2,994 masters, 20,958 trials, and 83,832 scores with \texttt{{D2}} blinded), Gate \texttt{{G16}} froze all calibration parameters on \texttt{{D1}} (Table~\ref{{tab:tab10_d1_calibration_params}}) and unlocked \texttt{{D2}} for $B=10,000$ hierarchical speaker-cluster bootstrap inference with Holm-Bonferroni family-wise error control.

{_tab_input("tab10_d1_calibration_params")}
{_tab_input("tab07_d2_metrics")}
{_fig_block("fig05_d2_eer_channels", "D2 confirmatory ROCCH-EER (%) across all 7 symmetric common-offset channels.")}
{_fig_block("fig06_d2_mindcf_channels", "D2 confirmatory ASVspoof 5 minDCF across all 7 symmetric channels.")}

\subsection{{Primary Confirmatory Hypotheses (H1, H3, H4) and H2 Delimitation}}
Table~\ref{{tab:tab08_d2_primary_hypotheses}} presents all 18 preregistered confirmatory tests on \texttt{{D2}}:
\begin{{itemize}}
\item \textbf{{H1 (Diffusion Steps $8 \to 32$ on \texttt{{C0}})}}: Clear architectural split. SSL detectors degrade strongly (\texttt{{SSL-AASIST}} $+8.91$ pp EER, \texttt{{WavLM-Forensic}} $+6.21$ pp, both $p_{{\text{{adj}}}}=0.0018$, \textbf{{CONFIRMED}}), whereas \texttt{{RawNet2}} is step-invariant ($+0.37$ pp, \textbf{{EQUIVALENT}} within $\pm 3$ pp) and \texttt{{AASIST}} is \textbf{{INCONCLUSIVE}} ($+1.18$ pp).
\item \textbf{{H2 (Designed vs. Cloned)}}: \texttt{{DELIMITED\_TO\_HISTORICAL\_D0}} under Scenario B (Figure~\ref{{fig:fig08_h2_d0_origin}}).
\item \textbf{{H3 (Noise $\times$ Opus Interaction \texttt{{C4b $-$ C2 $-$ C3b $+$ C0}})}}: \texttt{{AASIST}} confirms super-additive EER ($+2.93$ pp, $p_{{\text{{adj}}}}=0.0209$); \texttt{{SSL-AASIST}} confirms super-additive minDCF ($+0.0891$, $p_{{\text{{adj}}}}=0.0018$); \texttt{{RawNet2}} exhibits strong sub-additive saturation ($-21.24$ pp EER, $p_{{\text{{adj}}}}=0.0018$); \texttt{{WavLM-Forensic}} is \textbf{{INCONCLUSIVE}}.
\item \textbf{{H4 (\texttt{{WavLM-Forensic}} vs. Competitors on \texttt{{C3b}}/\texttt{{C4b}})}}: \textbf{{Contrary to the H4 prediction}}, RawNet2 has lower EER than WavLM on both channels in both D0 and D2. On \texttt{{D2}} Scenario B, \texttt{{RawNet2}} outperforms \texttt{{WavLM-Forensic}} by $-20.27$ pp on \texttt{{C3b}} and $-20.56$ pp on \texttt{{C4b}} ($p_{{\text{{adj}}}}=0.0018$), while suffering severe Opus threshold calibration drift.
\end{{itemize}}

{_tab_input("tab08_d2_primary_hypotheses")}
{_fig_block("fig07_h1_diffusion_steps", "H1 confirmatory forest plot on D2 C0 (32 minus 8 steps, B=10,000, equivalence zone +/-3 pp).")}
{_fig_block("fig08_h2_d0_origin", "H2 historical D0 exploratory designed vs. cloned comparison (delimited to D0 in Scenario B).")}
{_fig_block("fig09_h3_channel_interactions", "H3 confirmatory noise x Opus interaction estimates on D2.")}

\clearpage
\subsection{{Calibration Lock (RQ5), DET Geometry, Forensics (RQ6/RQ7), and Repeatability}}
Locking thresholds on \texttt{{D1}} exposes a critical operational failure invisible to EER or minDCF alone: under Opus transcoding (\texttt{{C1}}, \texttt{{C2}}, \texttt{{C4a}}, \texttt{{C4b}}), \texttt{{RawNet2}}'s score distribution shifts sharply, inflating \texttt{{actDCF}} to $1.66\text{{--}}1.77$ despite low EER (Figures~\ref{{fig:fig11_det_curves_d2_c4b}}--\ref{{fig:fig13_calibration_cllr}}). Meanwhile, 5\% duplicate synthesis on \texttt{{D2}} (2,520 paired scores) yields median and p90 $|\Delta\text{{score}}| = 0.0$, confirming that OmniVoice is deterministic under fixed parameters (Table~\ref{{tab:tab16_repeatability_summary}}).

{_fig_block("fig11_det_curves_d2_c4b", "DET curves on D2 C4b (5 dB noise + Opus 32 kbps) across all four detectors.")}
{_fig_block("fig12_thresholds_d1_lock", "RQ5 calibration penalty (actDCF_D1 - minDCF) across channels on D2.")}
{_fig_block("fig13_calibration_cllr", "Calibration cost (Cllr vs. minCllr in bits) on D2 and D3 C4b under D1-frozen Platt scaling.")}
{_tab_input("tab09_d0_vs_d2_comparison")}
{_tab_input("tab16_repeatability_summary")}
{_tab_input("tab17_rq6_ecapa_and_rq7_spectral")}
{_fig_block("fig14_rq7_spectral_occlusion", "RQ7 spectral band occlusion sensitivity profile on D0.")}
{_fig_block("fig15_rq6_identity_ecapa", "D0 ECAPA-TDNN similarities and the mean cosine distance from each Phantom to its nearest human speaker.")}

\clearpage
\section{{Phase 3: Cross-Generator (D3) and External Corpus (D4) Validation}}
\subsection{{D3 — Supertonic-3 ONNX CPU (P17)}}
To test whether \texttt{{D2}} rankings generalize to an unrelated synthesis architecture, \texttt{{P17}} generated 640 synthetic masters (320 balanced EN/IT \texttt{{D2}} prompts assigned across 10 official gender-matched presets \texttt{{F1--F5, M1--M5}} $\times$ 2 stochastic realizations) using \texttt{{Supertonic-3}} ONNX CPU, paired with the exact matching \texttt{{D2}} bonafide trials (4,480 synthetic trials, 17,920 scores) and evaluated strictly with \texttt{{D1}}-frozen calibration. Unlike OmniVoice, Supertonic-3 exhibits genuine stochasticity between realizations (\texttt{{r0}} vs. \texttt{{r1}}: median $|\Delta\text{{score}}| = 0.3604$, p90 $= 2.0224$). Critically, on \texttt{{C4b}}, \textbf{{the detector ranking flips}}: \texttt{{SSL-AASIST (XLS-R)}} becomes \#1 ({d3_c4b_ssl}\% EER, $\text{{actDCF}}_{{\text{{D1}}}} = 0.947$), overtaking \texttt{{RawNet2}} ({d3_c4b_raw}\% EER, $\text{{actDCF}}_{{\text{{D1}}}} = 1.757$), while \texttt{{AASIST}} degrades to near-chance even on clean \texttt{{C0}} ($44.77\%$ EER).

{_tab_input("tab11_d3_metrics")}
{_tab_input("tab12_d3_language_breakdown")}
{_fig_block("fig10_language_d3_en_it", "D3 Supertonic-3 English vs. Italian EER breakdown on C4b.")}

\subsection{{D4 — External Corpus MLAAD-tiny + Disjoint MLS EN (P18)}}
Full \texttt{{mueller91/MLAAD}} is access-gated (HTTP 403); \texttt{{P18}} therefore used the official ungated \texttt{{mueller91/MLAAD-tiny}} (\texttt{{CC-BY-NC-4.0}}, {d4_gen} distinct modern English TTS models, documenting explicitly that Italian \texttt{{fake/it}} is unavailable in the ungated subset) paired with speaker- and hash-disjoint English bonafide clips from \texttt{{parler-tts/mls\_eng}} (\texttt{{test}} split), yielding {d4_n} balanced masters across 5 conditions (4,970 trials, 19,880 scores). Evaluated with \texttt{{D1}}-frozen calibration, \texttt{{D4}} reveals a third distinct leader on \texttt{{C4b}}: \texttt{{WavLM-Forensic}} leads at {d4_c4b_wlm}\% EER (and 19.05\% on \texttt{{D4\_norm\_lufs23}}, 18.38\% on \texttt{{C2}}), ahead of \texttt{{RawNet2}} ({d4_c4b_raw}\%) and \texttt{{SSL-AASIST (XLS-R)}} ({d4_c4b_ssl}\%). Across all three out-of-sample cohorts (\texttt{{D2}}, \texttt{{D3}}, \texttt{{D4}}), SSL detectors maintain near-zero calibration drift ($+0.02\text{{--}}0.15$) while raw-waveform detectors suffer severe \texttt{{actDCF}} inflation ($+0.65\text{{--}}1.19$).

{_tab_input("tab13_d4_metrics")}

\clearpage
\subsection{{Cross-Cohort Generalization Matrix (D0 / D2 / D3 / D4) and Fusion (RQ9)}}
Tables~\ref{{tab:tab14_cross_cohort_eer_matrix}}, \ref{{tab:tab15_generalization_drift_ranks}}, and \ref{{tab:tab18_rq9_fusion_comparison}} synthesize discrimination, degradation, calibration drift, Spearman rank correlations (\texttt{{D2 vs D3}}: $\rho = {_fmt(rc.get('D2_vs_D3_C4b_spearman'))}$, \texttt{{D2 vs D4}}: $\rho = {_fmt(rc.get('D2_vs_D4_C4b_spearman'))}$, \texttt{{D3 vs D4}}: $\rho = {_fmt(rc.get('D3_vs_D4_C4b_spearman'))}$), and \texttt{{D1}}-frozen equal-weight fusion (\texttt{{RQ9}}). Equal-weight fusion without channel-adaptive calibration does not beat the best single detector on \texttt{{C4b}} because \texttt{{RawNet2}}'s uncalibrated Opus score shift dominates the linear combination.

{_tab_input("tab14_cross_cohort_eer_matrix")}
{_tab_input("tab15_generalization_drift_ranks")}
{_tab_input("tab18_rq9_fusion_comparison")}
{_fig_block("fig17_cross_cohort_generalization", "Cross-cohort EER (%) on C4b across D0, D2, D3, and D4 demonstrating ranking reversal.")}
{_fig_block("fig18_verdict_synthesis", "EER change from C0 (D2 and D3) or loudness-normalized audio (D4), alongside the D1-frozen calibration penalty on C4b.")}

\clearpage
\section{{Reproducibility (P19 R1--R4), Compute Budget, Ethics, and Limitations}}
\subsection{{Reproducibility Verification (R1--R4)}}
Pipeline \texttt{{P19}} verified all {r1_cells} detector$\times$condition cells across \texttt{{D0}}, \texttt{{D2}}, \texttt{{D3}}, and \texttt{{D4}} strictly on CPU from stored Parquet scores (\texttt{{R1}}, max EER error $= {_fmt(p19.get('global_max_eer_err_pp'), 6)}$ pp, max minDCF error $= {_fmt(p19.get('global_max_mindcf_err'), 6)}$), documented numerical vs. statistical replication tolerances (\texttt{{R3}}), and emitted clean-environment setup instructions and an external discrepancy template (\texttt{{R4}}). \textbf{{External data validation (\texttt{{D4}}) is explicitly distinguished from independent third-party code replication}}, which remains \texttt{{NOT\_YET\_PERFORMED\_BY\_EXTERNAL\_REVIEWER}}.

{_tab_input("tab21_compute_budget_and_gates")}

\subsection{{Ethics, Dual-Use, and Release Tiers}}
TRACE-Spoof 2.0 enforces three separated local release tiers: (1) \texttt{{Open 1.0}} containing exclusively explicitly \texttt{{AUTHORIZED}} clean (\texttt{{C0}}) Phantom synthetic audio with SHA-256 checksums and pseudonymized metadata (automatically labeled \texttt{{demo\_only\_missing\_class}} because bonafide audio is excluded from Open redistribution); (2) \texttt{{Reproducible 2.0}} containing permitted Parquet scores, aggregate JSONs, configs, and code manifests with zero audio and zero PII/biometrics; and (3) \texttt{{Restricted}} remaining strictly local (\texttt{{D0}} clones, enrollment clips, raw ECAPA biometrics, and \texttt{{MLAAD-tiny}} \texttt{{CC-BY-NC-4.0}} audio). No Zenodo/OSF deposit or external publication is executed without explicit user authorization.

\subsection{{Limitations and Threats to Validity}}
\begin{{enumerate}}
\item \textbf{{Scenario B Delimitation}}: \texttt{{H2}} (voice cloning vs. voice design) is restricted to historical \texttt{{D0}}; confirmatory testing of cloned speech requires explicit speaker consent.
\item \textbf{{Gated MLAAD Italian Subset}}: Ungated \texttt{{mueller91/MLAAD-tiny}} provides 64 English TTS models but lacks Italian \texttt{{fake/it}}, limiting \texttt{{D4}} to English.
\item \textbf{{Consumer Hardware Scope}}: Batch sizes and FP16 precision for SSL models were constrained by 4 GiB VRAM (GTX 1650), audited via FP16-vs-FP32 drift checks in \texttt{{P10}}.
\item \textbf{{Peer Review and Third-Party Replication}}: This report represents Completion Level \textbf{{L4}} (cross-generator and external-corpus validation) with \textbf{{L5}} local readiness; it has not undergone external peer review or third-party code replication.
\end{{enumerate}}

\section{{Unified Synthesis and Conclusions}}
{_tab_input("tab22_verdict_synthesis")}
TRACE-Spoof 2.0 demonstrates that single-generator evaluations---even when well-powered and preregistered---can severely misrepresent operational detector rankings and calibration reliability. Deploying anti-spoofing systems in noisy, Opus-compressed channels requires both cross-generator evaluation and channel-aware score calibration rather than clean-domain threshold locking.

\begin{{thebibliography}}{{9}}
\bibitem{{asvspoof5}} Wang, X., et al. (2024). \textit{{ASVspoof 5 Evaluation Plan (Phase 2)}}. \url{{https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf}}.
\bibitem{{brummer2006}} Br\"ummer, N., \& du Preez, J. (2006). Application-independent evaluation of speaker detection. \textit{{Computer Speech \& Language}}, 20(2--3), 230--275. DOI: \texttt{{10.1016/j.csl.2005.08.003}}.
\bibitem{{tak2021}} Tak, H., et al. (2021). End-to-end anti-spoofing with RawNet2. \textit{{ICASSP 2021}}. DOI: \texttt{{10.1109/ICASSP39728.2021.9414234}}.
\bibitem{{jung2022}} Jung, J., et al. (2022). AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks. \textit{{ICASSP 2022}}. DOI: \texttt{{10.1109/ICASSP43922.2022.9747766}}.
\bibitem{{tak2022}} Tak, H., et al. (2022). Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation. \textit{{Odyssey 2022}}. DOI: \texttt{{10.21437/Odyssey.2022-2}}.
\bibitem{{chen2022}} Chen, S., et al. (2022). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. \textit{{IEEE JSTSP}}, 16(6), 1505--1518. DOI: \texttt{{10.1109/JSTSP.2022.3188113}}.
\bibitem{{pratap2020}} Pratap, V., et al. (2020). MLS: A Large-Scale Multilingual Dataset for Speech Research. \textit{{Interspeech 2020}}. DOI: \texttt{{10.21437/Interspeech.2020-2826}}.
\bibitem{{mlaad}} M\"uller, N. M., et al. (2024). MLAAD: The Multi-Language Audio Anti-Spoofing Dataset. \url{{https://huggingface.co/datasets/mueller91/MLAAD}}.
\bibitem{{itup56}} ITU-T (2011). Recommendation P.56: Objective measurement of active speech level. \url{{https://www.itu.int/rec/T-REC-P.56/en}}.
\end{{thebibliography}}

\end{{document}}
"""


def _build_it_synthesis_tex(ctx: dict[str, Any]) -> str:
    d0, d2 = ctx["counts"]["D0"], ctx["counts"]["D2"]
    p16 = ctx["p16"]
    p17 = ctx["p17"]
    p18 = ctx["p18"]
    gen = ctx["gen"]
    p19 = ctx["p19"]
    ceer = gen.get("cohort_eer_matrix", {})

    d2_raw = _fmt(ceer.get("D2", {}).get("C4b_wild05_opus32", {}).get("rawnet2"))
    d2_wlm = _fmt(ceer.get("D2", {}).get("C4b_wild05_opus32", {}).get("wavlm_forensic"))
    d3_ssl = _fmt(ceer.get("D3", {}).get("C4b_wild05_opus32", {}).get("ssl_aasist_xlsr"))
    d3_raw = _fmt(ceer.get("D3", {}).get("C4b_wild05_opus32", {}).get("rawnet2"))
    d4_wlm = _fmt(ceer.get("D4", {}).get("C4b_wild05_opus32", {}).get("wavlm_forensic"))
    d4_ssl = _fmt(ceer.get("D4", {}).get("C4b_wild05_opus32", {}).get("ssl_aasist_xlsr"))
    d4_raw = _fmt(ceer.get("D4", {}).get("C4b_wild05_opus32", {}).get("rawnet2"))
    d4_n = p18.get("n_masters", 0)
    d4_gen = p18.get("n_mlaad_unique_generators", 0)
    r1_cells = p19.get("total_cells_checked", 0)

    def _card(title: str, risp: str, eff: str, ic: str, num: str, rep: str, app: str, open_q: str) -> str:
        return (
            f"\\subsection*{{{_tex_esc(title)}}}\n"
            "\\begin{itemize}\n"
            f"\\item \\textbf{{Risposta}}: {_tex_esc(risp)}\n"
            f"\\item \\textbf{{Effetto osservato}}: {_tex_esc(eff)}\n"
            f"\\item \\textbf{{Intervallo di confidenza (95\\%) e p-value}}: {_tex_esc(ic)}\n"
            f"\\item \\textbf{{Numerosit\\`a}}: {_tex_esc(num)}\n"
            f"\\item \\textbf{{Replica tra coorti}}: {_tex_esc(rep)}\n"
            f"\\item \\textbf{{Applicabilit\\`a operativa}}: {_tex_esc(app)}\n"
            f"\\item \\textbf{{Questioni aperte}}: {_tex_esc(open_q)}\n"
            "\\end{itemize}\n"
        )

    total_it = f"{ctx['total']:,}".replace(",", ".")

    def _h1_ci(detector: str) -> str:
        test, = [t for t in p16["primary_tests_holm"]
                 if t["family"] == "H1" and t["test_name"].endswith("_eer_" + detector)]
        return f"[{test['ci_95_low']:+.2f}, {test['ci_95_high']:+.2f}] pp (p_adj={test['p_adjusted']})"

    cards = "\n".join(
        [
            _card(
                "H1 — Effetto degli step di diffusione (8 -> 32 su C0 pulito)",
                "CONFERMATA per i detector SSL; EQUIVALENTE per RawNet2; INCONCLUSIVA per AASIST.",
                "SSL-AASIST +8.91 pp EER; WavLM-Forensic +6.21 pp EER; RawNet2 +0.37 pp; AASIST +1.18 pp.",
                f"SSL-AASIST {_h1_ci('ssl_aasist_xlsr')}. WavLM {_h1_ci('wavlm_forensic')}. RawNet2 entro ±3 pp.",
                f"D2: {p16.get('n_speakers_d2', 48)} parlanti, {p16.get('n_prompts_d2', 576)} frasi (B=10,000 bootstrap a cluster).",
                "Coerente con D0 esplorativo; non applicabile a D3 (Supertonic-3 fisso a 8 step) e D4 (multi-generatore).",
                "Su audio pulito l’EER cresce per entrambi i modelli SSL e resta entro il margine di equivalenza per RawNet2.",
                "Verificare l'effetto degli step anche su altri generatori flow-matching open-weight."
            ),
            _card(
                "H2 — Origine della voce sintetica (Designed vs Cloned)",
                "DELIMITATA ALLO STORICO D0 (Scenario B preregistrato: zero nuovi cloni senza consenso esplicito).",
                "Differenze esplorative documentate solo nella coorte storica D0 (fascia Restricted).",
                "Analisi esplorativa D0 (P11); nessun test confermativo su D2 per vincolo etico/legale.",
                f"D0 storico: {d0['Speakers']} parlanti, {d0['Masters']} master; D2: 0 cloni (Scenario B).",
                "Non replicabile senza raccolta dedicata con EXPLICIT_CONSENT.",
                "Non estrapolare a scenari di voice cloning ad alta fedeltà senza consenso e dati dedicati.",
                "Raccogliere un corpus confermativo con consenso esplicito scritto dei parlanti (Scenario A)."
            ),
            _card(
                "H3 — Interazione rumore 5 dB x Opus 32 kbps (C4b - C2 - C3b + C0)",
                "MISTA: super-additiva per AASIST (EER) e SSL-AASIST (minDCF); sub-additiva per RawNet2; inconclusiva per WavLM.",
                "AASIST +2.93 pp EER; SSL-AASIST +0.0891 minDCF; RawNet2 -21.24 pp EER (saturazione).",
                "AASIST p_adj=0.0209; SSL-AASIST minDCF p_adj=0.0018; RawNet2 p_adj=0.0018.",
                f"D2: {p16.get('n_speakers_d2', 48)} parlanti, {p16.get('n_prompts_d2', 576)} frasi, 7 canali a offset comune.",
                "Su D4 la variazione di EER rispetto alla base normalizzata cambia segno tra detector.",
                "Misurare anche l’effetto congiunto di rumore e codec, che varia tra detector.",
                "Estendere a codec neurali (EnCodec, Lyra) e riverbero ambientale."
            ),
            _card(
                "H4 — Robustezza relativa su C3b/C4b e Generalizzazione (D2 vs D3 vs D4)",
                "RawNet2 supera WavLM su D0 e D2, contrariamente all’ipotesi H4. Su C4b il primo posto cambia tra D2, D3 e D4.",
                f"D2 C4b: RawNet2 {d2_raw}% (#1) vs WavLM {d2_wlm}%; D3 C4b: SSL-AASIST {d3_ssl}% (#1) vs RawNet2 {d3_raw}%; D4 C4b: WavLM {d4_wlm}% (#1) vs RawNet2 {d4_raw}% vs SSL-AASIST {d4_ssl}%.",
                "Su D2: RawNet2 vs WavLM -20.56 pp su C4b (p_adj=0.0018). Inversione netta su D3 e D4.",
                f"D2 ({d2['Scores']} score), D3 Supertonic-3 ({p17.get('n_synthetic_scores', 17920)} score), D4 MLAAD-tiny ({d4_n} master, {d4_gen} generatori).",
                "Il ranking di un singolo generatore NON generalizza a generatori diversi.",
                "Su C4b il detector con l’EER più basso cambia tra D2, D3 e D4.",
                "Valutare ensemble adattivi al canale e fine-tuning multi-generatore."
            ),
            _card(
                "RQ5 & RQ9 — Calibrazione congelata su D1 e Fusione Difensiva",
                "Forte deriva di calibrazione sotto Opus per RawNet2 (actDCF 1.66-1.77); fusione equipesata non batte il miglior singolo su C4b.",
                "RawNet2 subisce uno shift di soglia severo con codec Opus; SSL-AASIST mantiene actDCF più contenuto (0.95 su D3 C4b).",
                "Calibrazione Platt congelata su D1 (N=12 parlanti) senza alcuna ricalibrazione su D2/D3/D4.",
                "Valutata su 100% delle celle D2 (28), D3 (28) e D4 (20).",
                "Deriva di calibrazione confermata su tutte e tre le coorti prospettiche/esterne.",
                "L'EER da solo è fuorviante in produzione: servono soglie calibrate per canale o detector di canale.",
                "Sviluppare calibrazione condizionata al codec/SNR e fusione pesata per affidabilità."
            ),
            _card(
                "RQ6, RQ7, RQ8 & R1-R4 — Forensica, Ripetibilità e Riproducibilità",
                f"OmniVoice è deterministico (delta=0.0); Supertonic-3 è stocastico (mediana |delta|=0.36); R1 CPU verificato su {r1_cells} celle.",
                "Errore numerico R1 su CPU <= 0.002 pp EER; 0 perdite di dati riservati nei pacchetti Open/Reproducible.",
                "Verifica deterministica R1 su D0, D2, D3, D4 completata con 0 anomalie.",
                f"{total_it} score complessivi; {r1_cells} celle verificate su CPU; replica indipendente di terzi non ancora eseguita.",
                "Validazione esterna dei dati (D4) distinta dalla replica indipendente del codice da parte di terzi.",
                "Toolkit pronto per audit indipendente su CPU senza GPU né VoiceStudio.",
                "Avviare replica indipendente di terzi e deposito DOI Zenodo solo previa autorizzazione esplicita."
            ),
        ]
    )

    return rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2.1cm]{{geometry}}
\usepackage[italian]{{babel}}
\usepackage{{booktabs,graphicx,xcolor,longtable,tabularx,array,adjustbox,placeins}}
\usepackage{{hyperref}}
\sloppy
\hypersetup{{colorlinks=true,linkcolor=blue!60!black,urlcolor=blue!60!black}}
\title{{\textbf{{TRACE-Spoof 2.0 — Sintesi Esecutiva in Italiano}}\\ \large Livello di Completamento L4 + Predisposizione L5 (Benchmark v2.0 / Rapporto v2.0)}}
\author{{Programma di Ricerca TRACE-Spoof 2.0}}
\date{{Dicembre 2026}}

\begin{{document}}
\maketitle

\section*{{Quadro Generale}}
\textbf{{TRACE-Spoof 2.0}} valuta in modo preregistrato, trasparente e conforme ai diritti quattro detector open-weight di audio deepfake (\texttt{{AASIST}}, \texttt{{RawNet2}}, \texttt{{SSL-AASIST (XLS-R)}}, \texttt{{WavLM-Forensic}}) su \textbf{{{total_it} score}} distribuiti in cinque coorti: storico esplorativo \texttt{{D0}}, calibrazione \texttt{{D1}}, conferma cieca \texttt{{D2}} (Scenario B, 48 parlanti, 576 frasi, 0 nuovi cloni), secondo generatore \texttt{{D3}} (\texttt{{Supertonic-3}} ONNX CPU) e corpus esterno \texttt{{D4}} (\texttt{{mueller91/MLAAD-tiny}}, {d4_gen} generatori EN + MLS disgiunto). L'intero programma \`e stato eseguito su workstation locale (\texttt{{GTX 1650 4 GiB}}) ben entro il tetto di 336 ore attive.

{_fig_block("fig17_cross_cohort_generalization", "Sintesi cross-coorte (D0, D2, D3, D4) su C4b: inversione di ranking tra generatori.", width="0.86\\textwidth")}

\section*{{Schede Sintetiche per Domanda e Ipotesi (H1--H4, RQ5--RQ9)}}
{cards}

\clearpage
\section*{{Tabelle di Sintesi e Governance del Rilascio}}
{_tab_input("tab14_cross_cohort_eer_matrix")}
{_tab_input("tab22_verdict_synthesis")}
{_fig_block("fig18_verdict_synthesis", "Variazione di EER su C4b rispetto a C0 (D2 e D3) o alla base normalizzata (D4) e penalità di calibrazione con soglie fissate su D1.", width="0.90\\textwidth")}

\section*{{Stato del Rilascio e Limiti Espliciti}}
I pacchetti locali sono separati in tre fasce verificate automaticamente senza alcuna pubblicazione esterna: \textbf{{Open 1.0}} (solo audio sintetico Phantom C0 esplicitamente autorizzato, etichettato automaticamente \texttt{{demo\_only\_missing\_class}} poich\'e l'audio autentico non \`e ridistribuito in Open), \textbf{{Reproducible 2.0}} (score Parquet consentiti, aggregati, configurazioni e manifest di codice, zero audio/PII) e \textbf{{Restricted}} (esclusivamente locale: cloni D0, enrollment, biometria ECAPA e audio MLAAD \texttt{{CC-BY-NC-4.0}}). La validazione su corpus esterno (\texttt{{D4}}) non equivale a revisione paritaria n\'e a replica indipendente del codice da parte di terzi.

\end{{document}}
"""


def _build_supplement_tex(ctx: dict[str, Any]) -> str:
    tabs_all = "\n".join(_tab_input(f"tab{i:02d}_{name}") for i, name in [
        (1, "corpus_overview"),
        (2, "rights_matrix"),
        (3, "detector_specs"),
        (4, "channel_conditions"),
        (5, "qc_asr_summary"),
        (6, "d0_metrics"),
        (7, "d2_metrics"),
        (8, "d2_primary_hypotheses"),
        (9, "d0_vs_d2_comparison"),
        (10, "d1_calibration_params"),
        (11, "d3_metrics"),
        (12, "d3_language_breakdown"),
        (13, "d4_metrics"),
        (14, "cross_cohort_eer_matrix"),
        (15, "generalization_drift_ranks"),
        (16, "repeatability_summary"),
        (17, "rq6_ecapa_and_rq7_spectral"),
        (18, "rq9_fusion_comparison"),
        (19, "confounder_sensitivity"),
        (20, "power_design_finalists"),
        (21, "compute_budget_and_gates"),
        (22, "verdict_synthesis"),
    ])

    figs_all = "\n".join(_fig_block(fid, title, width="0.94\\textwidth") + ("\n\\FloatBarrier\n" if i % 2 == 1 else "") for i, (fid, title) in enumerate([
        ("fig01_architecture_pipeline", "TRACE-Spoof 2.0 gated architecture and blinding workflow."),
        ("fig02_cohorts_overview", "Masters, trials, and detector scores across D0--D4."),
        ("fig03_duration_distributions", "Master audio duration distributions."),
        ("fig04_wer_qc_distributions", "Whisper ASR WER quality control distributions."),
        ("fig05_d2_eer_channels", "D2 EER across 7 symmetric common-offset channels."),
        ("fig06_d2_mindcf_channels", "D2 minDCF across 7 symmetric common-offset channels."),
        ("fig07_h1_diffusion_steps", "H1 diffusion steps forest plot on D2 C0."),
        ("fig08_h2_d0_origin", "H2 historical D0 exploratory designed vs. cloned."),
        ("fig09_h3_channel_interactions", "H3 noise x Opus interaction forest plot on D2."),
        ("fig10_language_d3_en_it", "D3 Supertonic-3 EN vs. IT EER breakdown."),
        ("fig11_det_curves_d2_c4b", "D2 C4b DET curves across all four detectors."),
        ("fig12_thresholds_d1_lock", "D1-frozen threshold calibration penalty across D2 channels."),
        ("fig13_calibration_cllr", "Cllr vs. minCllr calibration cost on D2 and D3 C4b."),
        ("fig14_rq7_spectral_occlusion", "RQ7 spectral occlusion sensitivity profile (D0)."),
        ("fig15_rq6_identity_ecapa", "RQ6 ECAPA-TDNN identity manifold (D0)."),
        ("fig16_p13_power_curves", "P13 simulation finalists (5,000 runs). Labels give D2 speakers and prompts per speaker."),
        ("fig17_cross_cohort_generalization", "Cross-cohort C4b EER generalization (D0--D4)."),
        ("fig18_verdict_synthesis", "Unified degradation vs. calibration drift synthesis."),
    ]))

    return rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=1.9cm]{{geometry}}
\usepackage{{booktabs,graphicx,amsmath,amssymb,xcolor,longtable,tabularx,array,adjustbox,placeins,float}}
\usepackage{{hyperref}}
\sloppy
\hypersetup{{colorlinks=true,linkcolor=blue!60!black,urlcolor=blue!60!black}}
\title{{\textbf{{TRACE-Spoof 2.0 — Technical Supplement}}\\ \large Complete Programmatic Tables (T01--T22), Figures (F01--F18), Protocol \& Audit Trail}}
\author{{TRACE-Spoof 2.0 Research Program (Benchmark v2.0 / Toolkit target v1.0.0)}}
\date{{December 2026}}

\begin{{document}}
\maketitle
\tableofcontents
\clearpage

\section{{Preregistration Protocol Summary (Tag \texttt{{prereg-v2.0}})}}
Before generating any \texttt{{D1}} or \texttt{{D2}} audio, Gate \texttt{{G14}} froze the complete confirmatory specification in \path{{docs/preregistration_protocol_v2.json}} (git tag \texttt{{prereg-v2.0}}):
\begin{{itemize}}
\item \textbf{{Scenario B}}: Zero new voice clones; 60 fresh MLS OpenSLR 94 speakers (30 EN 15F/15M, 30 IT 15F/15M), partitioned into \texttt{{D1}} ($N=12$, 144 prompts) and \texttt{{D2}} ($N=48$, 576 prompts) with standardized mean difference (SMD) balance verification.
\item \textbf{{Calibration Lock}}: Polarity signs, clean-locked thresholds, multichannel Platt scaling $(a, b)$, and equal-weight fusion weights are fit exclusively on \texttt{{D1}} and locked in DuckDB \texttt{{calibration\_runs}}.
\item \textbf{{Primary Families}}: 18 confirmatory tests across \texttt{{H1}}, \texttt{{H3}}, and \texttt{{H4}} evaluated via $B=10,000$ hierarchical speaker-cluster bootstrap with Holm-Bonferroni family-wise error control and $\pm 3.0$ pp equivalence bounds for \texttt{{H1}}.
\end{{itemize}}

\section{{Complete Programmatic Tables (Tables 1--22)}}
All 22 tables below are generated programmatically from \texttt{{data/v2/}} JSON, Parquet, and DuckDB outputs with zero manual transcription.
{tabs_all}

\clearpage
\section{{Complete Publication Figure Gallery (Figures 1--18)}}
All 18 figures are rendered in vector PDF and 220-DPI PNG using a palette adapted from Okabe--Ito. Line styles, marker shapes, hatching and direct labels preserve distinctions in grayscale. SSL-AASIST denotes XLS-R and WavLM denotes WavLM-Forensic.
{figs_all}

\clearpage
\section{{R1--R4 Reproducibility Checklist and Verification Audit Trail}}
\begin{{enumerate}}
\item \textbf{{R1 (CPU-Only Score Reproduction)}}: Verified via \texttt{{uv run tracespoof research reproduce --from-scores}} across \texttt{{D0}}, \texttt{{D2}}, \texttt{{D3}}, and \texttt{{D4}} with zero GPU and zero VoiceStudio dependency.
\item \textbf{{R2 (Inference Repeatability)}}: Supported via \texttt{{--with-inference}} on \texttt{{AUTHORIZED}} clean \texttt{{C0}} Phantom WAVs against stored \texttt{{v2\_scores.parquet}}.
\item \textbf{{R3 (Numerical vs. Statistical Replication)}}: Machine-readable tolerances persisted in \path{{data/v2/p19/r3_protocol_tolerances.json}}.
\item \textbf{{R4 (Discrepancy Reporting)}}: Template provided in \path{{docs/DISCREPANCY_TEMPLATE.md}}. External data validation (\texttt{{D4}}) is strictly distinct from independent third-party code replication (status: \textit{{not yet performed by external reviewer}}).
\end{{enumerate}}

\end{{document}}
"""


def generate_and_compile_reports(db: ResearchDB, paths: ResearchPaths) -> dict[str, Any]:
    """Generate EN report, IT synthesis, and Technical Supplement TeX files and compile to PDF."""
    reports_dir = paths.project_root / "reports" / "v2"
    reports_dir.mkdir(parents=True, exist_ok=True)

    counts = cohort_counts(paths)
    ctx = {
        "counts": counts,
        "total": sum(c["Scores"] for c in counts.values()),
        "p16": _load_json(paths.v2_root / "p16" / "d2_p16_confirmation.json"),
        "p17": _load_json(paths.v2_root / "p17" / "d3_p17_summary.json"),
        "p18": _load_json(paths.v2_root / "p18" / "d4_p18_summary.json"),
        "gen": _load_json(paths.v2_root / "p18" / "generalization_matrix.json"),
        "p19": _load_json(paths.v2_root / "p19" / "r1_verification.json"),
    }

    specs = [
        ("report_en", reports_dir / "trace_spoof_v2_report_en.tex", _build_en_report_tex(ctx)),
        ("sintesi_it", reports_dir / "trace_spoof_v2_sintesi_it.tex", _build_it_synthesis_tex(ctx)),
        ("supplement", reports_dir / "trace_spoof_v2_supplement.tex", _build_supplement_tex(ctx)),
    ]

    results: dict[str, Any] = {}
    for key, tex_path, content in specs:
        atomic_write_text(tex_path, content)
        comp = _compile_tex(tex_path)
        if comp["pdf"]:
            comp["pdf"] = Path(comp["pdf"]).relative_to(paths.project_root).as_posix()
        results[key] = {"tex": tex_path.relative_to(paths.project_root).as_posix(), **comp}

    manifest_path = reports_dir / "reports_manifest.json"
    atomic_write_json(manifest_path, results)
    return {"reports_dir": str(reports_dir), "manifest_path": str(manifest_path), "reports": results}
