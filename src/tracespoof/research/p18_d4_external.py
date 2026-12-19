"""Pipeline P18 (Gate G18): External Corpus D4 (MLAAD v8 + M-AILABS/MLS-test) & Generalization Matrix.

Strict PLAN_V2.md §5 rules:
- Verifies rights for MLAAD v8 (CC-BY-NC-4.0, non-commercial research) and external bonafide.
- Target 500 bonafide + 500 synthetic per language (EN & IT = 2,000 masters total), maximizing
  speaker and TTS generator diversity.
- Documents per-detector training overlap classification (documented_independent, plausible_independent,
  known_overlap, unknown).
- Evaluates 5 conditions: D4_orig_16k, D4_norm_lufs23, C2_opus_32k, C3b_bg05_wav, C4b_wild05_opus32.
  NEVER labels external/pre-compressed audio as "clean".
- Applies D1-frozen calibration ONLY (zero retraining/recalibration on D4).
- Builds the unified Cross-Cohort Generalization Matrix across D0, D2, D3, D4.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from rich.console import Console
from scipy.stats import spearmanr

from tracespoof.config import load_configs
from tracespoof.detectors.framing import extract_deterministic_crops
from tracespoof.detectors.zoo import build_detector
from tracespoof.dsp.degradation import (
    encode_wav_bytes_pcm16,
    mix_at_snr,
    normalize_lufs,
    resample_vhq,
    transcode_libopus_memory,
    write_bytes_atomic,
)
from tracespoof.research.budget import (
    BudgetExceededError,
    BudgetTracker,
    GpuMutex,
    check_preflight_guards,
    get_budget_status,
)
from tracespoof.research.db import (
    GateStatus,
    ResearchDB,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from tracespoof.research.metrics_v2 import evaluate_metrics_v2
from tracespoof.research.p14_design_freeze import (
    DETECTOR_INIT_BATCH,
    DETECTOR_ORDER,
    _load_background_tracks,
    _slice_bg_segment,
)
from tracespoof.research.p17_d3_engine import _load_d1_calibration
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import (
    check_permission,
    default_phase3_permissions,
    seed_permissions,
)

console = Console()

D4_TARGET_PER_CLASS_LANG = 500
D4_CONDITIONS: list[str] = [
    "D4_orig_16k",
    "D4_norm_lufs23",
    "C2_opus_32k",
    "C3b_bg05_wav",
    "C4b_wild05_opus32",
]

DETECTOR_OVERLAP_MATRIX: dict[str, dict[str, str]] = {
    "aasist": {
        "training_corpus": "ASVspoof 2019 LA (VCTK EN, 2019 TTS/VC)",
        "d2_overlap": "documented_independent",
        "d3_overlap": "documented_independent",
        "d4_overlap": "documented_independent",
        "notes": "Trained exclusively on ASVspoof 2019 LA; zero overlap with OmniVoice, Supertonic-3, MLAAD v8, or MLS/M-AILABS.",
    },
    "rawnet2": {
        "training_corpus": "ASVspoof 2019 LA (VCTK EN, 2019 TTS/VC)",
        "d2_overlap": "documented_independent",
        "d3_overlap": "documented_independent",
        "d4_overlap": "documented_independent",
        "notes": "Trained exclusively on ASVspoof 2019 LA; zero overlap with OmniVoice, Supertonic-3, MLAAD v8, or MLS/M-AILABS.",
    },
    "ssl_aasist_xlsr": {
        "training_corpus": "wav2vec2-XLS-R-300M (unlabeled SSL pretraining incl. MLS) + ASVspoof 2019 LA spoof fine-tuning",
        "d2_overlap": "plausible_independent",
        "d3_overlap": "plausible_independent",
        "d4_overlap": "plausible_independent",
        "notes": "Unlabeled XLS-R pretraining includes Multilingual LibriSpeech speech; spoof classification head trained on ASVspoof 2019 LA only.",
    },
    "wavlm_forensic": {
        "training_corpus": "WavLM-Base+ (unlabeled EN pretraining incl. Libri-Light) + anti-spoofing fine-tuning",
        "d2_overlap": "plausible_independent",
        "d3_overlap": "plausible_independent",
        "d4_overlap": "plausible_independent",
        "notes": "Unlabeled WavLM pretraining includes LibriVox-derived English speech; no documented overlap with OmniVoice, Supertonic-3, or MLAAD v8 spoof labels.",
    },
}


def _collect_mlaad_subset(
    *,
    lang: str,
    target_n: int,
    out_dir: Path,
    master_seed: int,
    tracker: BudgetTracker,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Download a diverse, deterministic round-robin subset of MLAAD fake WAVs for `lang`.

    Uses `mueller91/MLAAD-tiny` (official ungated CC-BY-NC-4.0 subset) if full `mueller91/MLAAD`
    returns 403 gated access. Returns `(records, repo_used, skip_reason)`.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    repo_id = "mueller91/MLAAD"
    try:
        model_dirs = sorted(
            [x.path for x in api.list_repo_tree(repo_id, path_in_repo=f"fake/{lang}", repo_type="dataset")],
            key=lambda p: hashlib.sha256(f"{master_seed}:mlaad_m:{lang}:{p}".encode()).hexdigest(),
        )
        # Probe first WAV to detect 403 gated repo immediately instead of looping 500 times
        if model_dirs:
            probe_wavs = [
                x.path
                for x in api.list_repo_tree(repo_id, path_in_repo=model_dirs[0], repo_type="dataset")
                if x.path.lower().endswith(".wav")
            ]
            if probe_wavs:
                hf_hub_download(repo_id, probe_wavs[0], repo_type="dataset")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]P18.1: {repo_id} ({lang}) unavailable ({type(exc).__name__}); checking official ungated mueller91/MLAAD-tiny...[/yellow]")
        repo_id = "mueller91/MLAAD-tiny"
        try:
            model_dirs = sorted(
                [x.path for x in api.list_repo_tree(repo_id, path_in_repo=f"fake/{lang}", repo_type="dataset")],
                key=lambda p: hashlib.sha256(f"{master_seed}:mlaad_m:{lang}:{p}".encode()).hexdigest(),
            )
        except Exception as exc2:  # noqa: BLE001
            reason = f"MLAAD {lang} unavailable: full mueller91/MLAAD gated ({type(exc).__name__}) and mueller91/MLAAD-tiny has no fake/{lang} ({type(exc2).__name__})."
            console.print(f"[yellow]P18.1: {reason}[/yellow]")
            return [], repo_id, reason

    if not model_dirs:
        return [], repo_id, f"No MLAAD model directories found under {repo_id}/fake/{lang}"

    # List WAVs per model (limit listing per model to keep API fast)
    per_model_cap = max(15, math.ceil(target_n / max(1, len(model_dirs))) + 4)
    model_files: dict[str, list[str]] = {}
    for mdir in model_dirs:
        tracker.heartbeat()
        mname = mdir.split("/")[-1]
        try:
            wavs = [
                x.path
                for x in api.list_repo_tree(repo_id, path_in_repo=mdir, repo_type="dataset")
                if x.path.lower().endswith(".wav")
            ]
        except (OSError, RuntimeError, ValueError) as exc:
            console.print(f"[dim]Skipping MLAAD dir {mdir}: {exc}[/dim]")
            continue
        if wavs:
            wavs_ranked = sorted(
                wavs,
                key=lambda w: hashlib.sha256(f"{master_seed}:mlaad_w:{w}".encode()).hexdigest(),
            )
            model_files[mname] = wavs_ranked[:per_model_cap]

    # Round-robin across models to maximize TTS generator diversity
    selected_paths: list[tuple[str, str]] = []
    mnames = list(model_files.keys())
    depth = 0
    while len(selected_paths) < target_n:
        added_this_round = 0
        for mname in mnames:
            flist = model_files[mname]
            if depth < len(flist):
                selected_paths.append((mname, flist[depth]))
                added_this_round += 1
                if len(selected_paths) >= target_n:
                    break
        if added_this_round == 0:
            break
        depth += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, (mname, repo_path) in enumerate(selected_paths, start=1):
        tracker.heartbeat()
        safe_m = "".join(c if c.isalnum() or c in "-_" else "_" for c in mname)[:28]
        mid = f"D4_{lang}_mlaad_{idx:04d}_{safe_m}"
        local_wav = out_dir / f"{mid}.wav"
        if not local_wav.exists():
            try:
                dl_path = hf_hub_download(repo_id, repo_path, repo_type="dataset")
                arr, sr = sf.read(dl_path, dtype="float32")
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                dur = len(arr) / float(sr)
                if dur < 1.5 or not np.all(np.isfinite(arr)):
                    continue
                arr16 = resample_vhq(arr, sr, 16000)
                write_bytes_atomic(local_wav, encode_wav_bytes_pcm16(arr16, sr=16000))
            except (OSError, RuntimeError, ValueError) as exc:
                console.print(f"[dim]Skipping MLAAD file {repo_path}: {exc}[/dim]")
                continue
        info = sf.info(local_wav)
        records.append(
            {
                "master_id": mid,
                "cohort_id": "D4",
                "lang": lang,
                "label": "spoof",
                "source_kind": "mlaad_tiny" if "tiny" in repo_id else "mlaad_v8",
                "generator_id": mname,
                "source_repo": repo_id,
                "source_path": repo_path,
                "speaker_id": f"mlaad_{lang}_{safe_m}",
                "duration_s": round(float(info.duration), 4),
                "wav_path": str(local_wav),
                "wav_sha256": sha256_file(local_wav),
            }
        )
        if idx % 100 == 0 or idx == len(selected_paths):
            console.print(f"  P18.1 MLAAD ({repo_id}) {lang}: {len(records)}/{len(selected_paths)}")
    return records, repo_id, None


def _collect_external_bonafide(
    *,
    lang: str,
    target_n: int,
    out_dir: Path,
    excluded_speakers: set[str],
    excluded_sha256: set[str],
    tracker: BudgetTracker,
) -> list[dict[str, Any]]:
    """Stream external bonafide clips for D4 (M-AILABS IT / MLS-eng test disjoint speakers)."""
    from datasets import Audio, load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    if lang == "it":
        repo_id = "psiyou/m-ailabs-it_IT"
        ds = load_dataset(repo_id, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        source_kind = "m_ailabs_it"
    else:
        repo_id = "parler-tts/mls_eng"
        ds = load_dataset(repo_id, split="test", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        source_kind = "mls_eng_test"

    spk_counts: dict[str, int] = collections.Counter()
    max_per_spk = 40 if lang == "en" else 999999  # m-ailabs-it_IT has no explicit speaker column

    for raw_idx, row in enumerate(ds):
        if len(records) >= target_n:
            break
        tracker.heartbeat()
        spk = str(row.get("speaker_id", f"{source_kind}_unk"))
        if spk in excluded_speakers or spk_counts[spk] >= max_per_spk:
            continue
        audio_obj = row["audio"]
        raw_bytes = audio_obj.get("bytes")
        if raw_bytes is None and audio_obj.get("path"):
            raw_bytes = Path(audio_obj["path"]).read_bytes()
        if not raw_bytes:
            continue
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except (OSError, RuntimeError, ValueError) as exc:
            console.print(f"[dim]Skipping unreadable bonafide sample: {exc}[/dim]")
            continue
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        dur = len(arr) / float(sr)
        if dur < 3.0 or dur > 15.0 or not np.all(np.isfinite(arr)):
            continue
        arr16 = resample_vhq(arr, sr, 16000)
        wav_bytes = encode_wav_bytes_pcm16(arr16, sr=16000)
        wsha = hashlib.sha256(wav_bytes).hexdigest()
        if wsha in excluded_sha256:
            continue
        excluded_sha256.add(wsha)

        idx = len(records) + 1
        mid = f"D4_{lang}_bon_{idx:04d}"
        local_wav = out_dir / f"{mid}.wav"
        if not local_wav.exists():
            write_bytes_atomic(local_wav, wav_bytes)
        spk_counts[spk] += 1
        records.append(
            {
                "master_id": mid,
                "cohort_id": "D4",
                "lang": lang,
                "label": "bonafide",
                "source_kind": source_kind,
                "generator_id": "human",
                "source_repo": repo_id,
                "source_path": f"stream_idx_{raw_idx}",
                "speaker_id": f"d4_{lang}_{spk}",
                "duration_s": round(float(len(arr16) / 16000.0), 4),
                "wav_path": str(local_wav),
                "wav_sha256": sha256_file(local_wav),
            }
        )
        if idx % 100 == 0 or idx == target_n:
            console.print(f"  P18.1 Bonafide {lang} ({source_kind}): {idx}/{target_n}")
    return records


def build_generalization_matrix(paths: ResearchPaths, d4_summary: dict[str, Any]) -> dict[str, Any]:
    """Build the unified Cross-Cohort Generalization Matrix across D0, D2, D3, D4."""
    d0_p10_path = paths.v2_root / "p10" / "d0_independent_metrics.json"
    if not d0_p10_path.exists():
        d0_p10_path = paths.v2_root / "p10" / "d0_p10_metrics.json"
    d2_p16_path = paths.v2_root / "p16" / "d2_p16_confirmation.json"
    d3_p17_path = paths.v2_root / "p17" / "d3_p17_summary.json"

    d0_data = json.loads(d0_p10_path.read_text(encoding="utf-8")) if d0_p10_path.exists() else {}
    d2_data = json.loads(d2_p16_path.read_text(encoding="utf-8")) if d2_p16_path.exists() else {}
    d3_data = json.loads(d3_p17_path.read_text(encoding="utf-8")) if d3_p17_path.exists() else {}

    def _extract_eer_table(cohort: str) -> dict[str, dict[str, float | None]]:
        out: dict[str, dict[str, float | None]] = {}
        cond_map = {
            "clean_or_norm": "D4_norm_lufs23" if cohort == "D4" else "C0_clean_wav",
            "C2_opus_32k": "C2_opus_32k",
            "C3b_bg05_wav": "C3b_bg05_wav",
            "C4b_wild05_opus32": "C4b_wild05_opus32",
        }
        src: dict[str, Any] = {}
        if cohort == "D0":
            # P10 stores cells as {detector_id: {condition_id: {...}}} or {condition_id: {detector_id: {...}}}
            raw_cells = d0_data.get("cell_metrics") or d0_data.get("cells") or {}
            if isinstance(raw_cells, list):
                for item in raw_cells:
                    c = item.get("condition_id")
                    d = item.get("detector_id")
                    if c and d:
                        src.setdefault(c, {})[d] = item
            elif isinstance(raw_cells, dict):
                if any(k in DETECTOR_ORDER for k in raw_cells):
                    for d, cond_dict in raw_cells.items():
                        if isinstance(cond_dict, dict):
                            for c, item in cond_dict.items():
                                src.setdefault(c, {})[d] = item
                else:
                    src = raw_cells
        elif cohort == "D2":
            src = d2_data.get("d2_cell_metrics", {})
        elif cohort == "D3":
            src = d3_data.get("d3_cell_metrics", {})
        elif cohort == "D4":
            src = d4_summary.get("d4_cell_metrics", {})

        for cname, key in cond_map.items():
            out[cname] = {}
            for det_id in DETECTOR_ORDER:
                cell = src.get(key, {}).get(det_id, {})
                val = cell.get("eer_pct")
                if val is None:
                    val = cell.get("rocch_eer_pct")
                out[cname][det_id] = round(float(val), 3) if val is not None else None
        return out

    cohort_eers = {c: _extract_eer_table(c) for c in ("D0", "D2", "D3", "D4")}

    # Detector ranking stability (Spearman rank correlation on C4b across cohorts)
    rank_corrs: dict[str, float | None] = {}
    pairs = [("D2", "D3"), ("D2", "D4"), ("D3", "D4"), ("D0", "D2")]
    for c1, c2 in pairs:
        v1 = [cohort_eers[c1]["C4b_wild05_opus32"][d] for d in DETECTOR_ORDER]
        v2 = [cohort_eers[c2]["C4b_wild05_opus32"][d] for d in DETECTOR_ORDER]
        if all(x is not None for x in v1) and all(x is not None for x in v2):
            rho = spearmanr(v1, v2).statistic
            rank_corrs[f"{c1}_vs_{c2}_C4b_spearman"] = round(float(rho), 4) if math.isfinite(rho) else None
        else:
            rank_corrs[f"{c1}_vs_{c2}_C4b_spearman"] = None

    # Degradation delta (C4b - clean_or_norm) per detector per cohort
    degradation_deltas: dict[str, dict[str, float | None]] = {}
    for c in ("D0", "D2", "D3", "D4"):
        degradation_deltas[c] = {}
        for d in DETECTOR_ORDER:
            e0 = cohort_eers[c]["clean_or_norm"][d]
            e4 = cohort_eers[c]["C4b_wild05_opus32"][d]
            degradation_deltas[c][d] = round(e4 - e0, 3) if (e0 is not None and e4 is not None) else None

    # Calibration drift (actDCF_multichannel_D1 - minDCF) on C4b across D2, D3, D4
    cal_drift_c4b: dict[str, dict[str, float | None]] = {}
    for c, blob in [("D2", d2_data.get("d2_cell_metrics", {})), ("D3", d3_data.get("d3_cell_metrics", {})), ("D4", d4_summary.get("d4_cell_metrics", {}))]:
        cal_drift_c4b[c] = {}
        for d in DETECTOR_ORDER:
            cell = blob.get("C4b_wild05_opus32", {}).get(d, {})
            act = cell.get("act_dcf_multichannel_d1")
            md = cell.get("min_dcf")
            cal_drift_c4b[c][d] = round(float(act) - float(md), 4) if (act is not None and md is not None) else None

    # Hypothesis & RQ cross-cohort verdict matrix
    verdict_matrix = {
        "H1_diffusion_steps": {
            "D0": "EXPLORATORY (SSL +5..+9 pp EER 8->32; raw flat)",
            "D2": "CONFIRMED for SSL (ssl_aasist_xlsr +8.91 pp, wavlm_forensic +6.21 pp, p_adj=0.0018); EQUIVALENT for rawnet2 (+0.37 pp); INCONCLUSIVE for aasist (+1.18 pp)",
            "D3": "NOT_APPLICABLE (Supertonic-3 fixed official steps=8; steps not equated across architectures)",
            "D4": "NOT_APPLICABLE (multi-generator external corpus MLAAD-tiny)",
        },
        "H2_designed_vs_cloned": {
            "D0": "EXPLORATORY (historical usable D0 Restricted cohort)",
            "D2": "DELIMITED_TO_HISTORICAL_D0 (Scenario B: zero new clones without EXPLICIT_CONSENT)",
            "D3": "NOT_APPLICABLE (preset-only Supertonic-3)",
            "D4": "NOT_APPLICABLE (external heterogeneous MLAAD-tiny)",
        },
        "H3_superadditive_channel_interaction": {
            "D0": "EXPLORATORY",
            "D2": "MIXED: CONFIRMED super-additive for aasist EER (+2.93 pp, p_adj=0.0209) & ssl_aasist_xlsr minDCF (+0.089, p_adj=0.0018); SUB-ADDITIVE saturation for rawnet2 (-21.24 pp, p_adj=0.0018); INCONCLUSIVE for wavlm_forensic",
            "D3": "EVALUATED (descriptive channel degradation in d3_cell_metrics)",
            "D4": "EVALUATED (descriptive channel degradation in d4_cell_metrics)",
        },
        "H4_detector_robustness_C3b_C4b": {
            "D0": "EXPLORATORY (RawNet2 leads on C3b and C4b)",
            "D2": "Contrary to H4, rawnet2 outperforms wavlm_forensic by -20.27 pp (C3b) and -20.56 pp (C4b) in EER (p_adj=0.0018), with severe Opus calibration drift (actDCF 1.66-1.69)",
            "D3": "GENERALIZATION_CHECK (see cohort_eer_matrix D3)",
            "D4": "GENERALIZATION_CHECK (see cohort_eer_matrix D4)",
        },
        "RQ5_calibration_and_threshold_lock": {
            "D2": "D1-frozen calibration reveals severe codec-induced actDCF inflation for rawnet2 (1.66-1.77 under Opus) vs moderate drift for SSL",
            "D3": "Evaluated with D1-frozen calibration without recalibration",
            "D4": "Evaluated with D1-frozen calibration without recalibration",
        },
        "RQ9_defensive_fusion_C4b": {
            "D2": d2_data.get("rq9_fusion_d1_frozen"),
            "D3": d3_data.get("rq9_fusion_d1_frozen_c4b"),
            "D4": d4_summary.get("rq9_fusion_d1_frozen_c4b"),
        },
    }

    return {
        "cohort_eer_matrix": cohort_eers,
        "degradation_c4b_minus_base_eer": degradation_deltas,
        "calibration_drift_c4b_act_minus_min_dcf": cal_drift_c4b,
        "rank_correlations_c4b": rank_corrs,
        "detector_overlap_matrix": DETECTOR_OVERLAP_MATRIX,
        "verdict_matrix": verdict_matrix,
    }


def run_p18_d4_external(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    target_per_class_lang: int = D4_TARGET_PER_CLASS_LANG,
) -> dict[str, Any]:
    """Execute Pipeline P18 (Gate G18): External Corpus D4 + Cross-Cohort Generalization Matrix."""
    for gid in ("G14", "G15", "G16", "G17"):
        db.require_gate(gid)
    seed_permissions(db, default_phase3_permissions())
    for scope in ("cohort:D4:mlaad", "cohort:D4:bonafide_external"):
        check_permission(db, scope, "analysis")
        check_permission(db, scope, "transformation")

    cfg = load_configs(paths.project_root)
    master_seed = cfg.experiment.project.master_seed + 500
    d1_cal = _load_d1_calibration(db)

    p18_dir = paths.v2_root / "p18"
    p18_dir.mkdir(parents=True, exist_ok=True)
    run_id = db.start_run(
        pipeline_id="P18",
        phase=3,
        cohort_id="D4",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=master_seed,
        params={"target_per_class_lang": target_per_class_lang, "conditions": D4_CONDITIONS},
    )

    anomalies: list[str] = []
    metrics: dict[str, Any] = {"target_per_class_lang": target_per_class_lang}
    status: GateStatus = "PASSED"
    notes = ""

    try:
        budget = get_budget_status(db, paths.project_root)
        if budget["active_hours"] >= 320.0:
            raise BudgetExceededError("Active budget >= 320 h: cannot run P18.")
        check_preflight_guards(db, paths.project_root)
    except BudgetExceededError as exc:
        db.finish_run(run_id, status="BLOCKED", active_seconds=0.0, anomalies=[str(exc)])
        raise

    # Build exclusion sets (speakers & SHA-256 from D1/D2)
    excluded_speakers: set[str] = set()
    excluded_sha256: set[str] = set()
    pool_path = paths.v2_root / "p14" / "curated_pool.json"
    if pool_path.exists():
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        for spk in pool.get("speakers", []):
            excluded_speakers.add(str(spk.get("source_speaker_id", "")))
        for prm in pool.get("prompts", []):
            if prm.get("wav_sha256"):
                excluded_sha256.add(str(prm["wav_sha256"]))

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P18") as tracker:
        # --- Stage 18.1: Acquire balanced external D4 masters (resumable manifest) ---
        manifest_path = p18_dir / "d4_masters.json"
        lang_notes: dict[str, str] = {}
        mlaad_repo_used = "mueller91/MLAAD"
        if manifest_path.exists():
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            masters = cached if isinstance(cached, list) and len(cached) > 0 else []
        else:
            masters = []
        if masters:
            console.print(f"[green]P18.1: Reusing {len(masters)} acquired D4 external masters.[/green]")
        else:
            masters = []
            for lang in ("en", "it"):
                console.print(f"[cyan]P18.1: Acquiring {target_per_class_lang} MLAAD + {target_per_class_lang} bonafide ({lang})...[/cyan]")
                mlaad_recs, repo_used, skip_reason = _collect_mlaad_subset(
                    lang=lang,
                    target_n=target_per_class_lang,
                    out_dir=p18_dir / "raw_wav" / lang / "spoof",
                    master_seed=master_seed,
                    tracker=tracker,
                )
                mlaad_repo_used = repo_used
                if skip_reason or not mlaad_recs:
                    lang_notes[lang] = skip_reason or f"No MLAAD clips available for {lang}."
                    continue
                bon_recs = _collect_external_bonafide(
                    lang=lang,
                    target_n=len(mlaad_recs),
                    out_dir=p18_dir / "raw_wav" / lang / "bonafide",
                    excluded_speakers=excluded_speakers,
                    excluded_sha256=excluded_sha256,
                    tracker=tracker,
                )
                # Enforce exact balance per language
                n_bal = min(len(mlaad_recs), len(bon_recs))
                masters.extend(mlaad_recs[:n_bal])
                masters.extend(bon_recs[:n_bal])
                lang_notes[lang] = f"Acquired {n_bal} bonafide + {n_bal} synthetic ({repo_used})."
            if not masters:
                raise RuntimeError(f"P18.1 acquired 0 external masters: {lang_notes}")
            atomic_write_json(manifest_path, masters)

        n_mlaad_gen = len({m["generator_id"] for m in masters if m["label"] == "spoof"})
        metrics["masters_total"] = len(masters)
        metrics["mlaad_unique_generators"] = n_mlaad_gen

        # --- Stage 18.2: 5-condition DSP (D4_orig_16k, D4_norm_lufs23, C2, C3b, C4b) ---
        bg_tracks = _load_background_tracks(paths, target_sr=16000)
        cond_specs = cfg.experiment.dsp_channels.conditions
        eval_dir = p18_dir / "eval_wav"
        trials_meta: list[dict[str, Any]] = []
        console.print(f"[cyan]P18.2: Preparing 5 evaluation conditions across {len(masters)} D4 masters...[/cyan]")

        for idx_m, m in enumerate(masters, start=1):
            tracker.heartbeat()
            mid = m["master_id"]
            bg_hash = int(hashlib.sha256(f"{master_seed}:d4bg:{mid}".encode()).hexdigest()[:16], 16)
            bg_track = bg_tracks[bg_hash % len(bg_tracks)]

            all_exist = all((eval_dir / cid / f"{mid}__{cid}.wav").exists() for cid in D4_CONDITIONS)
            arr_orig: np.ndarray | None = None
            arr_norm: np.ndarray | None = None
            offset_samples = 0
            common_offset_s = 0.0
            if not all_exist:
                raw, sr = sf.read(m["wav_path"], dtype="float32")
                if raw.ndim > 1:
                    raw = raw.mean(axis=1)
                arr_orig = resample_vhq(raw, sr, 16000)
                arr_norm = normalize_lufs(arr_orig, sr=16000, target_lufs=-23.0, true_peak_limit_dbtp=-1.0)
                max_off = max(0, len(bg_track.samples) - len(arr_norm))
                off_hash = int(hashlib.sha256(f"{master_seed}:d4off:{mid}".encode()).hexdigest()[:16], 16)
                offset_samples = off_hash % (max_off + 1) if max_off > 0 else 0
                common_offset_s = float(offset_samples / 16000.0)

            for cond_id in D4_CONDITIONS:
                trial_id = f"{mid}__{cond_id}"
                out_path = eval_dir / cond_id / f"{trial_id}.wav"
                if not out_path.exists():
                    assert arr_orig is not None and arr_norm is not None
                    if cond_id == "D4_orig_16k":
                        wav_bytes = encode_wav_bytes_pcm16(arr_orig, sr=16000)
                    elif cond_id == "D4_norm_lufs23":
                        wav_bytes = encode_wav_bytes_pcm16(arr_norm, sr=16000)
                    else:
                        cspec = cond_specs[cond_id]
                        audio_c = arr_norm
                        if cspec.bg_snr_db is not None:
                            bg_seg = _slice_bg_segment(bg_track.samples, offset_samples, len(audio_c), sr=16000)
                            mix_res = mix_at_snr(
                                audio_c,
                                bg_seg,
                                bg_track_id=bg_track.track_id,
                                bg_offset_s=common_offset_s,
                                target_snr_db=float(cspec.bg_snr_db),
                                sr=16000,
                                true_peak_limit_dbtp=-1.0,
                            )
                            audio_c = mix_res.audio
                        wav_bytes = encode_wav_bytes_pcm16(audio_c, sr=16000)
                        if cspec.codec == "libopus":
                            wav_bytes = transcode_libopus_memory(
                                wav_bytes,
                                bitrate_kbps=int(cspec.bitrate_kbps or 32),
                                opus_app=str(cspec.opus_app or "audio"),
                                target_sr=16000,
                            )
                    write_bytes_atomic(out_path, wav_bytes)
                trials_meta.append(
                    {
                        "trial_id": trial_id,
                        "master_id": mid,
                        "cohort_id": "D4",
                        "lang": m["lang"],
                        "label": m["label"],
                        "source_kind": m["source_kind"],
                        "generator_id": m["generator_id"],
                        "speaker_id": m["speaker_id"],
                        "condition_id": cond_id,
                        "wav_path": str(out_path),
                    }
                )
            if idx_m % 400 == 0 or idx_m == len(masters):
                console.print(f"  P18.2 DSP {idx_m}/{len(masters)}")

        pq.write_table(pa.Table.from_pylist(trials_meta), p18_dir / "d4_trials.parquet")
        metrics["trials_generated"] = len(trials_meta)

        # --- Stage 18.3: 4-Detector Inference (single GPU mutex, OOM halving) ---
        device = "cuda" if torch.cuda.is_available() else "cpu"
        all_det_tables: list[pa.Table] = []
        with GpuMutex(paths.v2_gpu_lock):
            for det_id in DETECTOR_ORDER:
                det_pq = p18_dir / f"scores_{det_id}.parquet"
                if det_pq.exists():
                    tbl = pq.read_table(det_pq)
                    if tbl.num_rows == len(trials_meta):
                        console.print(f"[green]P18.3: Reusing completed {det_id} D4 scores ({tbl.num_rows} rows).[/green]")
                        all_det_tables.append(tbl)
                        continue

                console.print(f"[cyan]P18.3: Scoring {len(trials_meta)} D4 trials with {det_id}...[/cyan]")
                entry = cfg.detectors.detectors[det_id]
                det = build_detector(det_id, entry, paths.project_root)
                det.load(device)
                batch_size = DETECTOR_INIT_BATCH[det_id]
                det_rows: list[dict[str, Any]] = []
                idx = 0
                while idx < len(trials_meta):
                    tracker.heartbeat()
                    chunk = trials_meta[idx : idx + batch_size]
                    crops_per_trial: list[np.ndarray] = []
                    crop_counts: list[int] = []
                    for tr in chunk:
                        arr, _ = sf.read(tr["wav_path"], dtype="float32")
                        if arr.ndim == 2:
                            arr = arr.mean(axis=1)
                        crops = extract_deterministic_crops(arr, sr=16000, window_samples=64600, multi_crop_eval=3)
                        crops_per_trial.append(crops)
                        crop_counts.append(len(crops))
                    flat = np.concatenate(crops_per_trial, axis=0)
                    try:
                        scores_flat = det.score_batch(flat)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if batch_size <= 1:
                            raise
                        batch_size = max(1, batch_size // 2)
                        continue
                    pos = 0
                    for tr, cnt in zip(chunk, crop_counts, strict=True):
                        sc = float(np.mean(scores_flat[pos : pos + cnt]))
                        pos += cnt
                        if not math.isfinite(sc):
                            anomalies.append(f"Non-finite D4 score for {det_id} on {tr['trial_id']}")
                        det_rows.append(
                            {
                                "trial_id": tr["trial_id"],
                                "master_id": tr["master_id"],
                                "cohort_id": "D4",
                                "lang": tr["lang"],
                                "label": tr["label"],
                                "source_kind": tr["source_kind"],
                                "generator_id": tr["generator_id"],
                                "speaker_id": tr["speaker_id"],
                                "condition_id": tr["condition_id"],
                                "detector_id": det_id,
                                "llr_score": sc,
                            }
                        )
                    idx += len(chunk)
                    if idx % 2000 < len(chunk) or idx == len(trials_meta):
                        console.print(f"  {det_id}: {idx}/{len(trials_meta)}")
                det.unload()
                tbl = pa.Table.from_pylist(det_rows)
                pq.write_table(tbl, det_pq)
                all_det_tables.append(tbl)

        combined_d4 = pa.concat_tables(all_det_tables)
        pq.write_table(combined_d4, p18_dir / "d4_scores.parquet")
        metrics["scores_generated"] = combined_d4.num_rows

        # --- Stage 18.4: Evaluate D4 with D1-frozen calibration ONLY ---
        df_d4 = combined_d4.to_pandas()
        d4_cell_metrics: dict[str, dict[str, Any]] = {}
        d4_lang_metrics: dict[str, dict[str, dict[str, Any]]] = {"en": {}, "it": {}}

        for cond_id in D4_CONDITIONS:
            d4_cell_metrics[cond_id] = {}
            for det_id in DETECTOR_ORDER:
                cinfo = d1_cal[det_id]
                sign = float(cinfo["polarity_sign"])
                sub = df_d4[(df_d4["condition_id"] == cond_id) & (df_d4["detector_id"] == det_id)]
                bon_s = sub[sub["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64) * sign
                spf_s = sub[sub["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64) * sign
                m_raw = evaluate_metrics_v2(bon_s, spf_s)
                bon_llr = float(cinfo["multichannel_platt_a"]) * bon_s + float(cinfo["multichannel_platt_b"])
                spf_llr = float(cinfo["multichannel_platt_a"]) * spf_s + float(cinfo["multichannel_platt_b"])
                m_cal = evaluate_metrics_v2(bon_llr, spf_llr, fixed_threshold=0.0)
                m_locked = evaluate_metrics_v2(bon_s, spf_s, fixed_threshold=float(cinfo["tau_clean_opt_raw"]))
                d4_cell_metrics[cond_id][det_id] = {
                    "eer_pct": round(m_raw.rocch_eer_pct, 3),
                    "min_dcf": round(m_raw.min_dcf, 4),
                    "roc_auc": round(m_raw.roc_auc, 4),
                    "act_dcf_clean_locked_d1": round(m_locked.act_dcf, 4),
                    "act_dcf_multichannel_d1": round(m_cal.act_dcf, 4),
                    "cllr_bits_d1_cal": round(m_cal.cllr_raw_bits, 4),
                    "min_cllr_bits": round(m_cal.min_cllr_bits, 4),
                }
                for lang in ("en", "it"):
                    sub_l = sub[sub["lang"] == lang]
                    if len(sub_l) == 0:
                        continue
                    d4_lang_metrics[lang].setdefault(cond_id, {})
                    bl = sub_l[sub_l["label"] == "bonafide"]["llr_score"].to_numpy(dtype=np.float64) * sign
                    sl = sub_l[sub_l["label"] == "spoof"]["llr_score"].to_numpy(dtype=np.float64) * sign
                    if len(bl) == 0 or len(sl) == 0:
                        continue
                    ml = evaluate_metrics_v2(bl, sl)
                    d4_lang_metrics[lang][cond_id][det_id] = {
                        "eer_pct": round(ml.rocch_eer_pct, 3),
                        "min_dcf": round(ml.min_dcf, 4),
                    }

        # Equal-weight D1-frozen fusion on D4 C4b
        fus_bon: dict[str, float] = collections.defaultdict(float)
        fus_spf: dict[str, float] = collections.defaultdict(float)
        for det_id in DETECTOR_ORDER:
            cinfo = d1_cal[det_id]
            sign = float(cinfo["polarity_sign"])
            a = float(cinfo["multichannel_platt_a"])
            b = float(cinfo["multichannel_platt_b"])
            sub = df_d4[(df_d4["condition_id"] == "C4b_wild05_opus32") & (df_d4["detector_id"] == det_id)]
            for row in sub.itertuples():
                val = (a * (row.llr_score * sign) + b) / len(DETECTOR_ORDER)
                if row.label == "bonafide":
                    fus_bon[row.master_id] += val
                else:
                    fus_spf[row.master_id] += val
        m_fus = evaluate_metrics_v2(
            np.array(list(fus_bon.values()), dtype=np.float64),
            np.array(list(fus_spf.values()), dtype=np.float64),
            fixed_threshold=0.0,
        )
        fusion_d4 = {
            "d4_c4b_fusion_eer_pct": round(m_fus.rocch_eer_pct, 3),
            "d4_c4b_fusion_min_dcf": round(m_fus.min_dcf, 4),
            "d4_c4b_fusion_act_dcf": round(m_fus.act_dcf, 4),
        }

        d4_summary = {
            "cohort_id": "D4",
            "sources": {
                "spoof": f"{mlaad_repo_used} (CC-BY-NC-4.0)",
                "bonafide_it": "psiyou/m-ailabs-it_IT (M-AILABS Italian)",
                "bonafide_en": "parler-tts/mls_eng (test split, disjoint speakers)",
            },
            "language_acquisition_notes": lang_notes,
            "n_masters": len(masters),
            "n_mlaad_unique_generators": n_mlaad_gen,
            "n_trials": len(trials_meta),
            "n_scores": int(combined_d4.num_rows),
            "conditions": D4_CONDITIONS,
            "d4_cell_metrics": d4_cell_metrics,
            "d4_lang_metrics": d4_lang_metrics,
            "rq9_fusion_d1_frozen_c4b": fusion_d4,
            "detector_overlap_matrix": DETECTOR_OVERLAP_MATRIX,
            "note": "External audio is NOT labeled 'clean' (D4_orig_16k / D4_norm_lufs23). Evaluated with D1-frozen calibration ONLY.",
        }
        d4_summary_path = p18_dir / "d4_p18_summary.json"
        atomic_write_json(d4_summary_path, d4_summary)

        # --- Stage 18.5: Cross-Cohort Generalization Matrix (D0/D2/D3/D4) ---
        gen_matrix = build_generalization_matrix(paths, d4_summary)
        gen_json_path = p18_dir / "generalization_matrix.json"
        atomic_write_json(gen_json_path, gen_matrix)

        # Write readable Markdown summary of the Generalization Matrix
        md_lines = [
            "# TRACE-Spoof 2.0 — Cross-Cohort Generalization Matrix (D0 / D2 / D3 / D4)",
            "",
            "## 1. Detector EER (%) across Cohorts (Base / C2 / C3b / C4b)",
            "",
            "| Cohort | Condition | AASIST | RawNet2 | SSL-AASIST (XLS-R) | WavLM-Forensic |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for c in ("D0", "D2", "D3", "D4"):
            for cond_k in ("clean_or_norm", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32"):
                row_vals = [gen_matrix["cohort_eer_matrix"][c][cond_k][d] for d in DETECTOR_ORDER]
                fmt = [f"{v:.2f}" if v is not None else "N/A" for v in row_vals]
                md_lines.append(f"| {c} | {cond_k} | {fmt[0]} | {fmt[1]} | {fmt[2]} | {fmt[3]} |")
        md_lines.extend(
            [
                "",
                "## 2. Rank Correlations on C4b (Spearman rho)",
                "",
                "```json",
                json.dumps(gen_matrix["rank_correlations_c4b"], indent=2),
                "```",
                "",
                "## 3. Calibration Drift on C4b (actDCF_D1_multichannel - minDCF)",
                "",
                "```json",
                json.dumps(gen_matrix["calibration_drift_c4b_act_minus_min_dcf"], indent=2),
                "```",
            ]
        )
        gen_md_path = p18_dir / "generalization_matrix.md"
        atomic_write_text(gen_md_path, "\n".join(md_lines) + "\n")

        metrics["d4_summary_json"] = str(d4_summary_path)
        metrics["generalization_matrix_json"] = str(gen_json_path)
        metrics["rq9_fusion_d1_frozen_c4b"] = fusion_d4
        metrics["rank_correlations_c4b"] = gen_matrix["rank_correlations_c4b"]

        status = "PASSED" if not anomalies else "FAILED"
        notes = (
            f"P18 complete: D4 external corpus ({len(masters)} masters across {n_mlaad_gen} MLAAD generators, "
            f"{len(trials_meta)} trials, {combined_d4.num_rows} scores) + Cross-Cohort Generalization Matrix (D0/D2/D3/D4)."
            if status == "PASSED"
            else f"P18 completed with {len(anomalies)} anomalies."
        )

    active_s = tracker.total_active_seconds
    report_json, report_md = db.record_gate(
        gate_id="G18",
        pipeline_id="P18",
        run_id=run_id,
        status=status,
        active_seconds=active_s,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes=notes,
    )
    db.finish_run(run_id, status=status, active_seconds=active_s, anomalies=anomalies, summary={"gate": "G18", "status": status})
    next_op = "tracespoof research run -p P19" if status == "PASSED" else "Resolve P18 issues"
    db.set_control("checkpoint", {"last_pipeline": "P18", "last_status": status, "next_operation": next_op})
    return {
        "gate_id": "G18",
        "pipeline_id": "P18",
        "status": status,
        "report_json": str(report_json),
        "report_md": str(report_md),
        "anomalies": anomalies,
        "metrics": metrics,
    }
