"""Pipeline P14 (Gate G14): MLS EN+IT selection, covariate balance, D1 Scenario B pilot & preregistration freeze."""

from __future__ import annotations

import collections
import gc
import hashlib
import io
import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import datasets
import duckdb
import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import soxr
import torch
from rich.console import Console

from tracespoof.config import load_configs
from tracespoof.detectors.framing import extract_deterministic_crops
from tracespoof.detectors.zoo import build_detector
from tracespoof.dsp.audio_io import (
    compute_active_rms_dbfs,
    compute_peak_dbfs,
    deterministic_rank,
    estimate_median_f0,
    write_pcm16_wav_atomic,
)
from tracespoof.dsp.degradation import (
    BackgroundTrack,
    encode_wav_bytes_pcm16,
    mix_at_snr,
    normalize_lufs,
    resample_vhq,
    transcode_libopus_memory,
    write_bytes_atomic,
)
from tracespoof.mcp_client import VoiceStudioMCPClient, VoiceStudioMCPError
from tracespoof.research.budget import (
    BudgetExceededError,
    BudgetTracker,
    GpuMutex,
    get_budget_status,
    measure_resources,
)
from tracespoof.research.db import (
    GateStatus,
    ResearchDB,
    atomic_write_json,
    atomic_write_text,
    derive_id,
    get_git_commit,
    sha256_file,
)
from tracespoof.research.isolation import (
    audit_cohort_isolation,
    standardized_mean_difference,
    write_preregistration_freeze,
)
from tracespoof.research.p9_quality import (
    _load_whisper_model,
    compute_wer_cer,
    measure_acoustic_qc,
    normalize_text,
)
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import PermissionRecord, seed_permissions

console = Console()

MLS_EN_DATASET = "parler-tts/mls_eng"
MLS_EN_CONFIG = "default"
MLS_IT_DATASET = "facebook/multilingual_librispeech"
MLS_IT_CONFIG = "italian"

COMMON_DUR_MIN_S = 10.0
COMMON_DUR_MAX_S = 14.0
DEFAULT_TARGET_SPEAKERS_PER_LANG = 40  # 20F + 20M -> 80 total (D1=16, D2=64)
DEFAULT_PROMPTS_PER_SPEAKER = 12
D1_FRACTION = 0.20  # 16 / 80 = 20%

PILOT_SPEAKERS_PER_LANG = 4  # 2F + 2M per lang -> 8 balanced speakers
PILOT_PROMPTS_PER_SPEAKER = 4  # 8 x 4 = 32 prompts
PILOT_STEPS = (8, 16, 32)
DETECTOR_ORDER = ("aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic")
DETECTOR_INIT_BATCH = {
    "aasist": 8,
    "rawnet2": 8,
    "ssl_aasist_xlsr": 8,
    "wavlm_forensic": 12,
}

# Parametric Phantom Voice Design templates (strictly disjoint from D0 configs/voice_design_grid.yaml)
_EN_PHANTOM_AGES = ("young adult", "early thirties", "middle-aged", "mature adult", "senior")
_EN_PHANTOM_PITCHES = ("low pitch", "moderately low pitch", "moderate pitch", "moderately high pitch", "high pitch")
_EN_PHANTOM_ACCENTS = (
    "general american accent",
    "received pronunciation british accent",
    "irish accent",
    "scottish accent",
    "new zealand accent",
    "midwestern american accent",
    "southern british accent",
    "atlantic canadian accent",
)
_EN_PHANTOM_STYLES = (
    "clear narrative articulation",
    "warm conversational tone",
    "measured documentary delivery",
    "crisp broadcast cadence",
    "calm studio reading",
)

_IT_PHANTOM_AGES = ("young adult", "early thirties", "middle-aged", "mature adult", "senior")
_IT_PHANTOM_PITCHES = ("low pitch", "moderately low pitch", "moderate pitch", "moderately high pitch", "high pitch")
_IT_PHANTOM_STYLES = (
    "clear standard italian diction",
    "warm narrative delivery",
    "measured documentary tone",
    "crisp studio articulation",
    "calm audiobook cadence",
    "expressive conversational rhythm",
    "formal broadcast delivery",
    "soft relaxed articulation",
)


@dataclass
class CandidateClip:
    raw_id: str
    speaker_key: str
    lang: str
    dataset_id: str
    split_name: str
    transcript: str
    duration_s: float
    rms_dbfs: float
    peak_dbfs: float
    clipping_ratio: float
    speech_activity_ratio: float
    f0_hz: float
    word_count: int
    speech_rate_wps: float
    audio_bytes: bytes


def _load_d0_exclusions(paths: ResearchPaths) -> tuple[dict[str, set[str]], set[str], set[str]]:
    """Read D0 speakers, normalized texts, and audio SHA-256s in read-only mode."""
    con = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
    try:
        spk_rows = con.execute(
            "SELECT lang, original_speaker_key FROM speakers"
        ).fetchall()
        d0_speakers: dict[str, set[str]] = {"en": set(), "it": set()}
        for lang, key in spk_rows:
            d0_speakers.setdefault(str(lang), set()).add(str(key))

        txt_rows = con.execute("SELECT lang, transcript FROM prompts").fetchall()
        d0_texts = {normalize_text(str(t), lang=str(lg)) for lg, t in txt_rows if t}

        sha_rows = con.execute(
            "SELECT sha256 FROM master_utterances WHERE sha256 IS NOT NULL"
        ).fetchall()
        d0_shas = {str(r[0]) for r in sha_rows}
    finally:
        con.close()
    return d0_speakers, d0_texts, d0_shas


def _decode_to_16k(audio_bytes: bytes, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if sr != target_sr:
        arr = np.asarray(soxr.resample(arr, sr, target_sr, quality="VHQ"), dtype=np.float32)
        sr = target_sr
    return arr, sr


def _stream_mls_candidates(
    *,
    lang: str,
    d0_speaker_keys: set[str],
    d0_texts: set[str],
    target_per_gender: int,
    prompts_per_speaker: int,
    max_clips_per_speaker: int = 16,
    dur_min_s: float = COMMON_DUR_MIN_S,
    dur_max_s: float = COMMON_DUR_MAX_S,
    max_scanned_items: int = 45000,
) -> dict[str, list[CandidateClip]]:
    """Selectively stream MLS EN or IT, keeping only disjoint speakers in [10, 14] s."""
    if lang == "en":
        ds_id, ds_cfg = MLS_EN_DATASET, MLS_EN_CONFIG
        splits = ["test", "dev", "train"]
    else:
        ds_id, ds_cfg = MLS_IT_DATASET, MLS_IT_CONFIG
        splits = ["train", "test", "dev"]

    by_speaker: dict[str, list[CandidateClip]] = collections.defaultdict(list)
    seen_texts: set[str] = set(d0_texts)
    speaker_f0_samples: dict[str, list[float]] = collections.defaultdict(list)
    scanned = 0
    oversample_target = target_per_gender + 6  # headroom for SMD matching

    console.print(
        f"[cyan]P14-A: Streaming {lang.upper()} from {ds_id} ({ds_cfg}) "
        f"for >={target_per_gender}F + {target_per_gender}M disjoint speakers ({dur_min_s}-{dur_max_s}s)...[/cyan]"
    )

    for split_name in splits:
        ds = datasets.load_dataset(ds_id, ds_cfg, split=split_name, streaming=True)
        ds = ds.cast_column("audio", datasets.Audio(decode=False))
        for ex in ds:
            scanned += 1
            if scanned > max_scanned_items:
                break

            spk = str(ex.get("speaker_id") or "").strip()
            if not spk or spk in d0_speaker_keys:
                continue
            if len(by_speaker[spk]) >= max_clips_per_speaker:
                continue

            dur = float(ex.get("audio_duration") or 0.0)
            if dur < dur_min_s or dur > dur_max_s:
                continue

            text = str(ex.get("transcript") or ex.get("text") or "").strip()
            norm_txt = normalize_text(text, lang=lang)
            words = norm_txt.split()
            if len(words) < 12 or len(words) > 65:
                continue
            if norm_txt in seen_texts:
                continue

            audio_dict = ex.get("audio") or {}
            audio_bytes = audio_dict.get("bytes")
            if not audio_bytes:
                continue

            try:
                wav, sr = _decode_to_16k(audio_bytes, target_sr=16000)
            except (OSError, RuntimeError, ValueError):
                continue

            actual_dur = float(len(wav) / sr)
            if actual_dur < dur_min_s or actual_dur > dur_max_s:
                continue

            rms = float(compute_active_rms_dbfs(wav, sr))
            peak = float(compute_peak_dbfs(wav))
            clipping_ratio = float(np.mean(np.abs(wav) >= 0.999))
            frame_rms = np.sqrt(
                np.mean(
                    wav[: (len(wav) // 320) * 320].reshape(-1, 320) ** 2,
                    axis=1,
                )
            )
            activity = float(np.mean(frame_rms > 0.005)) if frame_rms.size else 0.0
            if rms < -40.0 or rms > -8.0 or peak >= -0.2 or clipping_ratio >= 0.001 or activity < 0.35:
                continue

            f0 = 0.0
            if len(speaker_f0_samples[spk]) < 5:
                f0_val = estimate_median_f0(wav, sr)
                if f0_val is not None and math.isfinite(f0_val) and 60.0 <= f0_val <= 360.0:
                    f0 = float(f0_val)
                    speaker_f0_samples[spk].append(f0)
            elif speaker_f0_samples[spk]:
                f0 = float(np.median(speaker_f0_samples[spk]))

            raw_id = str(
                ex.get("id")
                or f"{spk}_{ex.get('book_id', ex.get('chapter_id', '0'))}_{float(ex.get('begin_time') or 0.0):.2f}"
            )
            seen_texts.add(norm_txt)
            by_speaker[spk].append(
                CandidateClip(
                    raw_id=raw_id,
                    speaker_key=spk,
                    lang=lang,
                    dataset_id=ds_id,
                    split_name=split_name,
                    transcript=text,
                    duration_s=round(actual_dur, 4),
                    rms_dbfs=round(rms, 3),
                    peak_dbfs=round(peak, 3),
                    clipping_ratio=round(clipping_ratio, 6),
                    speech_activity_ratio=round(activity, 4),
                    f0_hz=round(f0, 2),
                    word_count=len(words),
                    speech_rate_wps=round(len(words) / max(actual_dur, 0.1), 4),
                    audio_bytes=audio_bytes,
                )
            )

            # Check early stopping every 500 scanned items
            if scanned % 500 == 0:
                n_f, n_m = _count_ready_genders(by_speaker, speaker_f0_samples, prompts_per_speaker)
                if n_f >= oversample_target and n_m >= oversample_target:
                    console.print(
                        f"[green]P14-A {lang.upper()}: early stop at {scanned} scanned "
                        f"(ready: {n_f}F, {n_m}M).[/green]"
                    )
                    return by_speaker
        if scanned > max_scanned_items:
            break

    n_f, n_m = _count_ready_genders(by_speaker, speaker_f0_samples, prompts_per_speaker)
    console.print(
        f"[cyan]P14-A {lang.upper()} stream complete ({scanned} scanned): ready {n_f}F, {n_m}M speakers.[/cyan]"
    )
    return by_speaker


def _count_ready_genders(
    by_speaker: dict[str, list[CandidateClip]],
    speaker_f0_samples: dict[str, list[float]],
    min_clips: int,
) -> tuple[int, int]:
    n_f = 0
    n_m = 0
    for spk, clips in by_speaker.items():
        if len(clips) < min_clips:
            continue
        f0s = [c.f0_hz for c in clips if c.f0_hz > 0.0] or speaker_f0_samples.get(spk, [])
        if not f0s:
            continue
        if float(np.median(f0s)) >= 165.0:
            n_f += 1
        else:
            n_m += 1
    return n_f, n_m


def _classify_and_summarize_speakers(
    by_speaker: dict[str, list[CandidateClip]],
    *,
    prompts_per_speaker: int,
    master_seed: int,
) -> list[dict[str, Any]]:
    """Summarize each eligible speaker (>= prompts_per_speaker clips) with median F0 gender & covariates."""
    summaries: list[dict[str, Any]] = []
    for spk, clips in sorted(by_speaker.items()):
        if len(clips) < prompts_per_speaker:
            continue
        f0s = [c.f0_hz for c in clips if c.f0_hz > 0.0]
        if not f0s:
            continue
        med_f0 = float(np.median(f0s))
        gender = "female" if med_f0 >= 165.0 else "male"
        # Deterministically select prompts_per_speaker clips closest to 12.0s center for tight SMD
        ranked = sorted(
            clips,
            key=lambda c: (
                abs(c.duration_s - 12.0),
                deterministic_rank(master_seed, f"clip:{spk}:{c.raw_id}"),
            ),
        )[:prompts_per_speaker]
        summaries.append(
            {
                "speaker_key": spk,
                "lang": clips[0].lang,
                "dataset_id": clips[0].dataset_id,
                "gender": gender,
                "median_f0_hz": round(med_f0, 2),
                "mean_duration_s": round(float(np.mean([c.duration_s for c in ranked])), 4),
                "mean_rms_dbfs": round(float(np.mean([c.rms_dbfs for c in ranked])), 3),
                "mean_word_count": round(float(np.mean([c.word_count for c in ranked])), 3),
                "mean_speech_rate_wps": round(float(np.mean([c.speech_rate_wps for c in ranked])), 4),
                "clips": ranked,
            }
        )
    return summaries


def _select_balanced_speakers(
    en_pool: list[dict[str, Any]],
    it_pool: list[dict[str, Any]],
    *,
    target_per_lang: int,
    master_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select matched EN and IT speakers (equal F/M per lang) minimizing EN-IT covariate SMD."""
    en_f = [s for s in en_pool if s["gender"] == "female"]
    en_m = [s for s in en_pool if s["gender"] == "male"]
    it_f = [s for s in it_pool if s["gender"] == "female"]
    it_m = [s for s in it_pool if s["gender"] == "male"]

    max_per_gender = min(target_per_lang // 2, len(en_f), len(en_m), len(it_f), len(it_m))
    if max_per_gender < 4:
        raise RuntimeError(
            f"Insufficient balanced MLS speakers: EN=({len(en_f)}F,{len(en_m)}M), "
            f"IT=({len(it_f)}F,{len(it_m)}M)."
        )
    # Keep total per lang divisible by 4 (and 5 if possible for clean 20%/80% D1/D2 split)
    if max_per_gender >= 20:
        n_pg = 20
    elif max_per_gender >= 15:
        n_pg = 15
    elif max_per_gender >= 10:
        n_pg = 10
    else:
        n_pg = (max_per_gender // 2) * 2

    def _match_gender(a_list: list[dict[str, Any]], b_list: list[dict[str, Any]], k: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        # Choose k from smaller pool closest to median duration/rms, then 1:1 nearest match from larger pool
        def _zvec(s: dict[str, Any]) -> np.ndarray:
            return np.array(
                [
                    (s["mean_duration_s"] - 12.0) / 1.0,
                    (s["mean_rms_dbfs"] + 22.0) / 4.0,
                    (s["mean_speech_rate_wps"] - 2.6) / 0.5,
                ],
                dtype=np.float64,
            )

        a_sorted = sorted(
            a_list,
            key=lambda s: (float(np.linalg.norm(_zvec(s))), deterministic_rank(master_seed, f"spk:{s['lang']}:{s['speaker_key']}")),
        )
        b_sorted = sorted(
            b_list,
            key=lambda s: (float(np.linalg.norm(_zvec(s))), deterministic_rank(master_seed, f"spk:{s['lang']}:{s['speaker_key']}")),
        )
        sel_b = b_sorted[:k]
        remaining_a = list(a_sorted)
        sel_a: list[dict[str, Any]] = []
        for sb in sel_b:
            vb = _zvec(sb)
            best_idx = min(
                range(len(remaining_a)),
                key=lambda i: float(np.linalg.norm(_zvec(remaining_a[i]) - vb)),
            )
            sel_a.append(remaining_a.pop(best_idx))
        return sel_a, sel_b

    sel_en_f, sel_it_f = _match_gender(en_f, it_f, n_pg)
    sel_en_m, sel_it_m = _match_gender(en_m, it_m, n_pg)
    return sel_en_f + sel_en_m, sel_it_f + sel_it_m


def _assign_d1_d2_cohorts(
    speakers: list[dict[str, Any]],
    *,
    d1_per_gender: int,
    master_seed: int,
) -> list[dict[str, Any]]:
    """Assign speakers within one language to D1 (dev) and D2 (prospective confirm) minimizing D1-D2 SMD."""
    out: list[dict[str, Any]] = []
    for gender in ("female", "male"):
        sub = [s for s in speakers if s["gender"] == gender]
        # Sort by composite covariate score and interleave systematically so D1 & D2 have matched quantiles
        sub.sort(
            key=lambda s: (
                s["mean_duration_s"],
                s["mean_rms_dbfs"],
                deterministic_rank(master_seed, f"split:{s['lang']}:{s['speaker_key']}"),
            )
        )
        n = len(sub)
        step = max(1, n // max(1, d1_per_gender))
        d1_indices = set()
        for idx in range(step // 2, n, step):
            if len(d1_indices) < d1_per_gender:
                d1_indices.add(idx)
        for i, s in enumerate(sub):
            s_copy = dict(s)
            s_copy["cohort_id"] = "D1" if i in d1_indices else "D2"
            out.append(s_copy)
    return out


def _build_v2_phantom_description(lang: str, gender: str, idx: int) -> str:
    """Generate deterministic parametric Phantom voice descriptions disjoint from D0."""
    if lang == "en":
        age = _EN_PHANTOM_AGES[idx % len(_EN_PHANTOM_AGES)]
        pitch = _EN_PHANTOM_PITCHES[(idx // 2) % len(_EN_PHANTOM_PITCHES)]
        accent = _EN_PHANTOM_ACCENTS[idx % len(_EN_PHANTOM_ACCENTS)]
        style = _EN_PHANTOM_STYLES[(idx // 3) % len(_EN_PHANTOM_STYLES)]
        return f"{gender}, {age}, {pitch}, {accent}, {style}"
    age = _IT_PHANTOM_AGES[idx % len(_IT_PHANTOM_AGES)]
    pitch = _IT_PHANTOM_PITCHES[(idx // 2) % len(_IT_PHANTOM_PITCHES)]
    style = _IT_PHANTOM_STYLES[idx % len(_IT_PHANTOM_STYLES)]
    return f"{gender}, {age}, {pitch}, {style}"


def _compute_smd_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute SMD balance metrics across EN vs IT and D1 vs D2."""
    metrics = ("duration_s", "rms_dbfs", "word_count", "speech_rate_wps")
    en_r = [r for r in records if r["lang"] == "en"]
    it_r = [r for r in records if r["lang"] == "it"]
    d1_r = [r for r in records if r["cohort_id"] == "D1"]
    d2_r = [r for r in records if r["cohort_id"] == "D2"]

    en_vs_it = {
        m: round(
            standardized_mean_difference(
                np.array([r[m] for r in en_r], dtype=np.float64),
                np.array([r[m] for r in it_r], dtype=np.float64),
            ),
            4,
        )
        for m in metrics
    }
    d1_vs_d2 = {
        m: round(
            standardized_mean_difference(
                np.array([r[m] for r in d1_r], dtype=np.float64),
                np.array([r[m] for r in d2_r], dtype=np.float64),
            ),
            4,
        )
        for m in metrics
    }
    return {
        "target_abs_smd": 0.10,
        "en_vs_it": en_vs_it,
        "d1_vs_d2": d1_vs_d2,
        "en_vs_it_exceptions": [k for k, v in en_vs_it.items() if abs(v) >= 0.10],
        "d1_vs_d2_exceptions": [k for k, v in d1_vs_d2.items() if abs(v) >= 0.10],
    }


def curate_mls_pool(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    target_speakers_per_lang: int = DEFAULT_TARGET_SPEAKERS_PER_LANG,
    prompts_per_speaker: int = DEFAULT_PROMPTS_PER_SPEAKER,
    force: bool = False,
) -> dict[str, Any]:
    """Stage 14A: Curate MLS EN+IT bonafide pool, audit D0/D1/D2 isolation, register DB & V2 Phantom grid."""
    p14_dir = paths.v2_root / "p14"
    p14_dir.mkdir(parents=True, exist_ok=True)
    pool_json = p14_dir / "curated_pool.json"

    if pool_json.exists() and not force:
        existing = json.loads(pool_json.read_text(encoding="utf-8"))
        if existing.get("isolation_passed") and existing.get("n_prompts", 0) > 0:
            console.print(
                f"[green]P14-A: Reusing curated MLS pool ({existing['n_speakers']} speakers, "
                f"{existing['n_prompts']} prompts).[/green]"
            )
            return existing

    cfg = load_configs(paths.project_root)
    master_seed = cfg.experiment.project.master_seed + 200  # v2 seed namespace
    d0_speakers, d0_texts, _d0_shas = _load_d0_exclusions(paths)

    target_pg = target_speakers_per_lang // 2
    en_raw = _stream_mls_candidates(
        lang="en",
        d0_speaker_keys=d0_speakers.get("en", set()),
        d0_texts=d0_texts,
        target_per_gender=target_pg,
        prompts_per_speaker=prompts_per_speaker,
    )
    it_raw = _stream_mls_candidates(
        lang="it",
        d0_speaker_keys=d0_speakers.get("it", set()),
        d0_texts=d0_texts,
        target_per_gender=target_pg,
        prompts_per_speaker=prompts_per_speaker,
    )

    en_sum = _classify_and_summarize_speakers(en_raw, prompts_per_speaker=prompts_per_speaker, master_seed=master_seed)
    it_sum = _classify_and_summarize_speakers(it_raw, prompts_per_speaker=prompts_per_speaker, master_seed=master_seed)

    sel_en, sel_it = _select_balanced_speakers(
        en_sum,
        it_sum,
        target_per_lang=target_speakers_per_lang,
        master_seed=master_seed,
    )
    n_per_gender = len(sel_en) // 2
    d1_per_gender = max(2, round(n_per_gender * D1_FRACTION))
    assigned_en = _assign_d1_d2_cohorts(sel_en, d1_per_gender=d1_per_gender, master_seed=master_seed)
    assigned_it = _assign_d1_d2_cohorts(sel_it, d1_per_gender=d1_per_gender, master_seed=master_seed)
    all_speakers = assigned_en + assigned_it

    # Persist bonafide WAVs, participants, permissions, source_assets, and V2 Phantom profiles
    bonafide_records: list[dict[str, Any]] = []
    speaker_manifest: list[dict[str, Any]] = []
    phantom_manifest: list[dict[str, Any]] = []

    # Register D1 and D2 cohorts (D2 strictly blinded!)
    db.conn.execute(
        """
        INSERT OR REPLACE INTO cohorts (cohort_id, role, description, blinded, frozen, metadata_json)
        VALUES
            ('D1', 'development', 'TRACE-Spoof 2.0 development/calibration cohort (MLS EN+IT, Scenario B)', FALSE, FALSE, ?),
            ('D2', 'prospective_confirm', 'TRACE-Spoof 2.0 prospective confirmation cohort (MLS EN+IT, Scenario B)', TRUE, FALSE, ?)
        """,
        [
            json.dumps({"scenario": "B", "corpus": "MLS_EN_IT"}),
            json.dumps({"scenario": "B", "corpus": "MLS_EN_IT"}),
        ],
    )

    # Register granular Scenario B permissions for D1 and D2
    perm_records: list[PermissionRecord] = []
    for cid in ("D1", "D2"):
        for ds_scope, ds_url in (
            (f"cohort:{cid}:mls_en", "https://www.openslr.org/94"),
            (f"cohort:{cid}:mls_it", "https://www.openslr.org/94"),
        ):
            for right, status in (
                ("analysis", "AUTHORIZED"),
                ("transformation", "AUTHORIZED"),
                ("redistribution", "AUTHORIZED"),
                ("embedding", "AUTHORIZED"),
                ("generation", "PROHIBITED"),
            ):
                perm_records.append(
                    PermissionRecord(
                        asset_scope=ds_scope,
                        cohort_id=cid,
                        right_type=right,  # type: ignore[arg-type]
                        status=status,  # type: ignore[arg-type]
                        speaker_permission="UNVERIFIED",
                        license_id="CC-BY-4.0",
                        source_url=ds_url,
                        evidence="OpenSLR 94 / MLS CC-BY-4.0 public license; no individual voice cloning consent (Scenario B).",
                        restrictions="Voice cloning prohibited under Scenario B; attribution required for redistribution.",
                    )
                )
        for right in ("analysis", "transformation", "generation", "redistribution", "embedding"):
            perm_records.append(
                PermissionRecord(
                    asset_scope=f"cohort:{cid}:phantom_v2",
                    cohort_id=cid,
                    right_type=right,  # type: ignore[arg-type]
                    status="AUTHORIZED",
                    speaker_permission="NOT_APPLICABLE",
                    license_id="Apache-2.0",
                    source_url="https://huggingface.co/k2-fsa/OmniVoice",
                    evidence="Parametric Phantom Speaker voice design (no human speaker reference audio).",
                    restrictions="Label explicitly as synthetic parametric voice.",
                )
            )
    seed_permissions(db, perm_records)

    counters: dict[tuple[str, str], int] = collections.defaultdict(int)
    for spk in all_speakers:
        lang = spk["lang"]
        gender = spk["gender"]
        cid = spk["cohort_id"]
        counters[(lang, gender)] += 1
        idx = counters[(lang, gender)]
        g_tag = "F" if gender == "female" else "M"
        local_spk_id = f"V2_{cid}_{lang.upper()}_{g_tag}{idx:02d}"
        key_hash = hashlib.sha256(f"{spk['dataset_id']}:{spk['speaker_key']}".encode()).hexdigest()
        part_id = derive_id(cohort=cid, source_hash=key_hash[:16], params={"lang": lang}, version="v2", prefix="part")

        # Phantom profile paired 1:1 with this speaker
        phantom_key = f"V2_DSN_{cid}_{lang.upper()}_{g_tag}{idx:02d}"
        phantom_desc = _build_v2_phantom_description(lang, gender, idx - 1)
        phantom_part_id = derive_id(cohort=cid, source_hash=phantom_key, params={"lang": lang}, version="v2", prefix="phan")

        db.conn.execute(
            """
            INSERT OR REPLACE INTO participants
                (participant_id, cohort_id, original_key_hash, local_speaker_id, lang, gender,
                 source_dataset, participant_kind, linked_participant_id, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'human', NULL, ?)
            """,
            [
                part_id,
                cid,
                key_hash,
                local_spk_id,
                lang,
                gender,
                spk["dataset_id"],
                json.dumps(
                    {
                        "median_f0_hz": spk["median_f0_hz"],
                        "mean_duration_s": spk["mean_duration_s"],
                        "mean_rms_dbfs": spk["mean_rms_dbfs"],
                    }
                ),
            ],
        )
        db.conn.execute(
            """
            INSERT OR REPLACE INTO participants
                (participant_id, cohort_id, original_key_hash, local_speaker_id, lang, gender,
                 source_dataset, participant_kind, linked_participant_id, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, 'voicestudio_omnivoice_v2', 'phantom_profile', ?, ?)
            """,
            [
                phantom_part_id,
                cid,
                hashlib.sha256(phantom_key.encode()).hexdigest(),
                phantom_key,
                lang,
                gender,
                part_id,
                json.dumps({"description": phantom_desc}),
            ],
        )

        speaker_manifest.append(
            {
                "participant_id": part_id,
                "cohort_id": cid,
                "local_speaker_id": local_spk_id,
                "original_key_hash": key_hash,
                "lang": lang,
                "gender": gender,
                "dataset_id": spk["dataset_id"],
                "median_f0_hz": spk["median_f0_hz"],
                "phantom_participant_id": phantom_part_id,
                "phantom_key": phantom_key,
            }
        )
        phantom_manifest.append(
            {
                "phantom_participant_id": phantom_part_id,
                "cohort_id": cid,
                "phantom_key": phantom_key,
                "linked_participant_id": part_id,
                "linked_local_speaker_id": local_spk_id,
                "lang": lang,
                "gender": gender,
                "description": phantom_desc,
            }
        )

        for p_idx, clip in enumerate(spk["clips"], start=1):
            prompt_id = f"V2_{cid}_{lang.upper()}_{g_tag}{idx:02d}_P{p_idx:02d}"
            master_id = f"BON_{prompt_id}"
            wav_rel = Path("data/v2/bonafide") / cid / f"{master_id}.wav"
            wav_abs = paths.project_root / wav_rel
            if wav_abs.exists():
                wav_sha = sha256_file(wav_abs)
            else:
                wav_arr, sr = _decode_to_16k(clip.audio_bytes, target_sr=16000)
                wav_sha = write_pcm16_wav_atomic(wav_abs, wav_arr, sr)

            asset_id = derive_id(cohort=cid, source_hash=master_id, params={"lang": lang}, version="v2", prefix="asset")
            perm_id = PermissionRecord(
                asset_scope=f"cohort:{cid}:mls_{lang}",
                cohort_id=cid,
                right_type="analysis",
                status="AUTHORIZED",
                speaker_permission="UNVERIFIED",
                license_id="CC-BY-4.0",
                source_url="https://www.openslr.org/94",
                evidence="",
            ).permission_id
            db.conn.execute(
                """
                INSERT OR REPLACE INTO source_assets
                    (asset_id, cohort_id, participant_id, asset_kind, lang, source_dataset,
                     local_path, sha256, duration_s, sample_rate_hz, license_id, permission_id,
                     quarantined, metadata_json)
                VALUES (?, ?, ?, 'bonafide_eval', ?, ?, ?, ?, ?, 16000, 'CC-BY-4.0', ?, FALSE, ?)
                """,
                [
                    asset_id,
                    cid,
                    part_id,
                    lang,
                    clip.dataset_id,
                    str(wav_rel).replace("\\", "/"),
                    wav_sha,
                    clip.duration_s,
                    perm_id,
                    json.dumps(
                        {
                            "prompt_id": prompt_id,
                            "master_id": master_id,
                            "raw_id": clip.raw_id,
                            "split": clip.split_name,
                            "transcript": clip.transcript,
                            "rms_dbfs": clip.rms_dbfs,
                            "word_count": clip.word_count,
                            "speech_rate_wps": clip.speech_rate_wps,
                        }
                    ),
                ],
            )
            bonafide_records.append(
                {
                    "cohort_id": cid,
                    "prompt_id": prompt_id,
                    "master_id": master_id,
                    "participant_id": part_id,
                    "local_speaker_id": local_spk_id,
                    "speaker_key_hash": key_hash,
                    "phantom_participant_id": phantom_part_id,
                    "phantom_key": phantom_key,
                    "lang": lang,
                    "gender": gender,
                    "dataset_id": clip.dataset_id,
                    "split": clip.split_name,
                    "transcript": clip.transcript,
                    "wav_rel_path": str(wav_rel).replace("\\", "/"),
                    "audio_sha256": wav_sha,
                    "duration_s": clip.duration_s,
                    "rms_dbfs": clip.rms_dbfs,
                    "word_count": clip.word_count,
                    "speech_rate_wps": clip.speech_rate_wps,
                }
            )

    # Strict D0 vs D1 vs D2 isolation audit
    d0_audit_recs: list[dict[str, Any]] = []
    con_v1 = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
    try:
        rows = con_v1.execute(
            """
            SELECT s.lang, s.source_dataset, s.original_speaker_key, p.transcript, m.sha256
            FROM prompts p
            JOIN speakers s ON s.speaker_id = p.speaker_id
            JOIN master_utterances m ON m.prompt_id = p.prompt_id AND m.source_kind = 'bonafide'
            """
        ).fetchall()
        for lg, ds_name, spk_key, tr, sha in rows:
            d0_audit_recs.append(
                {
                    "cohort_id": "D0",
                    "speaker_key_hash": hashlib.sha256(f"{ds_name}:{spk_key}".encode()).hexdigest(),
                    "audio_sha256": str(sha or ""),
                    "transcript": str(tr or ""),
                    "lang": str(lg),
                }
            )
    finally:
        con_v1.close()

    iso = audit_cohort_isolation(d0_audit_recs + bonafide_records)
    if not iso.passed:
        raise RuntimeError(
            f"Cohort isolation FAILED: spk={len(iso.speaker_overlaps)}, "
            f"sha={len(iso.audio_sha_overlaps)}, txt={len(iso.text_overlaps)}"
        )

    smd_report = _compute_smd_report(bonafide_records)
    atomic_write_json(p14_dir / "smd_balance.json", smd_report)

    n_d1_spk = sum(1 for s in speaker_manifest if s["cohort_id"] == "D1")
    n_d2_spk = sum(1 for s in speaker_manifest if s["cohort_id"] == "D2")
    pool_summary = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scenario": "B",
        "common_duration_window_s": [COMMON_DUR_MIN_S, COMMON_DUR_MAX_S],
        "n_speakers": len(speaker_manifest),
        "n_speakers_en": sum(1 for s in speaker_manifest if s["lang"] == "en"),
        "n_speakers_it": sum(1 for s in speaker_manifest if s["lang"] == "it"),
        "n_speakers_d1": n_d1_spk,
        "n_speakers_d2": n_d2_spk,
        "prompts_per_speaker": prompts_per_speaker,
        "n_prompts": len(bonafide_records),
        "isolation_passed": iso.passed,
        "isolation_overlaps": {
            "speakers": len(iso.speaker_overlaps),
            "audio_sha": len(iso.audio_sha_overlaps),
            "texts": len(iso.text_overlaps),
        },
        "smd_balance": smd_report,
        "speakers": speaker_manifest,
        "phantoms": phantom_manifest,
        "prompts": bonafide_records,
    }
    atomic_write_json(pool_json, pool_summary)
    console.print(
        f"[green]P14-A complete: {len(speaker_manifest)} speakers (D1={n_d1_spk}, D2={n_d2_spk}), "
        f"{len(bonafide_records)} prompts, isolation PASSED, EN-IT SMD={smd_report['en_vs_it']}.[/green]"
    )
    return pool_summary


def _slice_bg_segment(bg: np.ndarray, offset_samples: int, n_samples: int, *, sr: int = 16000, fade_ms: float = 15.0) -> np.ndarray:
    """Slice a background segment starting at a fixed prompt-group offset with 15 ms cosine fades."""
    if len(bg) >= offset_samples + n_samples:
        seg = bg[offset_samples : offset_samples + n_samples].copy()
    else:
        rolled = np.roll(bg, -(offset_samples % len(bg)))
        reps = math.ceil(n_samples / len(rolled))
        seg = np.tile(rolled, reps)[:n_samples].copy()
    fade_len = min(int(sr * fade_ms / 1000.0), n_samples // 4)
    if fade_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len)))
        seg[:fade_len] *= ramp
        seg[-fade_len:] *= ramp[::-1]
    return seg


def _load_background_tracks(paths: ResearchPaths, target_sr: int = 16000) -> list[BackgroundTrack]:
    """Load the D0 background WAV tracks (read-only) from data/raw_backgrounds/ for symmetric P14/P15 DSP."""
    bg_root = paths.project_root / "data" / "raw_backgrounds"
    wavs = sorted(bg_root.rglob("*.wav"))
    if not wavs:
        raise RuntimeError(f"No background WAVs found under {bg_root}")
    tracks: list[BackgroundTrack] = []
    for wav_path in wavs:
        pool = wav_path.parent.name
        tid = wav_path.stem
        arr, sr = sf.read(wav_path, dtype="float32")
        arr64 = resample_vhq(arr, sr, target_sr)
        tracks.append(BackgroundTrack(track_id=tid, pool=pool, samples=arr64, sample_rate_hz=target_sr))
    return tracks


def _select_pilot_subset(pool: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select 8 balanced D1 speakers (4 EN: 2F+2M, 4 IT: 2F+2M) x 4 prompts = 32 prompts."""
    d1_spks = [s for s in pool["speakers"] if s["cohort_id"] == "D1"]
    selected_spks: list[dict[str, Any]] = []
    for lang in ("en", "it"):
        for gender in ("female", "male"):
            sub = [s for s in d1_spks if s["lang"] == lang and s["gender"] == gender]
            selected_spks.extend(sub[: PILOT_SPEAKERS_PER_LANG // 2])
    sel_ids = {s["participant_id"] for s in selected_spks}
    by_spk: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for prm in pool["prompts"]:
        if prm["participant_id"] in sel_ids:
            by_spk[prm["participant_id"]].append(prm)
    pilot_prompts: list[dict[str, Any]] = []
    for s in selected_spks:
        pilot_prompts.extend(by_spk[s["participant_id"]][:PILOT_PROMPTS_PER_SPEAKER])
    return selected_spks, pilot_prompts


def run_d1_pilot(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    pool: dict[str, Any],
    tracker: BudgetTracker,
) -> dict[str, Any]:
    """Stage 14B: Scenario B D1 pilot (8 balanced speakers x 4 prompts = 128 masters, 896 trials, 3,584 scores)."""
    p14_dir = paths.v2_root / "p14"
    pilot_dir = p14_dir / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    pilot_summary_path = p14_dir / "pilot_benchmark.json"

    if pilot_summary_path.exists():
        existing = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
        if existing.get("status") == "COMPLETED":
            console.print("[green]P14-B: Reusing completed D1 pilot benchmark.[/green]")
            return existing

    cfg = load_configs(paths.project_root)
    mcp_url = cfg.experiment.voicestudio.mcp_url
    pilot_spks, pilot_prompts = _select_pilot_subset(pool)
    phantom_by_key = {p["phantom_key"]: p for p in pool["phantoms"]}

    # --- Sub-step 14B.1: VoiceStudio Phantom Synthesis (96 WAVs) ---
    profiles_cache_path = pilot_dir / "pilot_profiles.json"
    profiles_cache: dict[str, str] = (
        json.loads(profiles_cache_path.read_text(encoding="utf-8"))
        if profiles_cache_path.exists()
        else {}
    )
    synth_timings_path = pilot_dir / "pilot_synth_timings.json"
    synth_timings: dict[str, dict[str, Any]] = (
        json.loads(synth_timings_path.read_text(encoding="utf-8"))
        if synth_timings_path.exists()
        else {}
    )

    synth_tasks: list[dict[str, Any]] = []
    for prm in pilot_prompts:
        pkey = prm["phantom_key"]
        for steps in PILOT_STEPS:
            mid = f"DSN_S{steps:02d}_{prm['prompt_id']}"
            out_wav = pilot_dir / "master_wav" / f"steps_{steps:02d}" / f"{mid}.wav"
            synth_tasks.append(
                {
                    "master_id": mid,
                    "prompt_id": prm["prompt_id"],
                    "lang": prm["lang"],
                    "phantom_key": pkey,
                    "phantom_desc": phantom_by_key[pkey]["description"],
                    "steps": steps,
                    "transcript": prm["transcript"],
                    "out_wav": out_wav,
                }
            )

    missing_synth = [t for t in synth_tasks if not t["out_wav"].exists()]
    if missing_synth:
        try:
            with VoiceStudioMCPClient(
                mcp_url=mcp_url,
                client_id=cfg.experiment.voicestudio.client_id_header,
                timeout_s=float(cfg.experiment.voicestudio.request_timeout_s),
            ) as mcp:
                mcp.health_check()
                # Register missing pilot Phantom profiles
                for spk in pilot_spks:
                    pkey = spk["phantom_key"]
                    if pkey not in profiles_cache:
                        pinfo = phantom_by_key[pkey]
                        res = mcp.design_voice(
                            name=pkey,
                            description=pinfo["description"],
                            lang=pinfo["lang"],
                        )
                        vpid = str(res.get("profile_id") or res.get("id") or res.get("voice_id") or "")
                        if not vpid:
                            raise VoiceStudioMCPError(f"design_voice returned no profile_id: {res}")
                        profiles_cache[pkey] = vpid
                        atomic_write_json(profiles_cache_path, profiles_cache)

                # Synthesize missing pilot clips
                console.print(f"[cyan]P14-B.1: Synthesizing {len(missing_synth)} D1 pilot Phantom clips...[/cyan]")
                for idx_t, task in enumerate(missing_synth, start=1):
                    tracker.heartbeat()
                    vpid = profiles_cache[task["phantom_key"]]
                    t0 = time.monotonic()
                    retries = 0
                    while True:
                        try:
                            mcp.synthesize(
                                text=task["transcript"],
                                profile_id=vpid,
                                lang=task["lang"],
                                steps=task["steps"],
                                out_wav=str(task["out_wav"]),
                                speed=cfg.experiment.synthesis.speed,
                                trim_engine_silence=cfg.experiment.synthesis.trim_engine_silence,
                            )
                            break
                        except (VoiceStudioMCPError, httpx.HTTPError) as exc:
                            retries += 1
                            if retries > cfg.experiment.voicestudio.max_retries:
                                raise RuntimeError(f"Pilot synthesis failed for {task['master_id']}: {exc}") from exc
                            time.sleep(2.0)
                    dt = time.monotonic() - t0
                    snap = measure_resources(paths.project_root)
                    synth_timings[task["master_id"]] = {
                        "steps": task["steps"],
                        "lang": task["lang"],
                        "elapsed_s": round(dt, 3),
                        "retries": retries,
                        "vram_used_mib": snap.vram_used_mib,
                    }
                    if idx_t % 8 == 0 or idx_t == len(missing_synth):
                        atomic_write_json(synth_timings_path, synth_timings)
                        console.print(f"  Pilot synth {idx_t}/{len(missing_synth)} (last {dt:.1f}s)")
        except (httpx.ConnectError, httpx.HTTPError, VoiceStudioMCPError) as exc:
            return {
                "status": "BLOCKED_MCP",
                "reason": (
                    f"VoiceStudio MCP not reachable at {mcp_url} ({type(exc).__name__}: {exc}). "
                    f"Remaining pilot syntheses: {len(missing_synth)}/{len(synth_tasks)}. "
                    "Start VoiceStudio MCP and re-run `tracespoof research run -p P14` to resume."
                ),
                "completed_synth": len(synth_tasks) - len(missing_synth),
                "total_synth": len(synth_tasks),
            }

    # --- Sub-step 14B.2: Verify GPU VRAM free before ASR + Detectors ---
    snap_pre = measure_resources(paths.project_root)
    if torch.cuda.is_available() and snap_pre.vram_free_mib < 2200:
        return {
            "status": "BLOCKED_VRAM",
            "reason": (
                f"GPU VRAM free is only {snap_pre.vram_free_mib} MiB (< 2200 MiB required for ASR/detectors). "
                "All 96 pilot Phantom syntheses are saved on disk. Close VoiceStudio to release GPU VRAM, "
                "then re-run `tracespoof research run -p P14` to complete Stage 14B.2 + 14C."
            ),
            "completed_synth": len(synth_tasks),
            "total_synth": len(synth_tasks),
        }

    # Build full 128-master list (32 bonafide + 96 designed)
    masters: list[dict[str, Any]] = []
    for prm in pilot_prompts:
        masters.append(
            {
                "master_id": prm["master_id"],
                "prompt_id": prm["prompt_id"],
                "lang": prm["lang"],
                "source_kind": "bonafide",
                "steps": 0,
                "transcript": prm["transcript"],
                "wav_path": paths.project_root / prm["wav_rel_path"],
            }
        )
    for task in synth_tasks:
        masters.append(
            {
                "master_id": task["master_id"],
                "prompt_id": task["prompt_id"],
                "lang": task["lang"],
                "source_kind": "designed",
                "steps": task["steps"],
                "transcript": task["transcript"],
                "wav_path": task["out_wav"],
            }
        )

    # --- ASR + Acoustic QC on 128 pilot masters ---
    t_asr0 = time.monotonic()
    asr_rows: list[dict[str, Any]] = []
    with GpuMutex(paths.v2_gpu_lock):
        model, backend_label, _ = _load_whisper_model("auto")
        for m in masters:
            tracker.heartbeat()
            qc, arr = measure_acoustic_qc(Path(m["wav_path"]))
            segs, _ = model.transcribe(arr, language=m["lang"], beam_size=1, vad_filter=False)
            hyp = " ".join(s.text.strip() for s in segs).strip()
            ref_norm = normalize_text(m["transcript"], lang=m["lang"])
            hyp_norm = normalize_text(hyp, lang=m["lang"])
            wer_d = compute_wer_cer(ref_norm, hyp_norm)
            asr_rows.append(
                {
                    "master_id": m["master_id"],
                    "source_kind": m["source_kind"],
                    "steps": m["steps"],
                    "lang": m["lang"],
                    "duration_s": qc["duration_s"],
                    "wer": wer_d["wer"],
                    "cer": wer_d["cer"],
                    "clipping_ratio": qc["clipping_ratio"],
                }
            )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    asr_elapsed_s = time.monotonic() - t_asr0

    # --- Symmetric 7-condition DSP with COMMON background offset per prompt group ---
    t_dsp0 = time.monotonic()
    bg_tracks = _load_background_tracks(paths, target_sr=16000)
    cond_specs = cfg.experiment.dsp_channels.conditions
    master_seed = cfg.experiment.project.master_seed + 200
    eval_dir = pilot_dir / "eval_wav"

    by_prompt: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for m in masters:
        by_prompt[m["prompt_id"]].append(m)

    trial_records: list[dict[str, Any]] = []
    for prompt_id, group in sorted(by_prompt.items()):
        tracker.heartbeat()
        # Load & normalize all masters in group first to determine max_len for common background offset
        norm_audios: dict[str, np.ndarray] = {}
        max_samples = 0
        for m in group:
            arr, sr = sf.read(m["wav_path"], dtype="float32")
            arr64 = resample_vhq(arr, sr, 16000)
            norm64 = normalize_lufs(arr64, sr=16000, target_lufs=-23.0, true_peak_limit_dbtp=-1.0)
            norm_audios[m["master_id"]] = norm64
            max_samples = max(max_samples, len(norm64))

        # Common background track + common offset valid for max_samples in this prompt group
        bg_hash = int(hashlib.sha256(f"{master_seed}:bg:{prompt_id}".encode()).hexdigest()[:16], 16)
        bg_idx = bg_hash % len(bg_tracks)
        bg_track = bg_tracks[bg_idx]
        max_offset_samples = max(0, len(bg_track.samples) - max_samples)
        off_hash = int(hashlib.sha256(f"{master_seed}:off:{prompt_id}".encode()).hexdigest()[:16], 16)
        offset_samples = off_hash % (max_offset_samples + 1) if max_offset_samples > 0 else 0
        common_offset_s = float(offset_samples / 16000.0)

        for cond_id, cspec in cond_specs.items():
            for m in group:
                trial_id = f"{m['master_id']}__{cond_id}"
                out_path = eval_dir / cond_id / f"{trial_id}.wav"
                if not out_path.exists():
                    audio_c = norm_audios[m["master_id"]]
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
                trial_records.append(
                    {
                        "trial_id": trial_id,
                        "master_id": m["master_id"],
                        "prompt_id": prompt_id,
                        "lang": m["lang"],
                        "source_kind": m["source_kind"],
                        "steps": m["steps"],
                        "condition_id": cond_id,
                        "wav_path": out_path,
                    }
                )
    dsp_elapsed_s = time.monotonic() - t_dsp0

    # --- 4-Detector Inference with OOM batch-halving ---
    det_timings: dict[str, float] = {}
    score_rows: list[dict[str, Any]] = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_peak_mib = 0

    with GpuMutex(paths.v2_gpu_lock):
        for det_id in DETECTOR_ORDER:
            tracker.heartbeat()
            t_d0 = time.monotonic()
            entry = cfg.detectors.detectors[det_id]
            det = build_detector(det_id, entry, paths.project_root)
            det.load(device)
            batch_size = DETECTOR_INIT_BATCH[det_id]

            # Process in batches with OOM halving
            idx = 0
            while idx < len(trial_records):
                chunk = trial_records[idx : idx + batch_size]
                crops_per_trial: list[np.ndarray] = []
                crop_counts: list[int] = []
                for tr in chunk:
                    arr, sr = sf.read(tr["wav_path"], dtype="float32")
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
                    score_rows.append(
                        {
                            "trial_id": tr["trial_id"],
                            "master_id": tr["master_id"],
                            "prompt_id": tr["prompt_id"],
                            "lang": tr["lang"],
                            "source_kind": tr["source_kind"],
                            "steps": tr["steps"],
                            "condition_id": tr["condition_id"],
                            "detector_id": det_id,
                            "raw_score": sc,
                        }
                    )
                idx += len(chunk)
            snap_d = measure_resources(paths.project_root)
            vram_peak_mib = max(vram_peak_mib, snap_d.vram_used_mib)
            det.unload()
            det_timings[det_id] = round(time.monotonic() - t_d0, 3)

    pq.write_table(pa.Table.from_pylist(score_rows), p14_dir / "pilot_scores.parquet")

    # --- Compute pilot statistics + 20% conservative projection for full D1+D2 ---
    synth_s = [v["elapsed_s"] for v in synth_timings.values()]
    synth_mean_s = float(np.mean(synth_s)) if synth_s else 0.0
    synth_p90_s = float(np.percentile(synth_s, 90)) if synth_s else 0.0
    asr_per_master_s = asr_elapsed_s / max(1, len(masters))
    dsp_per_trial_s = dsp_elapsed_s / max(1, len(trial_records))
    det_total_per_trial_s = sum(det_timings.values()) / max(1, len(trial_records))

    # Full D1+D2 Scenario B counts (including 5% duplicate synthesis realizations)
    n_prompts_full = int(pool["n_prompts"])
    n_synth_full = n_prompts_full * 3
    n_dup_synth = math.ceil(n_prompts_full * 0.05) * 3
    n_masters_full = n_prompts_full + n_synth_full + n_dup_synth
    n_trials_full = n_masters_full * 7

    proj_synth_h = (n_synth_full + n_dup_synth) * synth_mean_s / 3600.0
    proj_asr_h = n_masters_full * asr_per_master_s / 3600.0
    proj_dsp_h = n_trials_full * dsp_per_trial_s / 3600.0
    proj_det_h = n_trials_full * det_total_per_trial_s / 3600.0
    proj_total_h = proj_synth_h + proj_asr_h + proj_dsp_h + proj_det_h
    proj_with_margin_h = proj_total_h * 1.20

    pilot_summary = {
        "status": "COMPLETED",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "scenario": "B",
        "asr_backend": backend_label,
        "pilot_counts": {
            "speakers": len(pilot_spks),
            "prompts": len(pilot_prompts),
            "masters": len(masters),
            "trials": len(trial_records),
            "scores": len(score_rows),
        },
        "timings": {
            "synth_mean_s": round(synth_mean_s, 3),
            "synth_p90_s": round(synth_p90_s, 3),
            "asr_total_s": round(asr_elapsed_s, 3),
            "dsp_total_s": round(dsp_elapsed_s, 3),
            "detectors_total_s": det_timings,
            "vram_peak_mib": vram_peak_mib,
        },
        "wer_summary": {
            "bonafide_median_wer": round(float(np.median([r["wer"] for r in asr_rows if r["source_kind"] == "bonafide"])), 4),
            "designed_median_wer": round(float(np.median([r["wer"] for r in asr_rows if r["source_kind"] == "designed"])), 4),
        },
        "projection_full_d1_d2": {
            "n_speakers": pool["n_speakers"],
            "n_prompts": n_prompts_full,
            "n_masters_incl_5pct_rep": n_masters_full,
            "n_trials_incl_5pct_rep": n_trials_full,
            "est_synth_h": round(proj_synth_h, 2),
            "est_asr_h": round(proj_asr_h, 2),
            "est_dsp_h": round(proj_dsp_h, 2),
            "est_det_h": round(proj_det_h, 2),
            "est_total_h": round(proj_total_h, 2),
            "est_total_with_20pct_margin_h": round(proj_with_margin_h, 2),
            "phase2_budget_h": 174.0,
            "fits_phase2_budget": proj_with_margin_h <= 174.0,
        },
    }
    atomic_write_json(pilot_summary_path, pilot_summary)
    return pilot_summary


def run_p14_design_freeze(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    stage: str = "all",
    target_speakers_per_lang: int = DEFAULT_TARGET_SPEAKERS_PER_LANG,
    prompts_per_speaker: int = DEFAULT_PROMPTS_PER_SPEAKER,
) -> dict[str, Any]:
    """Execute P14 (curate -> pilot -> preregistration freeze) and emit Gate G14."""
    budget = get_budget_status(db, paths.project_root)
    if budget["active_hours"] >= 320.0:
        raise BudgetExceededError("Active budget >= 320 h: no new large experiments allowed.")

    cfg = load_configs(project_root=paths.project_root)
    git_commit = get_git_commit(paths.project_root)
    run_id = db.start_run(
        pipeline_id="P14",
        phase=2,
        cohort_id="D1",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=cfg.experiment.project.master_seed + 200,
        params={
            "stage": stage,
            "scenario": "B",
            "target_speakers_per_lang": target_speakers_per_lang,
            "prompts_per_speaker": prompts_per_speaker,
        },
    )
    anomalies: list[str] = []
    metrics: dict[str, Any] = {"scenario": "B", "stage_requested": stage}
    status: GateStatus = "PARTIAL"
    notes = ""

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P14") as tracker:
        # Stage 14A: MLS Curation
        pool = curate_mls_pool(
            db=db,
            paths=paths,
            target_speakers_per_lang=target_speakers_per_lang,
            prompts_per_speaker=prompts_per_speaker,
        )
        metrics["curation"] = {
            "n_speakers": pool["n_speakers"],
            "n_speakers_en": pool["n_speakers_en"],
            "n_speakers_it": pool["n_speakers_it"],
            "n_speakers_d1": pool["n_speakers_d1"],
            "n_speakers_d2": pool["n_speakers_d2"],
            "n_prompts": pool["n_prompts"],
            "isolation_passed": pool["isolation_passed"],
            "smd_balance": pool["smd_balance"],
        }

        if stage == "curate":
            status = "PARTIAL"
            notes = "Stage 14A (MLS EN+IT curation, isolation audit, SMD balance, V2 Phantom grid) completed. Run Stage 14B (D1 pilot) with VoiceStudio MCP next."
        else:
            pilot = run_d1_pilot(db=db, paths=paths, pool=pool, tracker=tracker)
            metrics["pilot"] = pilot
            if pilot.get("status") != "COMPLETED":
                status = "BLOCKED"
                notes = str(pilot.get("reason") or "Stage 14B pilot blocked.")
                anomalies.append(notes)
            else:
                # Stage 14C: Prospective Preregistration Freeze (requires D2 blinded)
                d0_p11_path = paths.v2_root / "p11" / "d0_p11_statistics.json"
                d0_summary = (
                    {"p11_report_sha256": sha256_file(d0_p11_path), "cohort": "D0"}
                    if d0_p11_path.exists()
                    else {"cohort": "D0", "note": "See G8-G13 reports"}
                )
                design_spec = {
                    "scenario": "B",
                    "cloning_authorized": False,
                    "h2_scope": "Delimited to historical usable D0 (Restricted); no new voice clones without EXPLICIT_CONSENT.",
                    "bonafide_sources": {"en": MLS_EN_DATASET, "it": MLS_IT_DATASET},
                    "common_duration_window_s": [COMMON_DUR_MIN_S, COMMON_DUR_MAX_S],
                    "n_speakers_total": pool["n_speakers"],
                    "n_speakers_d1": pool["n_speakers_d1"],
                    "n_speakers_d2": pool["n_speakers_d2"],
                    "prompts_per_speaker": pool["prompts_per_speaker"],
                    "diffusion_steps": list(PILOT_STEPS),
                    "duplicate_realization_fraction": 0.05,
                    "common_background_offset_per_prompt_group": True,
                    "smd_balance": pool["smd_balance"],
                    "pilot_projection": pilot["projection_full_d1_d2"],
                }
                p14_dir = paths.v2_root / "p14"
                json_p, md_p, proto_sha = write_preregistration_freeze(
                    db=db,
                    out_dir=p14_dir,
                    design_spec=design_spec,
                    d0_knowledge_summary=d0_summary,
                    git_commit=git_commit,
                )
                # Also copy protocol to docs/ so it can be committed & tagged as internal freeze
                docs_dir = paths.project_root / "docs"
                docs_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_text(docs_dir / "preregistration_protocol_v2.json", json_p.read_text(encoding="utf-8"))
                atomic_write_text(docs_dir / "preregistration_protocol_v2.md", md_p.read_text(encoding="utf-8"))
                metrics["preregistration"] = {
                    "protocol_sha256": proto_sha,
                    "json_path": str(json_p),
                    "md_path": str(md_p),
                    "docs_md_path": str(docs_dir / "preregistration_protocol_v2.md"),
                }
                status = "PASSED"
                notes = "P14 complete: MLS EN+IT curated & isolated, D1 Scenario B pilot benchmarked, prospective protocol frozen while D2 remains BLINDED."

    active_s = tracker.total_active_seconds
    report_json, report_md = db.record_gate(
        gate_id="G14",
        pipeline_id="P14",
        run_id=run_id,
        status=status,
        active_seconds=active_s,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes=notes,
    )
    db.finish_run(run_id, status=status, active_seconds=active_s, anomalies=anomalies, summary={"gate": "G14", "status": status})
    next_op = (
        "Start VoiceStudio MCP and run `tracespoof research run -p P14`"
        if status in ("PARTIAL", "BLOCKED")
        else "tracespoof research run -p P15"
    )
    db.set_control("checkpoint", {"last_pipeline": "P14", "last_status": status, "next_operation": next_op})
    return {
        "gate_id": "G14",
        "pipeline_id": "P14",
        "status": status,
        "report_json": str(report_json),
        "report_md": str(report_md),
        "anomalies": anomalies,
        "metrics": metrics,
    }
