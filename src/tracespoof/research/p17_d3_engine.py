"""Pipeline P17 (Gate G17): Second TTS generator validation cohort D3 (Supertonic 3 ONNX CPU).

Strict PLAN_V2.md §5 P17 rules:
- Uses Supertone/supertonic-3 ONNX CPU with official voice presets (F1..F5, M1..M5).
- Deterministic selection of 320 D2 prompts (160 EN, 160 IT) BEFORE examining scores.
- Uniform style assignment matching speaker gender, official fixed config (steps=8, speed=1.05).
- Two independent stochastic realizations per prompt -> 640 synthetic masters, 4,480 synthetic trials,
  17,920 new detector scores paired with matching D2 bonafide trials.
- Evaluates with D1-frozen calibration ONLY (zero retraining or recalibration on D3).
"""

from __future__ import annotations

import collections
import gc
import hashlib
import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from rich.console import Console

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
    derive_id,
    sha256_file,
)
from tracespoof.research.metrics_v2 import evaluate_metrics_v2
from tracespoof.research.p9_quality import (
    _load_whisper_model,
    compute_wer_cer,
    measure_acoustic_qc,
    normalize_text,
)
from tracespoof.research.p14_design_freeze import (
    DETECTOR_INIT_BATCH,
    DETECTOR_ORDER,
    _load_background_tracks,
    _slice_bg_segment,
)
from tracespoof.research.p16_confirm import CONDITIONS_ORDER
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import (
    check_permission,
    default_phase3_permissions,
    seed_permissions,
)

console = Console()

SUPERTONIC_STYLES_F = ["F1", "F2", "F3", "F4", "F5"]
SUPERTONIC_STYLES_M = ["M1", "M2", "M3", "M4", "M5"]
SUPERTONIC_TOTAL_STEPS = 8
SUPERTONIC_SPEED = 1.05
SUPERTONIC_SILENCE_S = 0.3
D3_PROMPTS_PER_LANG = 160
D3_REALIZATIONS = 2


def select_d3_prompts(pool: dict[str, Any], master_seed: int, per_lang: int = D3_PROMPTS_PER_LANG) -> list[dict[str, Any]]:
    """Deterministically select 320 D2 prompts (160 EN, 160 IT) stratified across all D2 speakers.

    Purely hash-driven from `master_seed`; never inspects any detector score.
    """
    d2_prompts = [p for p in pool["prompts"] if p["cohort_id"] == "D2"]
    selected: list[dict[str, Any]] = []
    for lang in ("en", "it"):
        by_spk: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for p in d2_prompts:
            if p["lang"] == lang:
                by_spk[p["local_speaker_id"]].append(p)
        spks = sorted(
            by_spk.keys(),
            key=lambda s: hashlib.sha256(f"{master_seed}:d3spk:{lang}:{s}".encode()).hexdigest(),
        )
        n_spks = len(spks)
        if n_spks == 0:
            continue
        base_k = per_lang // n_spks
        rem = per_lang % n_spks
        lang_sel: list[dict[str, Any]] = []
        for si, spk in enumerate(spks):
            k = base_k + (1 if si < rem else 0)
            ranked = sorted(
                by_spk[spk],
                key=lambda x: hashlib.sha256(f"{master_seed}:d3prm:{x['prompt_id']}".encode()).hexdigest(),
            )
            lang_sel.extend(ranked[:k])
        # Assign official voice styles uniformly matching speaker gender
        f_idx = 0
        m_idx = 0
        for p in sorted(lang_sel, key=lambda x: x["prompt_id"]):
            g = str(p.get("gender", "M")).upper()
            if g.startswith("F"):
                style = SUPERTONIC_STYLES_F[f_idx % len(SUPERTONIC_STYLES_F)]
                f_idx += 1
            else:
                style = SUPERTONIC_STYLES_M[m_idx % len(SUPERTONIC_STYLES_M)]
                m_idx += 1
            entry = dict(p)
            entry["d3_style"] = style
            selected.append(entry)
    return selected


def _load_d1_calibration(db: ResearchDB) -> dict[str, dict[str, Any]]:
    """Load frozen D1 calibration parameters persisted by P16."""
    rows = db.conn.execute(
        """
        SELECT detector_id, params_json
        FROM calibration_runs
        WHERE dev_cohort_id = 'D1' AND eval_cohort_id = 'D2'
        ORDER BY created_at DESC
        """
    ).fetchall()
    cal: dict[str, dict[str, Any]] = {}
    for det_id, pjson in rows:
        if det_id not in cal:
            cal[det_id] = json.loads(pjson)
    if set(cal.keys()) != set(DETECTOR_ORDER):
        raise RuntimeError(f"Incomplete D1 calibration in research.duckdb: found {sorted(cal.keys())}")
    return cal


def run_p17_d3_engine(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    per_lang: int = D3_PROMPTS_PER_LANG,
    n_realizations: int = D3_REALIZATIONS,
) -> dict[str, Any]:
    """Execute Pipeline P17 (Gate G17): Supertonic 3 ONNX CPU D3 cohort."""
    for gid in ("G14", "G15", "G16"):
        db.require_gate(gid)
    seed_permissions(db, default_phase3_permissions())
    for rt in ("generation", "analysis", "transformation"):
        check_permission(db, "cohort:D3:supertonic3", rt)

    cfg = load_configs(paths.project_root)
    master_seed = cfg.experiment.project.master_seed
    pool_path = paths.v2_root / "p14" / "curated_pool.json"
    d2_scores_path = paths.v2_root / "p15" / "v2_scores.parquet"
    if not pool_path.exists() or not d2_scores_path.exists():
        raise FileNotFoundError("Missing P14 curated_pool.json or P15 v2_scores.parquet")

    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    d1_cal = _load_d1_calibration(db)
    selected_prompts = select_d3_prompts(pool, master_seed=master_seed, per_lang=per_lang)

    p17_dir = paths.v2_root / "p17"
    p17_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(p17_dir / "d3_selected_prompts.json", {"prompts": selected_prompts, "n_realizations": n_realizations})

    run_id = db.start_run(
        pipeline_id="P17",
        phase=3,
        cohort_id="D3",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=master_seed + 400,
        params={
            "engine": "supertonic-3",
            "n_prompts": len(selected_prompts),
            "n_realizations": n_realizations,
            "total_steps": SUPERTONIC_TOTAL_STEPS,
            "speed": SUPERTONIC_SPEED,
        },
    )

    anomalies: list[str] = []
    metrics: dict[str, Any] = {
        "engine_id": "supertonic-3",
        "engine_license": "BigScience-OpenRAIL-M",
        "n_prompts": len(selected_prompts),
        "n_realizations": n_realizations,
        "masters_planned": len(selected_prompts) * n_realizations,
    }
    status: GateStatus = "PASSED"
    notes = ""

    try:
        budget = get_budget_status(db, paths.project_root)
        if budget["active_hours"] >= 320.0:
            raise BudgetExceededError("Active budget >= 320 h: cannot run P17.")
        check_preflight_guards(db, paths.project_root)
    except BudgetExceededError as exc:
        db.finish_run(run_id, status="BLOCKED", active_seconds=0.0, anomalies=[str(exc)])
        raise

    # Build master plan (640 synthetic masters)
    masters: list[dict[str, Any]] = []
    for p in selected_prompts:
        for r_idx in range(n_realizations):
            mid = f"D3__{p['prompt_id']}__s3_{p['d3_style']}__r{r_idx}"
            wpath = p17_dir / "master_wav" / "D3" / f"r{r_idx}" / f"{mid}.wav"
            masters.append(
                {
                    "master_id": mid,
                    "cohort_id": "D3",
                    "prompt_id": p["prompt_id"],
                    "participant_id": p["participant_id"],
                    "local_speaker_id": p["local_speaker_id"],
                    "lang": p["lang"],
                    "gender": p["gender"],
                    "transcript": p["transcript"],
                    "style": p["d3_style"],
                    "realization_idx": r_idx,
                    "source_kind": "supertonic3",
                    "wav_path": wpath,
                }
            )

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P17") as tracker:
        # --- Stage 17.1: Supertonic 3 ONNX CPU Synthesis ---
        missing_synth = [m for m in masters if not m["wav_path"].exists()]
        if missing_synth:
            from supertonic import TTS

            console.print(f"[cyan]P17.1: Synthesizing {len(missing_synth)}/{len(masters)} Supertonic-3 ONNX CPU WAVs...[/cyan]")
            tts = TTS(model="supertonic-3", auto_download=True)
            style_objs = {sname: tts.get_voice_style(sname) for sname in tts.voice_style_names}
            sr_native = int(tts.sample_rate)

            for idx_s, m in enumerate(missing_synth, start=1):
                tracker.heartbeat()
                t0 = time.monotonic()
                wav_arr, _dur = tts.synthesize(
                    m["transcript"],
                    voice_style=style_objs[m["style"]],
                    total_steps=SUPERTONIC_TOTAL_STEPS,
                    speed=SUPERTONIC_SPEED,
                    silence_duration=SUPERTONIC_SILENCE_S,
                    lang=m["lang"],
                )
                dt = time.monotonic() - t0
                arr = np.asarray(wav_arr, dtype=np.float32).squeeze()
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                arr_16k = resample_vhq(arr, sr_native, 16000)
                wav_bytes = encode_wav_bytes_pcm16(arr_16k, sr=16000)
                write_bytes_atomic(m["wav_path"], wav_bytes)
                out_sha = sha256_file(m["wav_path"])
                info = sf.info(m["wav_path"])
                gen_id = derive_id(
                    cohort="D3",
                    source_hash=m["master_id"],
                    params={"engine": "supertonic-3", "style": m["style"], "r": m["realization_idx"]},
                    version="v2",
                    prefix="gen",
                )
                db.conn.execute(
                    """
                    INSERT OR REPLACE INTO generation_runs
                        (gen_id, run_id, cohort_id, participant_id, prompt_id, engine_id,
                         engine_revision, source_kind, diffusion_steps, seed, realization_idx,
                         output_path, output_sha256, duration_s, generation_time_s, status, params_json)
                    VALUES (?, ?, 'D3', ?, ?, 'supertonic-3', 'onnx_cpu_v1.3.1', 'designed', ?, NULL, ?, ?, ?, ?, ?, 'VALIDATED', ?)
                    """,
                    [
                        gen_id,
                        run_id,
                        m["participant_id"],
                        m["prompt_id"],
                        SUPERTONIC_TOTAL_STEPS,
                        m["realization_idx"],
                        str(m["wav_path"].relative_to(paths.project_root)).replace("\\", "/"),
                        out_sha,
                        float(info.duration),
                        round(dt, 3),
                        json.dumps({"style": m["style"], "speed": SUPERTONIC_SPEED}),
                    ],
                )
                if idx_s % 50 == 0 or idx_s == len(missing_synth):
                    console.print(f"  P17.1 synth {idx_s}/{len(missing_synth)} (last {dt:.2f}s)")
            del tts
            gc.collect()

        # --- Stage 17.2: ASR + Acoustic QC ---
        done_qc = {
            r[0]
            for r in db.conn.execute(
                "SELECT master_id FROM audio_quality WHERE cohort_id = 'D3' AND asr_model IS NOT NULL"
            ).fetchall()
        }
        pending_qc = [m for m in masters if m["master_id"] not in done_qc]
        if pending_qc:
            console.print(f"[cyan]P17.2: Running ASR + Acoustic QC on {len(pending_qc)} D3 masters...[/cyan]")
            with GpuMutex(paths.v2_gpu_lock):
                model, asr_label, _ = _load_whisper_model("auto")
                for idx_q, m in enumerate(pending_qc, start=1):
                    tracker.heartbeat()
                    qc, arr = measure_acoustic_qc(m["wav_path"])
                    segs, _ = model.transcribe(arr, language=m["lang"], beam_size=1, vad_filter=False)
                    hyp = " ".join(s.text.strip() for s in segs).strip()
                    ref_norm = normalize_text(m["transcript"], lang=m["lang"])
                    hyp_norm = normalize_text(hyp, lang=m["lang"])
                    wer_d = compute_wer_cer(ref_norm, hyp_norm)
                    wsha = sha256_file(m["wav_path"])
                    qc_id = derive_id(
                        cohort="D3",
                        source_hash=m["master_id"],
                        params={"asr": asr_label},
                        version="v2",
                        prefix="qc",
                    )
                    rel_wav = str(m["wav_path"].relative_to(paths.project_root)).replace("\\", "/")
                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO audio_quality
                            (qc_id, run_id, cohort_id, master_id, wav_path, wav_sha256,
                             lang, source_kind, reference_text, asr_model,
                             asr_transcript_raw, asr_transcript_norm, reference_text_norm,
                             asr_detected_lang, wer, cer, wer_band,
                             substitutions, insertions, deletions, ref_words,
                             duration_s, rms_dbfs, loudness_lufs, peak_dbfs,
                             clipping_samples, clipping_ratio, speech_activity_ratio)
                        VALUES (?, ?, 'D3', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            qc_id,
                            run_id,
                            m["master_id"],
                            rel_wav,
                            wsha,
                            m["lang"],
                            "supertonic3",
                            m["transcript"],
                            asr_label,
                            hyp,
                            hyp_norm,
                            ref_norm,
                            m["lang"],
                            float(wer_d["wer"]),
                            float(wer_d["cer"]),
                            str(wer_d["wer_band"]),
                            int(wer_d["substitutions"]),
                            int(wer_d["insertions"]),
                            int(wer_d["deletions"]),
                            int(wer_d["ref_words"]),
                            float(qc["duration_s"]),
                            float(qc["rms_dbfs"]),
                            float(qc["loudness_lufs"]),
                            float(qc["peak_dbfs"]),
                            int(qc.get("clipping_samples", 0)),
                            float(qc["clipping_ratio"]),
                            float(qc["speech_activity_ratio"]),
                        ],
                    )
                    if idx_q % 100 == 0 or idx_q == len(pending_qc):
                        console.print(f"  P17.2 ASR/QC {idx_q}/{len(pending_qc)}")
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        qc_df = db.conn.execute("SELECT * FROM audio_quality WHERE cohort_id = 'D3' ORDER BY master_id").fetchdf()
        pq.write_table(pa.Table.from_pandas(qc_df, preserve_index=False), p17_dir / "d3_audio_quality.parquet")
        metrics["qc_masters_completed"] = len(qc_df)
        metrics["median_wer_d3"] = round(float(qc_df["wer"].median()), 4) if len(qc_df) else None
        metrics["median_wer_en"] = round(float(qc_df[qc_df["lang"] == "en"]["wer"].median()), 4) if len(qc_df) else None
        metrics["median_wer_it"] = round(float(qc_df[qc_df["lang"] == "it"]["wer"].median()), 4) if len(qc_df) else None

        # --- Stage 17.3: Symmetric 7-Condition DSP (aligned bg_track & common offset per prompt) ---
        bg_tracks = _load_background_tracks(paths, target_sr=16000)
        cond_specs = cfg.experiment.dsp_channels.conditions
        eval_dir = p17_dir / "eval_wav"
        by_prompt: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for m in masters:
            by_prompt[m["prompt_id"]].append(m)

        trials_meta: list[dict[str, Any]] = []
        console.print(f"[cyan]P17.3: Applying 7 symmetric conditions across {len(by_prompt)} D3 prompt groups...[/cyan]")
        for idx_p, (prompt_id, group) in enumerate(sorted(by_prompt.items()), start=1):
            tracker.heartbeat()
            bg_hash = int(hashlib.sha256(f"{master_seed}:bg:{prompt_id}".encode()).hexdigest()[:16], 16)
            bg_track = bg_tracks[bg_hash % len(bg_tracks)]
            all_exist = all(
                (eval_dir / cond_id / f"{m['master_id']}__{cond_id}.wav").exists()
                for cond_id in cond_specs
                for m in group
            )
            norm_audios: dict[str, np.ndarray] = {}
            offset_samples = 0
            common_offset_s = 0.0
            if not all_exist:
                max_samples = 0
                for m in group:
                    arr, sr = sf.read(m["wav_path"], dtype="float32")
                    arr64 = resample_vhq(arr, sr, 16000)
                    norm64 = normalize_lufs(arr64, sr=16000, target_lufs=-23.0, true_peak_limit_dbtp=-1.0)
                    norm_audios[m["master_id"]] = norm64
                    max_samples = max(max_samples, len(norm64))
                max_off = max(0, len(bg_track.samples) - max_samples)
                off_hash = int(hashlib.sha256(f"{master_seed}:off:{prompt_id}".encode()).hexdigest()[:16], 16)
                offset_samples = off_hash % (max_off + 1) if max_off > 0 else 0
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
                    trials_meta.append(
                        {
                            "trial_id": trial_id,
                            "master_id": m["master_id"],
                            "cohort_id": "D3",
                            "prompt_id": prompt_id,
                            "participant_id": m["participant_id"],
                            "local_speaker_id": m["local_speaker_id"],
                            "lang": m["lang"],
                            "gender": m["gender"],
                            "style": m["style"],
                            "source_kind": "supertonic3",
                            "label": "spoof",
                            "realization_idx": m["realization_idx"],
                            "condition_id": cond_id,
                            "bg_track_id": bg_track.track_id if cspec.bg_snr_db is not None else "",
                            "wav_path": str(out_path),
                        }
                    )
            if idx_p % 80 == 0 or idx_p == len(by_prompt):
                console.print(f"  P17.3 DSP {idx_p}/{len(by_prompt)} prompt groups")

        pq.write_table(pa.Table.from_pylist(trials_meta), p17_dir / "d3_trials.parquet")
        metrics["trials_generated"] = len(trials_meta)

        # --- Stage 17.4: 4-Detector Inference (single GPU mutex, OOM halving) ---
        device = "cuda" if torch.cuda.is_available() else "cpu"
        all_det_tables: list[pa.Table] = []
        with GpuMutex(paths.v2_gpu_lock):
            for det_id in DETECTOR_ORDER:
                det_pq = p17_dir / f"scores_{det_id}.parquet"
                if det_pq.exists():
                    tbl = pq.read_table(det_pq)
                    if tbl.num_rows == len(trials_meta):
                        console.print(f"[green]P17.4: Reusing completed {det_id} D3 scores ({tbl.num_rows} rows).[/green]")
                        all_det_tables.append(tbl)
                        continue

                console.print(f"[cyan]P17.4: Scoring {len(trials_meta)} D3 trials with {det_id}...[/cyan]")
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
                            anomalies.append(f"Non-finite D3 score for {det_id} on {tr['trial_id']}")
                        det_rows.append(
                            {
                                "trial_id": tr["trial_id"],
                                "master_id": tr["master_id"],
                                "cohort_id": "D3",
                                "prompt_id": tr["prompt_id"],
                                "local_speaker_id": tr["local_speaker_id"],
                                "lang": tr["lang"],
                                "gender": tr["gender"],
                                "style": tr["style"],
                                "source_kind": "supertonic3",
                                "label": "spoof",
                                "realization_idx": tr["realization_idx"],
                                "condition_id": tr["condition_id"],
                                "detector_id": det_id,
                                "llr_score": sc,
                            }
                        )
                    idx += len(chunk)
                    if idx % 1500 < len(chunk) or idx == len(trials_meta):
                        console.print(f"  {det_id}: {idx}/{len(trials_meta)}")
                det.unload()
                tbl = pa.Table.from_pylist(det_rows)
                pq.write_table(tbl, det_pq)
                all_det_tables.append(tbl)

        combined_d3 = pa.concat_tables(all_det_tables)
        pq.write_table(combined_d3, p17_dir / "d3_scores.parquet")
        metrics["scores_generated"] = combined_d3.num_rows

        # --- Stage 17.5: Evaluate D3 vs paired D2 bonafide using D1-frozen calibration ONLY ---
        df_d3 = combined_d3.to_pandas()
        df_v2 = pd.read_parquet(d2_scores_path)
        sel_pids = {p["prompt_id"] for p in selected_prompts}
        df_bon = df_v2[
            (df_v2["cohort_id"] == "D2")
            & (df_v2["label"] == "bonafide")
            & (df_v2["prompt_id"].isin(sel_pids))
        ].copy()

        d3_cell_metrics: dict[str, dict[str, Any]] = {}
        d3_lang_metrics: dict[str, dict[str, dict[str, Any]]] = {"en": {}, "it": {}}

        for cond_id in CONDITIONS_ORDER:
            d3_cell_metrics[cond_id] = {}
            for det_id in DETECTOR_ORDER:
                cinfo = d1_cal[det_id]
                sign = float(cinfo["polarity_sign"])
                bon_sub = df_bon[(df_bon["condition_id"] == cond_id) & (df_bon["detector_id"] == det_id)]
                spf_sub = df_d3[(df_d3["condition_id"] == cond_id) & (df_d3["detector_id"] == det_id)]
                bon_s = bon_sub["llr_score"].to_numpy(dtype=np.float64) * sign
                spf_s = spf_sub["llr_score"].to_numpy(dtype=np.float64) * sign
                m_raw = evaluate_metrics_v2(bon_s, spf_s)
                bon_llr = float(cinfo["multichannel_platt_a"]) * bon_s + float(cinfo["multichannel_platt_b"])
                spf_llr = float(cinfo["multichannel_platt_a"]) * spf_s + float(cinfo["multichannel_platt_b"])
                m_cal = evaluate_metrics_v2(bon_llr, spf_llr, fixed_threshold=0.0)
                m_locked = evaluate_metrics_v2(bon_s, spf_s, fixed_threshold=float(cinfo["tau_clean_opt_raw"]))
                d3_cell_metrics[cond_id][det_id] = {
                    "eer_pct": round(m_raw.rocch_eer_pct, 3),
                    "min_dcf": round(m_raw.min_dcf, 4),
                    "roc_auc": round(m_raw.roc_auc, 4),
                    "act_dcf_clean_locked_d1": round(m_locked.act_dcf, 4),
                    "act_dcf_multichannel_d1": round(m_cal.act_dcf, 4),
                    "cllr_bits_d1_cal": round(m_cal.cllr_raw_bits, 4),
                    "min_cllr_bits": round(m_cal.min_cllr_bits, 4),
                }
                if cond_id in ("C0_clean_wav", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32"):
                    for lang in ("en", "it"):
                        d3_lang_metrics[lang].setdefault(cond_id, {})
                        bl = bon_sub[bon_sub["lang"] == lang]["llr_score"].to_numpy(dtype=np.float64) * sign
                        sl = spf_sub[spf_sub["lang"] == lang]["llr_score"].to_numpy(dtype=np.float64) * sign
                        ml = evaluate_metrics_v2(bl, sl)
                        d3_lang_metrics[lang][cond_id][det_id] = {
                            "eer_pct": round(ml.rocch_eer_pct, 3),
                            "min_dcf": round(ml.min_dcf, 4),
                        }

        # Stochastic repeatability (r0 vs r1)
        rep_summary: dict[str, Any] = {}
        if n_realizations >= 2:
            r0 = df_d3[df_d3["realization_idx"] == 0]
            r1 = df_d3[df_d3["realization_idx"] == 1]
            mrg = r0.merge(r1, on=["prompt_id", "condition_id", "detector_id"], suffixes=("_r0", "_r1"))
            diffs = np.abs(mrg["llr_score_r0"].to_numpy() - mrg["llr_score_r1"].to_numpy())
            rep_summary = {
                "n_paired_scores": len(diffs),
                "median_abs_score_diff": round(float(np.median(diffs)), 4) if len(diffs) else None,
                "p90_abs_score_diff": round(float(np.percentile(diffs, 90)), 4) if len(diffs) else None,
            }

        # Equal-weight D1-frozen fusion on D3 C4b
        bon_fus_map: dict[str, float] = collections.defaultdict(float)
        spf_fus_map: dict[tuple[str, int], float] = collections.defaultdict(float)
        for det_id in DETECTOR_ORDER:
            cinfo = d1_cal[det_id]
            sign = float(cinfo["polarity_sign"])
            a = float(cinfo["multichannel_platt_a"])
            b = float(cinfo["multichannel_platt_b"])
            bsub = df_bon[(df_bon["condition_id"] == "C4b_wild05_opus32") & (df_bon["detector_id"] == det_id)]
            ssub = df_d3[(df_d3["condition_id"] == "C4b_wild05_opus32") & (df_d3["detector_id"] == det_id)]
            for row in bsub.itertuples():
                bon_fus_map[row.prompt_id] += (a * (row.llr_score * sign) + b) / len(DETECTOR_ORDER)
            for row in ssub.itertuples():
                spf_fus_map[(row.prompt_id, int(row.realization_idx))] += (a * (row.llr_score * sign) + b) / len(DETECTOR_ORDER)
        m_fus = evaluate_metrics_v2(
            np.array(list(bon_fus_map.values()), dtype=np.float64),
            np.array(list(spf_fus_map.values()), dtype=np.float64),
            fixed_threshold=0.0,
        )
        fusion_d3 = {
            "d3_c4b_fusion_eer_pct": round(m_fus.rocch_eer_pct, 3),
            "d3_c4b_fusion_min_dcf": round(m_fus.min_dcf, 4),
            "d3_c4b_fusion_act_dcf": round(m_fus.act_dcf, 4),
        }

        summary = {
            "cohort_id": "D3",
            "engine_id": "supertonic-3",
            "engine_config": {
                "total_steps": SUPERTONIC_TOTAL_STEPS,
                "speed": SUPERTONIC_SPEED,
                "silence_duration": SUPERTONIC_SILENCE_S,
                "styles": SUPERTONIC_STYLES_F + SUPERTONIC_STYLES_M,
            },
            "n_prompts": len(selected_prompts),
            "n_realizations": n_realizations,
            "n_synthetic_masters": len(masters),
            "n_synthetic_trials": len(trials_meta),
            "n_synthetic_scores": int(combined_d3.num_rows),
            "d3_cell_metrics": d3_cell_metrics,
            "d3_lang_metrics": d3_lang_metrics,
            "repeatability_r0_vs_r1": rep_summary,
            "rq9_fusion_d1_frozen_c4b": fusion_d3,
            "note": "Evaluated with D1-frozen calibration ONLY (zero retraining/recalibration on D3). Supertonic-3 steps (8) are NOT equated to OmniVoice diffusion steps.",
        }
        summary_path = p17_dir / "d3_p17_summary.json"
        atomic_write_json(summary_path, summary)
        metrics["summary_json"] = str(summary_path)
        metrics["repeatability_r0_vs_r1"] = rep_summary
        metrics["rq9_fusion_d1_frozen_c4b"] = fusion_d3

        status = "PASSED" if not anomalies else "FAILED"
        notes = (
            f"P17 complete: Supertonic-3 ONNX CPU D3 cohort ({len(masters)} masters, {len(trials_meta)} trials, "
            f"{combined_d3.num_rows} scores) evaluated against paired D2 bonafide using D1-frozen calibration."
            if status == "PASSED"
            else f"P17 completed with {len(anomalies)} anomalies."
        )

    active_s = tracker.total_active_seconds
    report_json, report_md = db.record_gate(
        gate_id="G17",
        pipeline_id="P17",
        run_id=run_id,
        status=status,
        active_seconds=active_s,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes=notes,
    )
    db.finish_run(run_id, status=status, active_seconds=active_s, anomalies=anomalies, summary={"gate": "G17", "status": status})
    next_op = "tracespoof research run -p P18" if status == "PASSED" else "Resolve P17 issues"
    db.set_control("checkpoint", {"last_pipeline": "P17", "last_status": status, "next_operation": next_op})
    return {
        "gate_id": "G17",
        "pipeline_id": "P17",
        "status": status,
        "report_json": str(report_json),
        "report_md": str(report_md),
        "anomalies": anomalies,
        "metrics": metrics,
    }
