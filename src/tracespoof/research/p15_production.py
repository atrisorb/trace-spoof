"""Pipeline P15 (Gate G15): Scenario B D1+D2 production, symmetric DSP/QC, 4-detector inference & forensics.

Strict PLAN_V2.md §4 execution order:
1. Verify G14 PASSED, D2 still BLINDED, granular rights, budget & disk guards.
2. Synthesize authorized Phantom Speakers (8/16/32 steps + 5% duplicate realizations) via VoiceStudio MCP.
3. Verify GPU VRAM released (VoiceStudio closed), then run faster-whisper small ASR + acoustic QC.
4. Apply 7 symmetric channel conditions (C0..C4b) with COMMON background offset per prompt group.
5. Run 4 anti-spoofing detectors (single GPU mutex, OOM batch-halving) + ECAPA embeddings.
6. Verify 100% completeness without exposing D2 comparisons; emit Gate G15 (PASSED).
"""

from __future__ import annotations

import collections
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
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
from tracespoof.mcp_client import VoiceStudioMCPClient, VoiceStudioMCPError
from tracespoof.research.budget import (
    BudgetExceededError,
    BudgetTracker,
    GpuMutex,
    check_preflight_guards,
    get_budget_status,
    measure_resources,
)
from tracespoof.research.db import (
    GateStatus,
    ResearchDB,
    atomic_write_json,
    derive_id,
    sha256_file,
)
from tracespoof.research.p9_quality import (
    _load_whisper_model,
    compute_wer_cer,
    measure_acoustic_qc,
    normalize_text,
)
from tracespoof.research.p14_design_freeze import (
    DETECTOR_INIT_BATCH,
    DETECTOR_ORDER,
    PILOT_STEPS,
    _load_background_tracks,
    _slice_bg_segment,
)
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import check_permission

console = Console()

DUPLICATE_REALIZATION_FRACTION = 0.05


def _select_duplicate_prompt_ids(prompts: list[dict[str, Any]], master_seed: int) -> set[str]:
    """Deterministically pick 5% of prompts stratified by (cohort_id, lang) for stochastic repeatability."""
    by_stratum: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for prm in prompts:
        by_stratum[(prm["cohort_id"], prm["lang"])].append(prm["prompt_id"])
    selected: set[str] = set()
    for (_cid, _lang), pids in sorted(by_stratum.items()):
        k = max(1, math.ceil(len(pids) * DUPLICATE_REALIZATION_FRACTION))
        ranked = sorted(
            pids,
            key=lambda p: hashlib.sha256(f"{master_seed}:dup:{p}".encode()).hexdigest(),
        )
        selected.update(ranked[:k])
    return selected


def _build_master_plan(pool: dict[str, Any], paths: ResearchPaths, master_seed: int) -> list[dict[str, Any]]:
    """Build deterministic Scenario B master list: bonafide + Phantom (8/16/32) + 5% duplicate realizations."""
    p15_dir = paths.v2_root / "p15"
    dup_pids = _select_duplicate_prompt_ids(pool["prompts"], master_seed)
    phantom_by_key = {p["phantom_key"]: p for p in pool["phantoms"]}

    masters: list[dict[str, Any]] = []
    for prm in pool["prompts"]:
        cid = prm["cohort_id"]
        pid = prm["prompt_id"]
        pkey = prm["phantom_key"]
        pinfo = phantom_by_key[pkey]

        # 1. Bonafide master (already curated in P14)
        masters.append(
            {
                "master_id": prm["master_id"],
                "cohort_id": cid,
                "prompt_id": pid,
                "participant_id": prm["participant_id"],
                "local_speaker_id": prm["local_speaker_id"],
                "lang": prm["lang"],
                "gender": prm["gender"],
                "source_kind": "bonafide",
                "steps": 0,
                "realization_idx": 0,
                "phantom_key": pkey,
                "phantom_participant_id": prm["phantom_participant_id"],
                "phantom_desc": pinfo["description"],
                "transcript": prm["transcript"],
                "wav_path": paths.project_root / prm["wav_rel_path"],
            }
        )

        # 2. Authorized Phantom realizations (realization_idx=0, plus 1 for 5% duplicate prompts)
        n_real = 2 if pid in dup_pids else 1
        for r_idx in range(n_real):
            r_suffix = "" if r_idx == 0 else f"_R{r_idx}"
            for steps in PILOT_STEPS:
                mid = f"DSN_S{steps:02d}_{pid}{r_suffix}"
                wav_path = p15_dir / "master_wav" / cid / f"steps_{steps:02d}" / f"{mid}.wav"
                masters.append(
                    {
                        "master_id": mid,
                        "cohort_id": cid,
                        "prompt_id": pid,
                        "participant_id": prm["phantom_participant_id"],
                        "local_speaker_id": prm["local_speaker_id"],
                        "lang": prm["lang"],
                        "gender": prm["gender"],
                        "source_kind": "designed",
                        "steps": steps,
                        "realization_idx": r_idx,
                        "phantom_key": pkey,
                        "phantom_participant_id": prm["phantom_participant_id"],
                        "phantom_desc": pinfo["description"],
                        "transcript": prm["transcript"],
                        "wav_path": wav_path,
                    }
                )
    return masters


def run_p15_production(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    stage: str = "all",
) -> dict[str, Any]:
    """Execute P15 (Scenario B D1+D2 production) with strict rights, blinding, budget & VRAM guards."""
    db.require_gate("G14")
    if not db.is_d2_blinded():
        raise RuntimeError("P15 invariant violated: D2 must remain BLINDED throughout production until G15 passes!")

    # Verify granular Scenario B rights before any work
    for cid in ("D1", "D2"):
        check_permission(db, f"cohort:{cid}:phantom_v2", "generation")
        check_permission(db, f"cohort:{cid}:phantom_v2", "transformation")
        check_permission(db, f"cohort:{cid}:mls_en", "transformation")
        check_permission(db, f"cohort:{cid}:mls_it", "transformation")

    budget = get_budget_status(db, paths.project_root)
    if budget["active_hours"] >= 320.0:
        raise BudgetExceededError("Active budget >= 320 h: cannot run large P15 production.")
    check_preflight_guards(db, paths.project_root)

    pool_path = paths.v2_root / "p14" / "curated_pool.json"
    if not pool_path.exists():
        raise RuntimeError(f"Missing P14 curated pool: {pool_path}")
    pool = json.loads(pool_path.read_text(encoding="utf-8"))

    cfg = load_configs(project_root=paths.project_root)
    master_seed = cfg.experiment.project.master_seed + 200
    run_id = db.start_run(
        pipeline_id="P15",
        phase=2,
        cohort_id="D1_D2",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=master_seed,
        params={"scenario": "B", "stage": stage},
    )

    p15_dir = paths.v2_root / "p15"
    p15_dir.mkdir(parents=True, exist_ok=True)
    masters = _build_master_plan(pool, paths, master_seed)
    synth_masters = [m for m in masters if m["source_kind"] == "designed"]

    anomalies: list[str] = []
    metrics: dict[str, Any] = {
        "scenario": "B",
        "d2_blinded": True,
        "masters_planned_total": len(masters),
        "masters_planned_bonafide": sum(1 for m in masters if m["source_kind"] == "bonafide"),
        "masters_planned_designed_primary": sum(
            1 for m in synth_masters if m["realization_idx"] == 0
        ),
        "masters_planned_designed_duplicate_5pct": sum(
            1 for m in synth_masters if m["realization_idx"] > 0
        ),
    }
    status: GateStatus = "PARTIAL"
    notes = ""

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P15") as tracker:
        # --- Sub-stage 15.1: Authorized Phantom Synthesis ---
        # Reuse any identical pilot WAVs from P14 to avoid redundant compute
        pilot_wav_root = paths.v2_root / "p14" / "pilot" / "master_wav"
        for m in synth_masters:
            if not m["wav_path"].exists() and m["realization_idx"] == 0:
                candidate = pilot_wav_root / f"steps_{m['steps']:02d}" / f"{m['master_id']}.wav"
                if candidate.exists():
                    write_bytes_atomic(m["wav_path"], candidate.read_bytes())

        missing_synth = [m for m in synth_masters if not m["wav_path"].exists()]
        if missing_synth and stage in ("all", "synth"):
            profiles_cache_path = p15_dir / "v2_profiles.json"
            profiles_cache: dict[str, str] = {}
            p14_prof = paths.v2_root / "p14" / "pilot" / "pilot_profiles.json"
            if p14_prof.exists():
                profiles_cache.update(json.loads(p14_prof.read_text(encoding="utf-8")))
            if profiles_cache_path.exists():
                profiles_cache.update(json.loads(profiles_cache_path.read_text(encoding="utf-8")))

            mcp_url = cfg.experiment.voicestudio.mcp_url
            try:
                with VoiceStudioMCPClient(
                    mcp_url=mcp_url,
                    client_id=cfg.experiment.voicestudio.client_id_header,
                    timeout_s=float(cfg.experiment.voicestudio.request_timeout_s),
                ) as mcp:
                    mcp.health_check()
                    for pinfo in pool["phantoms"]:
                        pkey = pinfo["phantom_key"]
                        if pkey not in profiles_cache:
                            res = mcp.design_voice(
                                name=pkey,
                                description=pinfo["description"],
                                lang=pinfo["lang"],
                            )
                            vpid = str(res.get("profile_id") or res.get("id") or res.get("voice_id") or "")
                            if not vpid:
                                raise VoiceStudioMCPError(f"design_voice returned no profile_id for {pkey}: {res}")
                            profiles_cache[pkey] = vpid
                            atomic_write_json(profiles_cache_path, profiles_cache)

                    console.print(f"[cyan]P15.1: Synthesizing {len(missing_synth)}/{len(synth_masters)} Phantom WAVs...[/cyan]")
                    for idx_s, m in enumerate(missing_synth, start=1):
                        tracker.heartbeat()
                        vpid = profiles_cache[m["phantom_key"]]
                        t0 = time.monotonic()
                        retries = 0
                        while True:
                            try:
                                mcp.synthesize(
                                    text=m["transcript"],
                                    profile_id=vpid,
                                    lang=m["lang"],
                                    steps=m["steps"],
                                    out_wav=str(m["wav_path"]),
                                    speed=cfg.experiment.synthesis.speed,
                                    trim_engine_silence=cfg.experiment.synthesis.trim_engine_silence,
                                )
                                break
                            except (VoiceStudioMCPError, httpx.HTTPError) as exc:
                                retries += 1
                                if retries > cfg.experiment.voicestudio.max_retries:
                                    raise RuntimeError(f"P15 synthesis failed for {m['master_id']}: {exc}") from exc
                                time.sleep(2.0)
                        dt = time.monotonic() - t0
                        out_sha = sha256_file(m["wav_path"])
                        info = sf.info(m["wav_path"])
                        gen_id = derive_id(
                            cohort=m["cohort_id"],
                            source_hash=m["master_id"],
                            params={"steps": m["steps"], "r": m["realization_idx"]},
                            version="v2",
                            prefix="gen",
                        )
                        db.conn.execute(
                            """
                            INSERT OR REPLACE INTO generation_runs
                                (gen_id, run_id, cohort_id, participant_id, prompt_id, engine_id,
                                 engine_revision, source_kind, diffusion_steps, seed, realization_idx,
                                 output_path, output_sha256, duration_s, generation_time_s, status)
                            VALUES (?, ?, ?, ?, ?, 'omnivoice', 'voicestudio_mcp', 'designed', ?, NULL, ?, ?, ?, ?, ?, 'VALIDATED')
                            """,
                            [
                                gen_id,
                                run_id,
                                m["cohort_id"],
                                m["participant_id"],
                                m["prompt_id"],
                                m["steps"],
                                m["realization_idx"],
                                str(m["wav_path"].relative_to(paths.project_root)).replace("\\", "/"),
                                out_sha,
                                float(info.duration),
                                round(dt, 3),
                            ],
                        )
                        if idx_s % 25 == 0 or idx_s == len(missing_synth):
                            console.print(f"  P15.1 synth {idx_s}/{len(missing_synth)} (last {dt:.1f}s)")
            except (httpx.ConnectError, httpx.HTTPError, VoiceStudioMCPError) as exc:
                status = "BLOCKED"
                notes = (
                    f"P15.1 paused/blocked: VoiceStudio MCP unavailable at {mcp_url} ({exc}). "
                    f"Remaining syntheses: {sum(1 for x in synth_masters if not x['wav_path'].exists())}/{len(synth_masters)}."
                )
                anomalies.append(notes)

        if status != "BLOCKED" and stage == "synth":
            status = "PARTIAL"
            notes = "P15.1 synthesis completed. Close VoiceStudio to free GPU VRAM and run `tracespoof research run -p P15` for QC, DSP, and inference."

        # --- Sub-stage 15.2: ASR + Acoustic QC ---
        if status != "BLOCKED" and stage in ("all", "qc_dsp_infer"):
            snap_pre = measure_resources(paths.project_root)
            if torch.cuda.is_available() and snap_pre.vram_free_mib < 2200:
                status = "BLOCKED"
                notes = (
                    f"GPU VRAM free is {snap_pre.vram_free_mib} MiB (< 2200 MiB). "
                    "Close VoiceStudio to release GPU VRAM, then re-run `tracespoof research run -p P15`."
                )
                anomalies.append(notes)
            else:
                qc_parquet = p15_dir / "v2_audio_quality.parquet"
                done_qc = {
                    r[0]
                    for r in db.conn.execute(
                        "SELECT master_id FROM audio_quality WHERE cohort_id IN ('D1', 'D2') AND asr_model IS NOT NULL"
                    ).fetchall()
                }
                pending_qc = [m for m in masters if m["master_id"] not in done_qc]
                if pending_qc:
                    console.print(f"[cyan]P15.2: Running ASR + Acoustic QC on {len(pending_qc)} masters...[/cyan]")
                    with GpuMutex(paths.v2_gpu_lock):
                        model, asr_label, _ = _load_whisper_model("auto")
                        for idx_q, m in enumerate(pending_qc, start=1):
                            tracker.heartbeat()
                            qc, arr = measure_acoustic_qc(Path(m["wav_path"]))
                            segs, _ = model.transcribe(arr, language=m["lang"], beam_size=1, vad_filter=False)
                            hyp = " ".join(s.text.strip() for s in segs).strip()
                            ref_norm = normalize_text(m["transcript"], lang=m["lang"])
                            hyp_norm = normalize_text(hyp, lang=m["lang"])
                            wer_d = compute_wer_cer(ref_norm, hyp_norm)
                            wsha = sha256_file(m["wav_path"])
                            wer_v = float(wer_d["wer"])
                            band = str(wer_d["wer_band"])
                            qc_id = derive_id(
                                cohort=m["cohort_id"],
                                source_hash=m["master_id"],
                                params={"asr": asr_label},
                                version="v2",
                                prefix="qc",
                            )
                            rel_wav = str(Path(m["wav_path"]).relative_to(paths.project_root)).replace("\\", "/")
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
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                [
                                    qc_id,
                                    run_id,
                                    m["cohort_id"],
                                    m["master_id"],
                                    rel_wav,
                                    wsha,
                                    m["lang"],
                                    m["source_kind"],
                                    m["transcript"],
                                    asr_label,
                                    hyp,
                                    hyp_norm,
                                    ref_norm,
                                    m["lang"],
                                    wer_v,
                                    float(wer_d["cer"]),
                                    band,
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
                                console.print(f"  P15.2 ASR/QC {idx_q}/{len(pending_qc)}")
                        del model
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                qc_df = db.conn.execute(
                    "SELECT * FROM audio_quality WHERE cohort_id IN ('D1', 'D2') ORDER BY master_id"
                ).fetchdf()
                pq.write_table(pa.Table.from_pandas(qc_df, preserve_index=False), qc_parquet)
                metrics["qc_masters_completed"] = len(qc_df)

                # --- Sub-stage 15.3: Symmetric 7-Condition DSP with COMMON offset per prompt group ---
                bg_tracks = _load_background_tracks(paths, target_sr=16000)
                cond_specs = cfg.experiment.dsp_channels.conditions
                eval_dir = p15_dir / "eval_wav"
                by_prompt: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
                for m in masters:
                    by_prompt[m["prompt_id"]].append(m)

                trials_meta: list[dict[str, Any]] = []
                console.print(f"[cyan]P15.3: Applying 7 symmetric conditions with common offset across {len(by_prompt)} prompt groups...[/cyan]")
                for idx_p, (prompt_id, group) in enumerate(sorted(by_prompt.items()), start=1):
                    tracker.heartbeat()
                    cid = group[0]["cohort_id"]
                    bg_hash = int(hashlib.sha256(f"{master_seed}:bg:{prompt_id}".encode()).hexdigest()[:16], 16)
                    bg_track = bg_tracks[bg_hash % len(bg_tracks)]

                    # Check if all trials in this prompt group already exist on disk
                    all_exist = all(
                        (eval_dir / cid / cond_id / f"{m['master_id']}__{cond_id}.wav").exists()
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
                            out_path = eval_dir / cid / cond_id / f"{trial_id}.wav"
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
                                    "cohort_id": cid,
                                    "prompt_id": prompt_id,
                                    "participant_id": m["participant_id"],
                                    "local_speaker_id": m["local_speaker_id"],
                                    "lang": m["lang"],
                                    "gender": m["gender"],
                                    "source_kind": m["source_kind"],
                                    "label": "bonafide" if m["source_kind"] == "bonafide" else "spoof",
                                    "steps": m["steps"],
                                    "realization_idx": m["realization_idx"],
                                    "condition_id": cond_id,
                                    "bg_track_id": bg_track.track_id if cspec.bg_snr_db is not None else "",
                                    "wav_path": str(out_path),
                                }
                            )
                    if idx_p % 100 == 0 or idx_p == len(by_prompt):
                        console.print(f"  P15.3 DSP {idx_p}/{len(by_prompt)} prompt groups")

                pq.write_table(pa.Table.from_pylist(trials_meta), p15_dir / "v2_trials.parquet")
                metrics["trials_generated"] = len(trials_meta)

                # --- Sub-stage 15.4: 4-Detector Inference (single GPU mutex, OOM halving, per-detector checkpoint) ---
                device = "cuda" if torch.cuda.is_available() else "cpu"
                all_det_tables: list[pa.Table] = []
                with GpuMutex(paths.v2_gpu_lock):
                    for det_id in DETECTOR_ORDER:
                        det_pq = p15_dir / f"scores_{det_id}.parquet"
                        if det_pq.exists():
                            tbl = pq.read_table(det_pq)
                            if tbl.num_rows == len(trials_meta):
                                console.print(f"[green]P15.4: Reusing completed {det_id} scores ({tbl.num_rows} rows).[/green]")
                                all_det_tables.append(tbl)
                                continue

                        console.print(f"[cyan]P15.4: Scoring {len(trials_meta)} trials with {det_id}...[/cyan]")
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
                                    anomalies.append(f"Non-finite score for {det_id} on {tr['trial_id']}")
                                det_rows.append(
                                    {
                                        "trial_id": tr["trial_id"],
                                        "master_id": tr["master_id"],
                                        "cohort_id": tr["cohort_id"],
                                        "prompt_id": tr["prompt_id"],
                                        "local_speaker_id": tr["local_speaker_id"],
                                        "lang": tr["lang"],
                                        "gender": tr["gender"],
                                        "source_kind": tr["source_kind"],
                                        "label": tr["label"],
                                        "steps": tr["steps"],
                                        "realization_idx": tr["realization_idx"],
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

                combined_scores = pa.concat_tables(all_det_tables)
                pq.write_table(combined_scores, p15_dir / "v2_scores.parquet")
                metrics["scores_generated"] = combined_scores.num_rows
                expected_scores = len(trials_meta) * len(DETECTOR_ORDER)
                if combined_scores.num_rows != expected_scores:
                    anomalies.append(f"Score count mismatch: {combined_scores.num_rows} != {expected_scores}")

                status = "PASSED" if not anomalies else "FAILED"
                notes = (
                    "P15 complete: Scenario B D1+D2 synthesis (incl. 5% duplicate realizations), ASR/QC, "
                    "7-condition common-offset DSP, and 4-detector inference verified. D2 remains BLINDED until P16."
                    if status == "PASSED"
                    else f"P15 completed with {len(anomalies)} anomalies."
                )

    active_s = tracker.total_active_seconds
    report_json, report_md = db.record_gate(
        gate_id="G15",
        pipeline_id="P15",
        run_id=run_id,
        status=status,
        active_seconds=active_s,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes=notes,
    )
    db.finish_run(run_id, status=status, active_seconds=active_s, anomalies=anomalies, summary={"gate": "G15", "status": status})
    next_op = "tracespoof research run -p P16" if status == "PASSED" else "Resolve P15 block and re-run `tracespoof research run -p P15`"
    db.set_control("checkpoint", {"last_pipeline": "P15", "last_status": status, "next_operation": next_op})
    return {
        "gate_id": "G15",
        "pipeline_id": "P15",
        "status": status,
        "report_json": str(report_json),
        "report_md": str(report_md),
        "anomalies": anomalies,
        "metrics": metrics,
    }
