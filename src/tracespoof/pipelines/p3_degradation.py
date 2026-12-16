"""Pipeline P3: Symmetric Acoustic Mixing & Opus Codec Chain (CPU Stage B) & Gate G3."""

from __future__ import annotations

import io
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from tracespoof.config import ChannelConditionConfig, TraceSpoofConfig, load_configs
from tracespoof.db import ManifestDB
from tracespoof.dsp.degradation import (
    BackgroundTrack,
    apply_tpdf_dither,
    encode_wav_bytes_pcm16,
    load_background_pool,
    mix_at_snr,
    normalize_lufs,
    resample_vhq,
    select_background_segment,
    transcode_libopus_memory,
    write_bytes_atomic,
)

console = Console()

MAX_SNR_ERROR_DB = 0.20

# Per-worker cached background pool (populated once per process via initializer)
_WORKER_BG_POOLS: dict[str, list[BackgroundTrack]] | None = None
_WORKER_TARGET_SR: int = 16000


def _init_worker(backgrounds_root_str: str, target_sr: int) -> None:
    """ProcessPoolExecutor initializer: load & resample background tracks once per worker."""
    global _WORKER_BG_POOLS, _WORKER_TARGET_SR
    _WORKER_TARGET_SR = target_sr
    _WORKER_BG_POOLS = load_background_pool(Path(backgrounds_root_str), target_sr=target_sr)


@dataclass(frozen=True)
class MasterJob:
    master_id: str
    prompt_id: str
    lang: str
    label: str
    source_kind: str
    speaker_cluster_id: str
    diffusion_steps: int | None
    abs_wav_path: str
    pending_conditions: tuple[str, ...]


@dataclass(frozen=True)
class P3Result:
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]


def _process_master_job(
    job: MasterJob,
    *,
    root_str: str,
    master_seed: int,
    target_sr: int,
    target_lufs: float,
    true_peak_limit_dbtp: float,
    conditions_spec: dict[str, dict[str, Any]],
) -> list[tuple[Any, ...]]:
    """Worker function: generate all pending eval_trials for a single master utterance."""
    if _WORKER_BG_POOLS is None:
        raise RuntimeError("Worker background pool not initialized")

    root = Path(root_str)
    raw_audio, orig_sr = sf.read(job.abs_wav_path, dtype="float64")
    audio_16k = resample_vhq(raw_audio, int(orig_sr), target_sr)
    speech_c0 = normalize_lufs(
        audio_16k,
        sr=target_sr,
        target_lufs=target_lufs,
        true_peak_limit_dbtp=true_peak_limit_dbtp,
    )

    # Check if any pending condition requires background mixing
    needed_snrs: set[float] = {
        float(conditions_spec[cid]["bg_snr_db"])
        for cid in job.pending_conditions
        if conditions_spec[cid]["bg_snr_db"] is not None
    }

    mix_cache: dict[float, Any] = {}
    if needed_snrs:
        bg_track, bg_offset_s, bg_seg = select_background_segment(
            _WORKER_BG_POOLS,
            master_seed=master_seed,
            prompt_id=job.prompt_id,
            n_samples=len(speech_c0),
            target_sr=target_sr,
        )
        for snr_db in sorted(needed_snrs):
            mix_cache[snr_db] = mix_at_snr(
                speech_c0,
                bg_seg,
                bg_track_id=bg_track.track_id,
                bg_offset_s=bg_offset_s,
                target_snr_db=snr_db,
                sr=target_sr,
                true_peak_limit_dbtp=true_peak_limit_dbtp,
            )

    rows: list[tuple[Any, ...]] = []
    for cond_id in job.pending_conditions:
        spec = conditions_spec[cond_id]
        trial_id = f"{job.master_id}__{cond_id}"
        bg_snr = spec["bg_snr_db"]

        if bg_snr is None:
            base_audio = speech_c0
            bg_track_id = None
            bg_offset = None
            target_snr = None
            measured_snr = None
        else:
            mres = mix_cache[float(bg_snr)]
            base_audio = mres.audio
            bg_track_id = mres.bg_track_id
            bg_offset = mres.bg_offset_s
            target_snr = mres.target_snr_db
            measured_snr = mres.measured_snr_db

        dithered = apply_tpdf_dither(base_audio, master_seed=master_seed, key=trial_id)
        wav_bytes = encode_wav_bytes_pcm16(dithered, sr=target_sr)

        codec = str(spec["codec"])
        bitrate_kbps = spec["bitrate_kbps"]
        if codec == "libopus":
            wav_bytes = transcode_libopus_memory(
                wav_bytes,
                bitrate_kbps=int(bitrate_kbps),
                opus_app=str(spec["opus_app"] or "audio"),
                target_sr=target_sr,
            )

        rel_path = f"data/matrix_eval/{cond_id}/{trial_id}.wav"
        out_path = root / rel_path
        sha = write_bytes_atomic(out_path, wav_bytes)

        # Exact duration from decoded WAV header
        info = sf.info(io.BytesIO(wav_bytes))
        dur_s = round(float(info.frames / info.samplerate), 4)

        rows.append(
            (
                trial_id,
                job.master_id,
                cond_id,
                job.lang,
                job.label,
                job.source_kind,
                job.speaker_cluster_id,
                job.diffusion_steps,
                bg_track_id,
                bg_offset,
                target_snr,
                measured_snr,
                codec,
                int(bitrate_kbps) if bitrate_kbps is not None else None,
                rel_path,
                sha,
                dur_s,
            )
        )
    return rows


def _verify_gate_g3(
    db: ManifestDB,
    cfg: TraceSpoofConfig,
    root: Path,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Verify Gate G3: 24,500 trials, exact SNR <= 0.20 dB, exact per-condition parity."""
    conditions = list(cfg.experiment.dsp_channels.conditions.keys())
    expected_total = 3500 * len(conditions)

    total = int(db.conn.execute("SELECT COUNT(*) FROM eval_trials").fetchone()[0])
    snr_stats = db.conn.execute(
        """
        SELECT
            COUNT(*) AS snr_trials,
            MAX(ABS(measured_snr_db - target_snr_db)) AS max_abs_err,
            SUM(CASE WHEN ABS(measured_snr_db - target_snr_db) > ? THEN 1 ELSE 0 END) AS violations
        FROM eval_trials
        WHERE target_snr_db IS NOT NULL
        """,
        [MAX_SNR_ERROR_DB],
    ).fetchone()
    snr_trials = int(snr_stats[0] or 0)
    max_snr_err = float(snr_stats[1]) if snr_stats[1] is not None else 0.0
    snr_violations = int(snr_stats[2] or 0)

    parity_rows = db.conn.execute(
        """
        SELECT condition_id, label, COUNT(*)
        FROM eval_trials
        GROUP BY condition_id, label
        ORDER BY condition_id, label
        """
    ).fetchall()
    parity: dict[str, dict[str, int]] = {}
    for cid, lbl, cnt in parity_rows:
        parity.setdefault(cid, {})[lbl] = int(cnt)

    # Check on-disk existence of all recorded eval_wav_path files
    paths = db.conn.execute("SELECT eval_wav_path FROM eval_trials").fetchall()
    missing_files = sum(1 for (rel,) in paths if not (root / rel).exists())

    failures: list[str] = []
    if total != expected_total:
        failures.append(f"Expected {expected_total} eval_trials, found {total}")
    if snr_violations > 0:
        failures.append(
            f"{snr_violations} noisy trials exceed SNR error limit {MAX_SNR_ERROR_DB} dB "
            f"(max={max_snr_err:.4f} dB)"
        )
    for cid in conditions:
        bon = parity.get(cid, {}).get("bonafide", 0)
        spf = parity.get(cid, {}).get("spoof", 0)
        if bon != 500 or spf != 3000:
            failures.append(
                f"Parity mismatch in {cid}: expected bonafide=500/spoof=3000, "
                f"found bonafide={bon}/spoof={spf}"
            )
    if missing_files > 0:
        failures.append(f"{missing_files} eval_trials WAV files missing from disk")

    metrics = {
        "eval_trials_total": total,
        "expected_total": expected_total,
        "snr_trials": snr_trials,
        "max_abs_snr_error_db": round(max_snr_err, 5),
        "snr_violations": snr_violations,
        "missing_files": missing_files,
        "parity_by_condition": parity,
    }
    return len(failures) == 0, metrics, failures


def run_p3(
    project_root: Path | None = None,
    experiment_config: Path | None = None,
    *,
    workers: int | None = None,
    limit: int | None = None,
) -> P3Result:
    """Execute Pipeline P3 (resumable, CPU multi-core) and verify Gate G3."""
    root = (project_root or Path.cwd()).resolve()
    cfg = load_configs(project_root=root, experiment_config=experiment_config)
    db_path = root / "data" / "store" / "manifest.duckdb"
    dsp = cfg.experiment.dsp_channels
    master_seed = cfg.experiment.project.master_seed
    bg_root = root / "data" / "raw_backgrounds"

    cond_spec: dict[str, dict[str, Any]] = {
        cid: {
            "bg_snr_db": c.bg_snr_db,
            "codec": c.codec,
            "bitrate_kbps": c.bitrate_kbps,
            "opus_app": c.opus_app,
        }
        for cid, c in dsp.conditions.items()
    }
    all_conds = list(cond_spec.keys())

    with ManifestDB(db_path) as db:
        db.require_gate("G2")

        masters = db.conn.execute(
            """
            SELECT master_id, prompt_id, lang, label, source_kind,
                   speaker_cluster_id, diffusion_steps, wav_path
            FROM master_utterances
            WHERE status = 'VALIDATED'
            ORDER BY master_id
            """
        ).fetchall()

        done_rows = db.conn.execute(
            "SELECT trial_id, eval_wav_path FROM eval_trials"
        ).fetchall()
        done_ids = {tid for tid, rel in done_rows if (root / rel).exists()}

        jobs: list[MasterJob] = []
        for mid, pid, lang, lbl, src, spk, steps, rel_wav in masters:
            pending_conds = tuple(
                cid for cid in all_conds if f"{mid}__{cid}" not in done_ids
            )
            if pending_conds:
                jobs.append(
                    MasterJob(
                        master_id=mid,
                        prompt_id=pid,
                        lang=lang,
                        label=lbl,
                        source_kind=src,
                        speaker_cluster_id=spk,
                        diffusion_steps=int(steps) if steps is not None else None,
                        abs_wav_path=str((root / rel_wav).resolve()),
                        pending_conditions=pending_conds,
                    )
                )

        if limit is not None and limit > 0:
            jobs = jobs[:limit]

        total_pending_trials = sum(len(j.pending_conditions) for j in jobs)
        n_workers = workers if workers and workers > 0 else max(1, min(os.cpu_count() or 4, 8))
        console.print(
            f"[cyan]P3: Masters={len(masters)}, already done trials={len(done_ids)}, "
            f"pending masters={len(jobs)} ({total_pending_trials} trials), "
            f"workers={n_workers}[/cyan]"
        )

        insert_sql = """
            INSERT OR REPLACE INTO eval_trials (
                trial_id, master_id, condition_id, lang, label, source_kind,
                speaker_cluster_id, diffusion_steps, bg_track_id, bg_offset_s,
                target_snr_db, measured_snr_db, codec, bitrate_kbps,
                eval_wav_path, sha256, duration_s
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        if jobs:
            pending_buffer: list[tuple[Any, ...]] = []
            with (
                ProcessPoolExecutor(
                    max_workers=n_workers,
                    initializer=_init_worker,
                    initargs=(str(bg_root.resolve()), dsp.target_sample_rate_hz),
                ) as pool,
                Progress(
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeRemainingColumn(),
                    console=console,
                ) as progress,
            ):
                p_task = progress.add_task(
                    "Degrading & Transcoding (CPU Stage B)",
                    total=total_pending_trials,
                )
                futures = [
                    pool.submit(
                        _process_master_job,
                        job,
                        root_str=str(root),
                        master_seed=master_seed,
                        target_sr=dsp.target_sample_rate_hz,
                        target_lufs=dsp.target_lufs,
                        true_peak_limit_dbtp=dsp.true_peak_limit_dbtp,
                        conditions_spec=cond_spec,
                    )
                    for job in jobs
                ]
                for fut in as_completed(futures):
                    trial_rows = fut.result()
                    pending_buffer.extend(trial_rows)
                    progress.advance(p_task, advance=len(trial_rows))
                    if len(pending_buffer) >= 350:
                        db.conn.executemany(insert_sql, pending_buffer)
                        pending_buffer.clear()

            if pending_buffer:
                db.conn.executemany(insert_sql, pending_buffer)
                pending_buffer.clear()

        passed, g3_metrics, failures = _verify_gate_g3(db, cfg, root)
        metrics = {
            **g3_metrics,
            "processed_trials_this_run": total_pending_trials,
            "workers": n_workers,
            "failures": failures,
        }
        db.record_gate("G3", passed=passed, metrics=metrics)

    return P3Result(passed=passed, metrics=metrics, failures=failures)


# --- Standalone CLI utility (`tracespoof degrade`) ---

DEGRADE_PRESETS: dict[str, ChannelConditionConfig] = {
    "clean-lufs23": ChannelConditionConfig(
        bg_snr_db=None, codec="pcm_s16le", bitrate_kbps=None, opus_app=None
    ),
    "voip-opus16": ChannelConditionConfig(
        bg_snr_db=None, codec="libopus", bitrate_kbps=16, opus_app="voip"
    ),
    "whatsapp-opus32": ChannelConditionConfig(
        bg_snr_db=None, codec="libopus", bitrate_kbps=32, opus_app="audio"
    ),
    "dubbing-bg05": ChannelConditionConfig(
        bg_snr_db=5.0, codec="libopus", bitrate_kbps=32, opus_app="audio"
    ),
}


def degrade_directory(
    input_dir: Path,
    output_dir: Path,
    *,
    preset: str = "whatsapp-opus32",
    backgrounds_dir: Path | None = None,
    seed: int = 20261207,
) -> int:
    """Apply a standalone TRACE-Spoof acoustic/Opus preset to all WAV files in input_dir."""
    if preset not in DEGRADE_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available: {sorted(DEGRADE_PRESETS)}")
    cond = DEGRADE_PRESETS[preset]
    wav_files = sorted(input_dir.glob("*.wav"))
    if not wav_files:
        return 0

    pools: dict[str, list[BackgroundTrack]] | None = None
    if cond.bg_snr_db is not None:
        bg_dir = backgrounds_dir or (Path.cwd() / "data" / "raw_backgrounds")
        pools = load_background_pool(bg_dir, target_sr=16000)

    output_dir.mkdir(parents=True, exist_ok=True)
    for wav_path in wav_files:
        raw, sr = sf.read(str(wav_path), dtype="float64")
        c0 = normalize_lufs(resample_vhq(raw, int(sr), 16000), sr=16000)
        if cond.bg_snr_db is not None and pools is not None:
            track, off_s, seg = select_background_segment(
                pools, master_seed=seed, prompt_id=wav_path.stem, n_samples=len(c0), target_sr=16000
            )
            mres = mix_at_snr(
                c0,
                seg,
                bg_track_id=track.track_id,
                bg_offset_s=off_s,
                target_snr_db=cond.bg_snr_db,
                sr=16000,
            )
            base = mres.audio
        else:
            base = c0

        dithered = apply_tpdf_dither(base, master_seed=seed, key=f"{wav_path.stem}__{preset}")
        payload = encode_wav_bytes_pcm16(dithered, sr=16000)
        if cond.codec == "libopus":
            payload = transcode_libopus_memory(
                payload,
                bitrate_kbps=int(cond.bitrate_kbps or 32),
                opus_app=str(cond.opus_app or "audio"),
                target_sr=16000,
            )
        write_bytes_atomic(output_dir / wav_path.name, payload)
    return len(wav_files)
