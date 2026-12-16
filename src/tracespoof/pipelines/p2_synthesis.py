"""Pipeline P2: Diffusion Trajectory Synthesis (GPU Stage A) & Gate G2."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from tracespoof.config import TraceSpoofConfig, load_configs
from tracespoof.db import ManifestDB
from tracespoof.dsp.audio_io import (
    compute_active_rms_dbfs,
    compute_peak_dbfs,
    deterministic_rank,
    sha256_file,
)
from tracespoof.mcp_client import VoiceStudioMCPClient, VoiceStudioMCPError

console = Console()

# Abort the run (gracefully, still recording G2) after this many consecutive tasks
# fail purely because of transport/MCP errors: VoiceStudio is most likely down.
MAX_CONSECUTIVE_TRANSPORT_FAILURES = 5

# Bonafide LibriSpeech clips can contain >40% inter-word silence (e.g., BON_EN_PRM_069:
# 3.58s active speech out of 6.10s total), so 0.30 avoids false-positive QC rejections
# on normal-rate syntheses while still catching truncated outputs.
MIN_DURATION_RATIO = 0.30
MAX_DURATION_RATIO = 2.60
MIN_ABSOLUTE_DURATION_S = 1.0


@dataclass(frozen=True)
class SynthesisTask:
    master_id: str
    prompt_id: str
    lang: str
    source_kind: str  # 'cloned' | 'designed'
    speaker_cluster_id: str
    profile_key: str
    voicestudio_profile_id: str
    diffusion_steps: int
    transcript: str
    bonafide_duration_s: float
    rel_wav_path: str


@dataclass(frozen=True)
class P2Result:
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute normalized Word Error Rate (Levenshtein on lowercased alphanumeric tokens)."""
    ref_words = re.findall(r"[a-zà-öø-ÿ0-9']+", reference.lower())
    hyp_words = re.findall(r"[a-zà-öø-ÿ0-9']+", hypothesis.lower())
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    m, n = len(ref_words), len(hyp_words)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return float(dp[n] / m)


def build_synthesis_queue(db: ManifestDB, cfg: TraceSpoofConfig) -> list[SynthesisTask]:
    """Build the deterministic 3,000-item synthesis queue (500 prompts x 2 sources x 3 steps)."""
    steps_list = cfg.experiment.synthesis.diffusion_steps

    # Load speakers with gender to pair 1:1 with designed phantom speakers of same (lang, gender)
    speakers = db.conn.execute(
        "SELECT speaker_id, lang, gender FROM speakers ORDER BY speaker_id"
    ).fetchall()
    cloned_rows = db.conn.execute(
        """
        SELECT linked_speaker_id, profile_key, voicestudio_profile_id
        FROM voice_profiles
        WHERE source_kind = 'cloned'
        """
    ).fetchall()
    cloned_by_spk = {r[0]: (r[1], r[2]) for r in cloned_rows}

    designed_rows = db.conn.execute(
        """
        SELECT lang, gender, profile_key, voicestudio_profile_id
        FROM voice_profiles
        WHERE source_kind = 'designed'
        ORDER BY profile_key
        """
    ).fetchall()
    designed_by_lg: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for lang, gender, pkey, vpid in designed_rows:
        designed_by_lg.setdefault((lang, gender), []).append((pkey, vpid))

    # Deterministic 1:1 mapping from bonafide speaker_id -> designed (profile_key, vs_id)
    spk_by_lg: dict[tuple[str, str], list[str]] = {}
    for spk_id, lang, gender in speakers:
        spk_by_lg.setdefault((lang, gender), []).append(spk_id)

    designed_for_spk: dict[str, tuple[str, str]] = {}
    for lg, spk_list in spk_by_lg.items():
        dsn_list = designed_by_lg.get(lg, [])
        if len(dsn_list) < len(spk_list):
            raise RuntimeError(
                f"Not enough designed profiles for {lg}: {len(dsn_list)} < {len(spk_list)}"
            )
        for spk_id, dsn_pair in zip(sorted(spk_list), dsn_list, strict=False):
            designed_for_spk[spk_id] = dsn_pair

    prompts = db.conn.execute(
        """
        SELECT p.prompt_id, p.speaker_id, p.lang, p.transcript, m.duration_s
        FROM prompts p
        JOIN master_utterances m ON m.prompt_id = p.prompt_id AND m.source_kind = 'bonafide'
        ORDER BY p.prompt_id
        """
    ).fetchall()

    queue: list[SynthesisTask] = []
    for prompt_id, speaker_id, lang, transcript, bon_dur in prompts:
        cln_key, cln_vpid = cloned_by_spk[speaker_id]
        dsn_key, dsn_vpid = designed_for_spk[speaker_id]

        for steps in steps_list:
            s_tag = f"S{steps:02d}"
            step_dir = f"steps_{steps:02d}"

            cln_mid = f"CLN_{s_tag}_{prompt_id}"
            queue.append(
                SynthesisTask(
                    master_id=cln_mid,
                    prompt_id=prompt_id,
                    lang=lang,
                    source_kind="cloned",
                    speaker_cluster_id=speaker_id,
                    profile_key=cln_key,
                    voicestudio_profile_id=cln_vpid,
                    diffusion_steps=steps,
                    transcript=transcript,
                    bonafide_duration_s=float(bon_dur),
                    rel_wav_path=f"data/master_wav/cloned/{step_dir}/{cln_mid}.wav",
                )
            )

            dsn_mid = f"DSN_{s_tag}_{prompt_id}"
            queue.append(
                SynthesisTask(
                    master_id=dsn_mid,
                    prompt_id=prompt_id,
                    lang=lang,
                    source_kind="designed",
                    speaker_cluster_id=dsn_key,
                    profile_key=dsn_key,
                    voicestudio_profile_id=dsn_vpid,
                    diffusion_steps=steps,
                    transcript=transcript,
                    bonafide_duration_s=float(bon_dur),
                    rel_wav_path=f"data/master_wav/designed/{step_dir}/{dsn_mid}.wav",
                )
            )
    return queue


def validate_synthesized_wav(
    wav_path: Path,
    *,
    bonafide_duration_s: float,
    min_rms_dbfs: float,
) -> tuple[bool, dict[str, Any], str]:
    """Validate audio integrity, duration ratio, NaN/Inf, and active RMS."""
    if not wav_path.exists() or wav_path.stat().st_size < 44:
        return False, {}, "file missing or smaller than WAV header"
    try:
        audio, sr = sf.read(str(wav_path), dtype="float32")
    except Exception as exc:  # noqa: BLE001
        return False, {}, f"soundfile read error: {exc}"

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        return False, {}, "empty audio or contains NaN/Inf"

    dur_s = float(len(audio) / sr)
    ratio = dur_s / max(bonafide_duration_s, 1e-6)
    active_rms = compute_active_rms_dbfs(audio, sr)
    peak_db = compute_peak_dbfs(audio)

    stats = {
        "sample_rate_hz": int(sr),
        "duration_s": round(dur_s, 4),
        "duration_ratio": round(ratio, 4),
        "active_rms_dbfs": round(active_rms, 3),
        "peak_dbfs": round(peak_db, 3),
        "sha256": sha256_file(wav_path),
    }

    if dur_s < MIN_ABSOLUTE_DURATION_S:
        return False, stats, f"duration {dur_s:.2f}s < {MIN_ABSOLUTE_DURATION_S}s"
    if not (MIN_DURATION_RATIO <= ratio <= MAX_DURATION_RATIO):
        return (
            False,
            stats,
            f"duration ratio {ratio:.2f} outside [{MIN_DURATION_RATIO}, {MAX_DURATION_RATIO}]",
        )
    if active_rms < min_rms_dbfs:
        return False, stats, f"active_rms_dbfs {active_rms:.1f} < {min_rms_dbfs}"
    return True, stats, ""


def _run_asr_qc_sample(
    db: ManifestDB,
    client: VoiceStudioMCPClient,
    cfg: TraceSpoofConfig,
    root: Path,
) -> dict[str, Any]:
    """Run VoiceStudio transcribe QC on deterministic 10% stratified sample."""
    rate = cfg.experiment.synthesis.qc_asr_sample_rate
    if rate <= 0.0:
        return {"sampled": 0, "mean_wer": None}

    rows = db.conn.execute(
        """
        SELECT m.master_id, m.lang, m.source_kind, m.diffusion_steps, m.wav_path, p.transcript
        FROM master_utterances m
        JOIN prompts p ON p.prompt_id = m.prompt_id
        WHERE m.label = 'spoof' AND m.status = 'VALIDATED'
        """
    ).fetchall()
    if not rows:
        return {"sampled": 0, "mean_wer": None}

    seed = cfg.experiment.project.master_seed
    by_stratum: dict[tuple[str, str, int], list[tuple[Any, ...]]] = {}
    for row in rows:
        by_stratum.setdefault((row[1], row[2], int(row[3])), []).append(row)

    selected: list[tuple[Any, ...]] = []
    for _stratum, items in sorted(by_stratum.items()):
        ranked = sorted(items, key=lambda r: deterministic_rank(seed, f"asr:{r[0]}"))
        k = max(1, round(len(ranked) * rate))
        selected.extend(ranked[:k])

    qc_path = root / "data" / "store" / "p2_asr_qc.json"
    existing: dict[str, dict[str, Any]] = {}
    if qc_path.exists():
        try:
            existing = json.loads(qc_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    for master_id, lang, source_kind, steps, rel_wav, ref_text in selected:
        if master_id in existing:
            continue
        tr = client.transcribe(str((root / rel_wav).resolve()), lang=lang)
        hyp = str(tr.get("text") or tr.get("transcript") or "")
        wer = round(compute_wer(ref_text, hyp), 4)
        existing[master_id] = {
            "lang": lang,
            "source_kind": source_kind,
            "steps": int(steps),
            "wer": wer,
            "ref": ref_text,
            "hyp": hyp,
        }

    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

    wers = [float(v["wer"]) for v in existing.values()]
    return {
        "sampled": len(wers),
        "mean_wer": round(float(np.mean(wers)), 4) if wers else None,
        "median_wer": round(float(np.median(wers)), 4) if wers else None,
    }


def _verify_gate_g2(db: ManifestDB, root: Path) -> tuple[bool, dict[str, Any], list[str]]:
    """Verify Gate G2: 3,500 validated masters with exact on-disk SHA-256 integrity."""
    rows = db.conn.execute(
        """
        SELECT master_id, source_kind, wav_path, sha256, duration_s
        FROM master_utterances
        WHERE status = 'VALIDATED'
        """
    ).fetchall()

    counts = {"bonafide": 0, "cloned": 0, "designed": 0}
    missing_files = 0
    sha_mismatches = 0
    short_files = 0

    for _mid, source_kind, rel_path, expected_sha, dur_s in rows:
        counts[source_kind] = counts.get(source_kind, 0) + 1
        p = root / rel_path
        if not p.exists():
            missing_files += 1
        elif sha256_file(p) != expected_sha:
            sha_mismatches += 1
        if float(dur_s) < MIN_ABSOLUTE_DURATION_S:
            short_files += 1

    total = sum(counts.values())
    failures: list[str] = []
    if total != 3500:
        failures.append(f"Expected 3500 VALIDATED master_utterances, found {total} ({counts})")
    if counts.get("bonafide", 0) != 500:
        failures.append(f"Expected 500 bonafide masters, found {counts.get('bonafide', 0)}")
    if counts.get("cloned", 0) != 1500:
        failures.append(f"Expected 1500 cloned masters, found {counts.get('cloned', 0)}")
    if counts.get("designed", 0) != 1500:
        failures.append(f"Expected 1500 designed masters, found {counts.get('designed', 0)}")
    if missing_files > 0:
        failures.append(f"{missing_files} validated WAV files missing from disk")
    if sha_mismatches > 0:
        failures.append(f"{sha_mismatches} WAV files failed SHA-256 integrity check")
    if short_files > 0:
        failures.append(f"{short_files} WAV files have duration < {MIN_ABSOLUTE_DURATION_S}s")

    metrics = {
        "validated_total": total,
        "counts_by_source": counts,
        "missing_files": missing_files,
        "sha_mismatches": sha_mismatches,
        "short_files": short_files,
    }
    return len(failures) == 0, metrics, failures


def run_p2(
    project_root: Path | None = None,
    experiment_config: Path | None = None,
    *,
    limit: int | None = None,
    skip_asr_qc: bool = False,
) -> P2Result:
    """Execute Pipeline P2 (resumable) on GPU Stage A and evaluate Gate G2."""
    root = (project_root or Path.cwd()).resolve()
    cfg = load_configs(project_root=root, experiment_config=experiment_config)
    db_path = root / "data" / "store" / "manifest.duckdb"
    vs = cfg.experiment.voicestudio
    syn = cfg.experiment.synthesis

    with ManifestDB(db_path) as db:
        db.require_gate("G1")
        queue = build_synthesis_queue(db, cfg)

        # Resume: skip tasks already VALIDATED with existing WAV on disk
        done_rows = db.conn.execute(
            "SELECT master_id, wav_path FROM master_utterances WHERE status = 'VALIDATED'"
        ).fetchall()
        done_ids = {mid for mid, rel in done_rows if (root / rel).exists()}
        pending = [t for t in queue if t.master_id not in done_ids]

        if limit is not None and limit > 0:
            pending = pending[:limit]

        console.print(
            f"[cyan]P2: Queue={len(queue)}, already validated={len(queue) - len([t for t in queue if t.master_id not in done_ids])}, "
            f"running now={len(pending)}[/cyan]"
        )

        failed_qc_count = 0
        succeeded_now = 0
        transport_errors = 0
        consecutive_transport_failures = 0
        aborted_reason: str | None = None

        if pending:
            with (
                VoiceStudioMCPClient(
                    mcp_url=vs.mcp_url,
                    client_id=vs.client_id_header,
                    timeout_s=vs.request_timeout_s,
                ) as client,
                Progress(
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeRemainingColumn(),
                    console=console,
                ) as progress,
            ):
                p_task = progress.add_task("Synthesizing (GPU Stage A)", total=len(pending))
                for item in pending:
                    out_wav = root / item.rel_wav_path
                    ok = False
                    stats: dict[str, Any] = {}
                    gen_time = 0.0
                    last_reason = ""
                    task_had_transport_error_only = True

                    for attempt in range(vs.max_retries + 1):
                        t0 = time.perf_counter()
                        try:
                            resp = client.synthesize(
                                text=item.transcript,
                                profile_id=item.voicestudio_profile_id,
                                lang=item.lang,
                                steps=item.diffusion_steps,
                                out_wav=str(out_wav),
                                speed=syn.speed,
                                trim_engine_silence=syn.trim_engine_silence,
                            )
                        except KeyboardInterrupt:
                            aborted_reason = "interrupted by user (Ctrl+C)"
                            break
                        except (VoiceStudioMCPError, httpx.HTTPError) as exc:
                            transport_errors += 1
                            last_reason = f"transport/MCP error: {type(exc).__name__}: {exc}"
                            ok = False
                            if attempt < vs.max_retries:
                                console.print(
                                    f"  [yellow]MCP retry {attempt + 1}/{vs.max_retries} for "
                                    f"{item.master_id}: {last_reason}[/yellow]"
                                )
                                time.sleep(min(30.0, 5.0 * (attempt + 1)))
                            continue
                        task_had_transport_error_only = False
                        gen_time = float(
                            resp.get("generation_time_s") or (time.perf_counter() - t0)
                        )
                        ok, stats, last_reason = validate_synthesized_wav(
                            out_wav,
                            bonafide_duration_s=item.bonafide_duration_s,
                            min_rms_dbfs=syn.qc_min_rms_dbfs,
                        )
                        if ok:
                            break
                        if out_wav.exists():
                            out_wav.unlink()
                        if attempt < vs.max_retries:
                            console.print(
                                f"  [yellow]QC retry {attempt + 1}/{vs.max_retries} for "
                                f"{item.master_id}: {last_reason}[/yellow]"
                            )

                    if aborted_reason:
                        break

                    if not ok and task_had_transport_error_only:
                        # Do not persist a row: the task stays pending for the next resume.
                        consecutive_transport_failures += 1
                        console.print(
                            f"  [red]SKIPPED {item.master_id} (will retry on resume): "
                            f"{last_reason}[/red]"
                        )
                        progress.advance(p_task)
                        if consecutive_transport_failures >= MAX_CONSECUTIVE_TRANSPORT_FAILURES:
                            aborted_reason = (
                                f"{consecutive_transport_failures} consecutive VoiceStudio "
                                "transport failures (backend down?)"
                            )
                            break
                        continue
                    consecutive_transport_failures = 0

                    status = "VALIDATED" if ok else "FAILED_QC"
                    if ok:
                        succeeded_now += 1
                    else:
                        failed_qc_count += 1
                        console.print(
                            f"  [red]FAILED_QC {item.master_id}: {last_reason}[/red]"
                        )

                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO master_utterances (
                            master_id, prompt_id, lang, label, source_kind, speaker_cluster_id,
                            profile_key, diffusion_steps, engine_id, wav_path, sha256,
                            sample_rate_hz, duration_s, generation_time_s,
                            active_rms_dbfs, peak_dbfs, status
                        ) VALUES (?, ?, ?, 'spoof', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            item.master_id,
                            item.prompt_id,
                            item.lang,
                            item.source_kind,
                            item.speaker_cluster_id,
                            item.profile_key,
                            item.diffusion_steps,
                            vs.primary_engine,
                            item.rel_wav_path,
                            stats.get("sha256", ""),
                            stats.get("sample_rate_hz", 0),
                            stats.get("duration_s", 0.0),
                            round(gen_time, 4),
                            stats.get("active_rms_dbfs", -120.0),
                            stats.get("peak_dbfs", -120.0),
                            status,
                        ],
                    )
                    progress.advance(p_task)

        if aborted_reason:
            console.print(f"[bold yellow]P2 stopped early: {aborted_reason}. "
                          "Re-run the same command to resume.[/bold yellow]")

        # Gate G2 verification
        passed, g2_metrics, failures = _verify_gate_g2(db, root)

        # Run 10% stratified ASR WER QC once all 3,500 masters are validated
        asr_stats: dict[str, Any] = {"sampled": 0, "mean_wer": None}
        if passed and not skip_asr_qc:
            console.print("[cyan]P2: Running 10% stratified ASR WER quality check...[/cyan]")
            with VoiceStudioMCPClient(
                mcp_url=vs.mcp_url,
                client_id=vs.client_id_header,
                timeout_s=vs.request_timeout_s,
            ) as client:
                asr_stats = _run_asr_qc_sample(db, client, cfg, root)

        metrics = {
            **g2_metrics,
            "succeeded_this_run": succeeded_now,
            "failed_qc_this_run": failed_qc_count,
            "transport_errors_this_run": transport_errors,
            "aborted_reason": aborted_reason,
            "asr_qc": asr_stats,
            "failures": failures,
        }
        db.record_gate("G2", passed=passed, metrics=metrics)

    return P2Result(passed=passed, metrics=metrics, failures=failures)
