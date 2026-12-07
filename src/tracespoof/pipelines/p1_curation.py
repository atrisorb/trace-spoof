"""Pipeline P1: Bonafide curation (EN+IT), background pools, and VoiceStudio registry."""

from __future__ import annotations

import collections
import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datasets
import httpx
import soundfile as sf
from rich.console import Console

from tracespoof.config import LanguageCorpusConfig, TraceSpoofConfig, load_configs
from tracespoof.db import ManifestDB
from tracespoof.dsp.audio_io import (
    build_enrollment_clip,
    compute_active_rms_dbfs,
    compute_peak_dbfs,
    deterministic_rank,
    estimate_median_f0,
    write_pcm16_wav_atomic,
)
from tracespoof.mcp_client import VoiceStudioMCPClient
from tracespoof.pipelines.p1_backgrounds import prepare_backgrounds

OPENSLR_12_META_URL = "https://www.openslr.org/resources/12/raw-metadata.tar.gz"
console = Console()


@dataclass(frozen=True)
class P1Result:
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]


@dataclass
class RawUtterance:
    raw_id: str
    speaker_key: str
    chapter_id: str
    text: str
    duration_s: float
    audio_bytes: bytes
    begin_time: float = 0.0


def _fetch_librispeech_genders() -> dict[str, str]:
    """Download official OpenSLR 12 SPEAKERS.TXT mapping speaker_id -> 'male' | 'female'."""
    resp = httpx.get(OPENSLR_12_META_URL, timeout=60.0, follow_redirects=True)
    resp.raise_for_status()
    genders: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith("SPEAKERS.TXT"):
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                for line in fh.read().decode("utf-8", errors="ignore").splitlines():
                    if not line.strip() or line.startswith(";"):
                        continue
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 2 and parts[1] in ("M", "F"):
                        genders[parts[0]] = "female" if parts[1] == "F" else "male"
                break
    return genders


def _resolve_hf_args(lang_cfg: LanguageCorpusConfig) -> list[tuple[str, str | None, str]]:
    """Resolve (dataset_id, config_name, split_name) tuples, including extra_splits."""
    config_name = lang_cfg.config
    primary_split = lang_cfg.split
    if config_name is None and "." in primary_split:
        # e.g. openslr/librispeech_asr split="test.clean" -> config="clean", split="test"
        split_part, cfg_part = primary_split.split(".", 1)
        config_name = cfg_part
        primary_split = split_part
    splits = [primary_split, *lang_cfg.extra_splits]
    return [(lang_cfg.dataset_id, config_name, sp) for sp in splits]


def _decode_bytes(audio_bytes: bytes, target_sr: int = 16000) -> tuple[Any, int]:
    arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if sr != target_sr:
        import soxr

        arr = soxr.resample(arr, sr, target_sr, quality="VHQ")
        sr = target_sr
    return arr, sr


def _select_disjoint_enrollment_and_eval(
    utts: list[RawUtterance],
    *,
    master_seed: int,
    eval_count: int,
    eval_min_s: float,
    eval_max_s: float,
    enroll_min_s: float,
    enroll_max_s: float,
) -> tuple[list[RawUtterance], list[RawUtterance]] | None:
    """Select disjoint enrollment utterances and `eval_count` eval utterances for one speaker."""
    by_chap: dict[str, list[RawUtterance]] = collections.defaultdict(list)
    for u in utts:
        by_chap[u.chapter_id].append(u)

    # Prefer strict chapter-level disjointness whenever the speaker has >= 2 chapters
    if len(by_chap) >= 2:
        chap_order = sorted(
            by_chap.keys(),
            key=lambda c: deterministic_rank(master_seed, f"chap:{utts[0].speaker_key}:{c}"),
        )
        for enroll_chap in chap_order:
            enroll_pool = sorted(
                by_chap[enroll_chap],
                key=lambda u: deterministic_rank(master_seed, f"enr:{u.raw_id}"),
            )
            if sum(u.duration_s for u in enroll_pool) < enroll_min_s:
                continue
            eval_candidates = [
                u
                for c, items in by_chap.items()
                if c != enroll_chap
                for u in items
                if eval_min_s <= u.duration_s <= eval_max_s
            ]
            if len(eval_candidates) < eval_count:
                continue
            eval_selected = sorted(
                eval_candidates,
                key=lambda u: deterministic_rank(master_seed, f"eval:{u.raw_id}"),
            )[:eval_count]
            # Pick enough utterances from enroll_pool to hit [enroll_min_s, enroll_max_s]
            enroll_selected: list[RawUtterance] = []
            acc = 0.0
            for u in enroll_pool:
                if not enroll_selected and enroll_min_s <= u.duration_s <= enroll_max_s:
                    enroll_selected = [u]
                    break
                enroll_selected.append(u)
                acc += u.duration_s
                if acc >= enroll_min_s:
                    break
            return enroll_selected, eval_selected

    # Single-chapter fallback (common in MLS Italian): temporally separate enrollment & eval
    ordered = sorted(utts, key=lambda u: (u.begin_time, u.raw_id))
    enroll_utts = [u for u in ordered if enroll_min_s <= u.duration_s <= enroll_max_s]
    if not enroll_utts:
        enroll_utts = ordered[:3]
    enroll_pick = [enroll_utts[0]]
    enroll_ids = {u.raw_id for u in enroll_pick}

    # Take eval candidates from the opposite end of the chapter for maximal temporal separation
    eval_candidates = [
        u
        for u in reversed(ordered)
        if u.raw_id not in enroll_ids and eval_min_s <= u.duration_s <= eval_max_s
    ]
    if len(eval_candidates) < eval_count:
        return None
    # Keep top 2*eval_count farthest-in-time candidates, then deterministically pick eval_count
    far_pool = eval_candidates[: max(eval_count, min(len(eval_candidates), eval_count * 2))]
    eval_selected = sorted(
        far_pool,
        key=lambda u: deterministic_rank(master_seed, f"eval:{u.raw_id}"),
    )[:eval_count]
    return enroll_pick, eval_selected


def _curate_language(
    *,
    lang: str,
    lang_cfg: LanguageCorpusConfig,
    cfg: TraceSpoofConfig,
    root: Path,
    db: ManifestDB,
) -> dict[str, Any]:
    """Stream, filter, balance (5M+5F), and persist bonafide speakers, prompts, and masters."""
    target_sr = cfg.experiment.dsp_channels.target_sample_rate_hz
    master_seed = cfg.experiment.project.master_seed
    n_per_gender = lang_cfg.num_speakers // 2
    eval_min_s = lang_cfg.eval_min_duration_s or cfg.experiment.corpus.eval_utterance.min_duration_s
    eval_max_s = lang_cfg.eval_max_duration_s or cfg.experiment.corpus.eval_utterance.max_duration_s
    enroll_min_s = cfg.experiment.corpus.enrollment.min_duration_s
    enroll_max_s = cfg.experiment.corpus.enrollment.max_duration_s

    console.print(f"[cyan]P1: Streaming {lang.upper()} bonafide corpus ({lang_cfg.dataset_id})...[/cyan]")

    genders_map: dict[str, str] = {}
    if lang == "en":
        genders_map = _fetch_librispeech_genders()

    by_speaker: dict[str, list[RawUtterance]] = collections.defaultdict(list)
    speaker_split_rank: dict[str, int] = {}

    for split_idx, (ds_id, ds_cfg, split_name) in enumerate(_resolve_hf_args(lang_cfg)):
        ds = datasets.load_dataset(ds_id, ds_cfg, split=split_name, streaming=True)
        ds = ds.cast_column("audio", datasets.Audio(decode=False))
        for ex in ds:
            spk = str(ex["speaker_id"])
            chap = str(ex["chapter_id"])
            raw_id = str(ex["id"])
            text = str(ex.get("text") or ex.get("transcript") or "").strip()
            audio_bytes = ex["audio"]["bytes"]
            if "audio_duration" in ex and ex["audio_duration"] is not None:
                dur = float(ex["audio_duration"])
            else:
                dur = float(sf.info(io.BytesIO(audio_bytes)).duration)
            begin_t = float(ex.get("begin_time") or 0.0)
            by_speaker[spk].append(
                RawUtterance(
                    raw_id=raw_id,
                    speaker_key=spk,
                    chapter_id=chap,
                    text=text,
                    duration_s=dur,
                    audio_bytes=audio_bytes,
                    begin_time=begin_t,
                )
            )
            speaker_split_rank.setdefault(spk, split_idx)

    # Determine gender and eligibility per speaker
    qualifying: dict[str, list[tuple[int, str, str, list[RawUtterance], list[RawUtterance]]]] = {
        "male": [],
        "female": [],
    }
    for spk, utts in by_speaker.items():
        if lang == "en":
            gender = genders_map.get(spk)
            if gender not in ("male", "female"):
                continue
        else:
            # Deterministic F0 estimation on first utterance for MLS Italian
            arr, sr = _decode_bytes(utts[0].audio_bytes, target_sr=target_sr)
            med_f0 = estimate_median_f0(arr, sr)
            if med_f0 <= 160.0 and med_f0 > 60.0:
                gender = "male"
            elif med_f0 >= 175.0:
                gender = "female"
            else:
                continue  # skip ambiguous pitch boundary

        split_pair = _select_disjoint_enrollment_and_eval(
            utts,
            master_seed=master_seed,
            eval_count=lang_cfg.utterances_per_speaker,
            eval_min_s=eval_min_s,
            eval_max_s=eval_max_s,
            enroll_min_s=enroll_min_s,
            enroll_max_s=enroll_max_s,
        )
        if split_pair is None:
            continue
        enroll_utts, eval_utts = split_pair
        qualifying[gender].append(
            (
                speaker_split_rank[spk],
                deterministic_rank(master_seed, f"{lang}:{spk}"),
                spk,
                enroll_utts,
                eval_utts,
            )
        )

    for g in ("male", "female"):
        if len(qualifying[g]) < n_per_gender:
            raise RuntimeError(
                f"Insufficient qualifying {lang.upper()} {g} speakers: "
                f"found {len(qualifying[g])}, need {n_per_gender}"
            )
        qualifying[g].sort(key=lambda item: (item[0], item[1]))

    selected = [
        ("female", *item) for item in qualifying["female"][:n_per_gender]
    ] + [
        ("male", *item) for item in qualifying["male"][:n_per_gender]
    ]

    prompt_counter = 0
    enroll_ids_all: set[str] = set()
    eval_ids_all: set[str] = set()

    for idx, (gender, _srank, _hrank, orig_spk, enroll_utts, eval_utts) in enumerate(
        selected, start=1
    ):
        speaker_id = f"{lang.upper()}_SPK_{idx:02d}"
        enroll_segments = [(_decode_bytes(u.audio_bytes, target_sr)[0], u.text) for u in enroll_utts]
        enroll_wav, enroll_text = build_enrollment_clip(
            enroll_segments,
            sr=target_sr,
            min_duration_s=enroll_min_s,
            max_duration_s=enroll_max_s,
        )
        enroll_path = root / "data" / "raw_bonafide" / lang / f"enroll_ref_{speaker_id}.wav"
        enroll_sha = write_pcm16_wav_atomic(enroll_path, enroll_wav, target_sr)
        enroll_dur = round(len(enroll_wav) / target_sr, 4)
        for u in enroll_utts:
            enroll_ids_all.add(u.raw_id)

        db.conn.execute(
            """
            INSERT OR REPLACE INTO speakers (
                speaker_id, lang, gender, source_dataset, original_speaker_key,
                enroll_wav_path, enroll_sha256, enroll_duration_s, enroll_ref_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                speaker_id,
                lang,
                gender,
                lang_cfg.dataset_id,
                orig_spk,
                str(enroll_path.relative_to(root).as_posix()),
                enroll_sha,
                enroll_dur,
                enroll_text,
            ],
        )

        for u in eval_utts:
            prompt_counter += 1
            prompt_id = f"{lang.upper()}_PRM_{prompt_counter:03d}"
            master_id = f"BON_{prompt_id}"
            eval_ids_all.add(u.raw_id)

            arr, sr = _decode_bytes(u.audio_bytes, target_sr=target_sr)
            master_path = root / "data" / "master_wav" / "bonafide" / f"{master_id}.wav"
            wav_sha = write_pcm16_wav_atomic(master_path, arr, sr)
            dur_s = round(len(arr) / sr, 4)
            active_rms = round(compute_active_rms_dbfs(arr, sr), 3)
            peak_db = round(compute_peak_dbfs(arr), 3)

            db.conn.execute(
                """
                INSERT OR REPLACE INTO prompts (
                    prompt_id, speaker_id, lang, transcript, char_len, bonafide_raw_id
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [prompt_id, speaker_id, lang, u.text, len(u.text), u.raw_id],
            )
            db.conn.execute(
                """
                INSERT OR REPLACE INTO master_utterances (
                    master_id, prompt_id, lang, label, source_kind, speaker_cluster_id,
                    profile_key, diffusion_steps, engine_id, wav_path, sha256,
                    sample_rate_hz, duration_s, generation_time_s,
                    active_rms_dbfs, peak_dbfs, status
                ) VALUES (?, ?, ?, 'bonafide', 'bonafide', ?, NULL, NULL, 'human', ?, ?, ?, ?, NULL, ?, ?, 'VALIDATED')
                """,
                [
                    master_id,
                    prompt_id,
                    lang,
                    speaker_id,
                    str(master_path.relative_to(root).as_posix()),
                    wav_sha,
                    sr,
                    dur_s,
                    active_rms,
                    peak_db,
                ],
            )

    overlap = len(enroll_ids_all & eval_ids_all)
    return {
        "lang": lang,
        "speakers": len(selected),
        "prompts": prompt_counter,
        "enroll_eval_overlap": overlap,
    }


def _register_voice_profiles(
    cfg: TraceSpoofConfig,
    root: Path,
    db: ManifestDB,
) -> dict[str, Any]:
    """Idempotently register 20 cloned + 20 designed profiles in VoiceStudio."""
    vs = cfg.experiment.voicestudio
    unmatched_total = 0

    with VoiceStudioMCPClient(
        mcp_url=vs.mcp_url,
        client_id=vs.client_id_header,
        timeout_s=vs.request_timeout_s,
    ) as client:
        existing_raw = client.list_voices()
        voices_list = existing_raw.get("value", []) if isinstance(existing_raw, dict) else []
        by_name: dict[str, dict[str, Any]] = {
            str(v.get("name")): v for v in voices_list if isinstance(v, dict) and v.get("name")
        }

        # 1. Register 20 cloned profiles from speakers table
        speakers = db.conn.execute(
            """
            SELECT speaker_id, lang, gender, enroll_wav_path, enroll_ref_text
            FROM speakers
            ORDER BY speaker_id
            """
        ).fetchall()
        for speaker_id, lang, gender, enroll_rel, enroll_text in speakers:
            profile_key = f"CLN_{speaker_id}"
            if profile_key in by_name:
                vs_profile_id = str(by_name[profile_key]["id"])
            else:
                console.print(f"  [dim]Cloning {profile_key} ({lang}, {gender})...[/dim]")
                resp = client.clone_voice(
                    name=profile_key,
                    ref_wav=str((root / enroll_rel).resolve()),
                    ref_text=str(enroll_text),
                    lang=str(lang),
                    consent_basis="speaker_permission",
                    use_base64=True,
                )
                vs_profile_id = str(resp.get("id") or resp.get("profile_id"))
                if not vs_profile_id or vs_profile_id == "None":
                    raise RuntimeError(f"clone_voice returned no id for {profile_key}: {resp}")

            db.conn.execute(
                """
                INSERT INTO voice_profiles (
                    profile_key, voicestudio_profile_id, source_kind, lang, gender,
                    linked_speaker_id, design_description, matched_attrs_json
                ) VALUES (?, ?, 'cloned', ?, ?, ?, NULL, NULL)
                ON CONFLICT (profile_key) DO UPDATE SET
                    voicestudio_profile_id = excluded.voicestudio_profile_id,
                    lang = excluded.lang,
                    gender = excluded.gender,
                    linked_speaker_id = excluded.linked_speaker_id
                """,
                [profile_key, vs_profile_id, lang, gender, speaker_id],
            )

        # 2. Validate & register 20 designed (phantom) profiles
        for spec in cfg.voice_design_grid.designed_profiles:
            desc_res = client.describe_voice(spec.description)
            unmatched = desc_res.get("unmatched") or []
            unmatched_total += len(unmatched)
            if unmatched:
                raise ValueError(
                    f"describe_voice reported unmatched tokens for {spec.id}: {unmatched}"
                )

            if spec.id in by_name:
                vs_profile_id = str(by_name[spec.id]["id"])
                matched_attrs = desc_res
            else:
                console.print(f"  [dim]Designing {spec.id} ({spec.lang}, {spec.gender})...[/dim]")
                resp = client.design_voice(
                    name=spec.id,
                    description=spec.description,
                    lang=spec.lang,
                )
                vs_profile_id = str(resp.get("id") or resp.get("profile_id"))
                if not vs_profile_id or vs_profile_id == "None":
                    raise RuntimeError(f"design_voice returned no id for {spec.id}: {resp}")
                matched_attrs = resp.get("attributes") or resp.get("matched") or desc_res

            db.conn.execute(
                """
                INSERT INTO voice_profiles (
                    profile_key, voicestudio_profile_id, source_kind, lang, gender,
                    linked_speaker_id, design_description, matched_attrs_json
                ) VALUES (?, ?, 'designed', ?, ?, NULL, ?, ?)
                ON CONFLICT (profile_key) DO UPDATE SET
                    voicestudio_profile_id = excluded.voicestudio_profile_id,
                    lang = excluded.lang,
                    gender = excluded.gender,
                    design_description = excluded.design_description,
                    matched_attrs_json = excluded.matched_attrs_json
                """,
                [
                    spec.id,
                    vs_profile_id,
                    spec.lang,
                    spec.gender,
                    spec.description,
                    json.dumps(matched_attrs, sort_keys=True, ensure_ascii=False),
                ],
            )

        # Final live check against VoiceStudio list_voices
        final_raw = client.list_voices()
        final_list = final_raw.get("value", []) if isinstance(final_raw, dict) else []
        live_ids = {str(v.get("id")) for v in final_list if isinstance(v, dict) and v.get("id")}

    return {"live_voice_ids": live_ids, "unmatched_tokens": unmatched_total}


def run_p1(
    project_root: Path | None = None,
    experiment_config: Path | None = None,
) -> P1Result:
    """Execute Pipeline P1 (idempotent) and evaluate blocking Gate G1."""
    root = (project_root or Path.cwd()).resolve()
    cfg = load_configs(project_root=root, experiment_config=experiment_config)
    db_path = root / "data" / "store" / "manifest.duckdb"

    with ManifestDB(db_path) as db:
        db.require_gate("G0")

        # Step 1: Curate EN + IT bonafide corpus if not already complete
        spk_count = int(db.conn.execute("SELECT COUNT(*) FROM speakers").fetchone()[0])
        prm_count = int(db.conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0])
        bon_count = int(
            db.conn.execute(
                "SELECT COUNT(*) FROM master_utterances WHERE source_kind='bonafide' AND status='VALIDATED'"
            ).fetchone()[0]
        )
        curation_stats: dict[str, Any] = {}
        if spk_count == 20 and prm_count == 500 and bon_count == 500:
            console.print("[green]P1: Bonafide corpus already curated (20 speakers, 500 prompts). Skipping.[/green]")
            curation_stats["skipped_corpus"] = True
        else:
            for lang, lang_cfg in cfg.experiment.corpus.languages.items():
                curation_stats[lang] = _curate_language(
                    lang=lang,
                    lang_cfg=lang_cfg,
                    cfg=cfg,
                    root=root,
                    db=db,
                )

        # Step 2: Prepare DEMAND + HTDemucs video stems background pools
        console.print("[cyan]P1: Preparing DEMAND + HTDemucs background pools...[/cyan]")
        bg_pools = prepare_backgrounds(
            root,
            target_sr=cfg.experiment.dsp_channels.target_sample_rate_hz,
        )

        # Step 3: Register 20 cloned + 20 designed profiles in VoiceStudio
        console.print("[cyan]P1: Registering 40 voice profiles in VoiceStudio...[/cyan]")
        reg_stats = _register_voice_profiles(cfg, root, db)

        # Step 4: Evaluate Gate G1
        failures: list[str] = []
        spk_rows = db.conn.execute(
            "SELECT lang, gender, COUNT(*) FROM speakers GROUP BY lang, gender"
        ).fetchall()
        spk_breakdown = {f"{r[0]}_{r[1]}": int(r[2]) for r in spk_rows}
        total_speakers = sum(spk_breakdown.values())
        total_prompts = int(db.conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0])
        total_bonafide = int(
            db.conn.execute(
                "SELECT COUNT(*) FROM master_utterances WHERE source_kind='bonafide' AND status='VALIDATED'"
            ).fetchone()[0]
        )

        vp_rows = db.conn.execute(
            "SELECT source_kind, voicestudio_profile_id FROM voice_profiles"
        ).fetchall()
        cloned_cnt = sum(1 for r in vp_rows if r[0] == "cloned")
        designed_cnt = sum(1 for r in vp_rows if r[0] == "designed")
        missing_live = [r[1] for r in vp_rows if r[1] not in reg_stats["live_voice_ids"]]

        if total_speakers != 20:
            failures.append(f"Expected 20 speakers, found {total_speakers}")
        for expected_key in ("en_male", "en_female", "it_male", "it_female"):
            if spk_breakdown.get(expected_key, 0) != 5:
                failures.append(
                    f"Speaker balance mismatch for {expected_key}: {spk_breakdown.get(expected_key, 0)} != 5"
                )
        if total_prompts != 500 or total_bonafide != 500:
            failures.append(f"Expected 500 prompts & 500 bonafide masters, got {total_prompts}/{total_bonafide}")
        if len(bg_pools["demand"]) < 5:
            failures.append(f"Expected >= 5 DEMAND scenes, got {len(bg_pools['demand'])}")
        if len(bg_pools["video_stems"]) < 6:
            failures.append(f"Expected >= 6 HTDemucs video stems, got {len(bg_pools['video_stems'])}")
        if cloned_cnt != 20 or designed_cnt != 20:
            failures.append(f"Expected 20 cloned & 20 designed profiles, got {cloned_cnt}/{designed_cnt}")
        if missing_live:
            failures.append(f"{len(missing_live)} registered profiles missing from VoiceStudio list_voices")
        if reg_stats["unmatched_tokens"] > 0:
            failures.append(f"Non-zero unmatched describe_voice tokens: {reg_stats['unmatched_tokens']}")

        passed = len(failures) == 0
        metrics = {
            "speakers_total": total_speakers,
            "speakers_breakdown": spk_breakdown,
            "prompts_total": total_prompts,
            "bonafide_masters_total": total_bonafide,
            "demand_tracks": len(bg_pools["demand"]),
            "video_stem_tracks": len(bg_pools["video_stems"]),
            "cloned_profiles": cloned_cnt,
            "designed_profiles": designed_cnt,
            "unmatched_tokens": reg_stats["unmatched_tokens"],
            "curation_stats": curation_stats,
            "failures": failures,
        }
        db.record_gate("G1", passed=passed, metrics=metrics)

    return P1Result(passed=passed, metrics=metrics, failures=failures)
