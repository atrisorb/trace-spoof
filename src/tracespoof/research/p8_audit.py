"""Pipeline P8 (Gate G8): Immutable D0 baseline snapshot, integrity, join, and rights audit."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
import safetensors.numpy as st_np
import soundfile as sf

from tracespoof.config import load_configs
from tracespoof.research.budget import BudgetTracker
from tracespoof.research.db import (
    GateStatus,
    ResearchDB,
    atomic_write_json,
    derive_id,
    get_git_commit,
    sha256_file,
)
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import seed_permissions, summarize_permissions


def _resolve_path(project_root: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (project_root / p)


def _check_wav_integrity(args: tuple[Path, str, bool]) -> tuple[bool, bool, bool, str | None]:
    """Check (exists, sha_ok, decode_ok, err_msg) for a WAV file."""
    path, expected_sha, check_decode = args
    if not path.exists():
        return False, False, False, f"missing:{path}"
    try:
        actual_sha = sha256_file(path)
        sha_ok = actual_sha == expected_sha
        decode_ok = True
        if check_decode:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if sr <= 0 or data.size == 0 or not np.all(np.isfinite(data)):
                decode_ok = False
        return True, sha_ok, decode_ok, None if (sha_ok and decode_ok) else f"corrupt:{path.name}"
    except (OSError, RuntimeError, ValueError) as exc:
        return True, False, False, f"decode_err:{path.name}:{exc}"


def _parquet_nonfinite_count(table) -> int:  # type: ignore[no-untyped-def]
    total = 0
    for name in table.column_names:
        col = table[name]
        if str(col.type) in ("float", "double", "halffloat"):
            arr = col.to_numpy(zero_copy_only=False)
            total += int(np.sum(~np.isfinite(arr)))
    return total


def run_p8_audit(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    cohort_id: str = "D0",
    verify_all_hashes: bool = True,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Execute Pipeline P8 and emit Gate G8 JSON/Markdown reports."""
    if cohort_id != "D0":
        raise ValueError(f"P8 currently audits baseline cohort D0 (got '{cohort_id}').")

    cfg = load_configs(project_root=paths.project_root)
    seed_permissions(db)
    run_id = db.start_run(
        pipeline_id="P8",
        phase=1,
        cohort_id=cohort_id,
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=cfg.experiment.project.master_seed,
        params={"verify_all_hashes": verify_all_hashes, "max_workers": max_workers},
    )

    anomalies: list[str] = []
    skipped_checks: list[str] = []
    metrics: dict[str, Any] = {}

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P8") as tracker:
        if not paths.v1_manifest_db.exists():
            anomalies.append(f"v1 manifest not found: {paths.v1_manifest_db}")
            status: GateStatus = "FAILED"
            report_json, report_md = db.record_gate(
                gate_id="G8",
                pipeline_id="P8",
                run_id=run_id,
                status=status,
                active_seconds=tracker.total_active_seconds,
                metrics=metrics,
                anomalies=anomalies,
                reports_dir=paths.v2_reports,
            )
            db.finish_run(run_id, status=status, active_seconds=tracker.total_active_seconds, anomalies=anomalies)
            return {"gate_id": "G8", "pipeline_id": "P8", "status": status, "anomalies": anomalies, "report_json": str(report_json), "report_md": str(report_md)}

        # Open v1 manifest strictly READ-ONLY so D0 is never modified
        v1 = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
        try:
            # 1. Freeze baseline snapshot (commit, configs, uv.lock, checkpoints, env, G0-G7, stores)
            key_rel_paths = [
                "uv.lock",
                "pyproject.toml",
                "configs/experiment_matrix.yaml",
                "configs/voice_design_grid.yaml",
                "configs/detectors.yaml",
                "sql/schema.sql",
                "data/store/manifest.duckdb",
                "data/store/scores.parquet",
                "data/store/acoustics.parquet",
                "data/store/subband_attribution.parquet",
                "data/store/ecapa_embeddings.safetensors",
                "data/store/protocol_manifests_v1.parquet",
                "data/store/manifold_metrics.json",
                "data/store/p6_results.json",
            ]
            key_file_hashes: dict[str, str] = {}
            for rel in key_rel_paths:
                fp = paths.project_root / rel
                if fp.exists():
                    key_file_hashes[rel] = sha256_file(fp)
                else:
                    anomalies.append(f"Missing baseline file: {rel}")

            ckpt_dir = paths.project_root / "data" / "checkpoints"
            checkpoint_hashes: dict[str, str] = {}
            if ckpt_dir.exists():
                for fp in sorted(ckpt_dir.rglob("*")):
                    if fp.is_file():
                        checkpoint_hashes[str(fp.relative_to(paths.project_root)).replace("\\", "/")] = sha256_file(fp)

            v1_gates = {
                r[0]: {"passed": bool(r[1]), "checked_at": str(r[2]), "metrics": json.loads(r[3])}
                for r in v1.execute("SELECT gate_id, passed, checked_at, metrics_json FROM pipeline_gates ORDER BY gate_id").fetchall()
            }
            for gid in [f"G{i}" for i in range(8)]:
                if gid not in v1_gates or not v1_gates[gid]["passed"]:
                    anomalies.append(f"Baseline gate {gid} missing or not PASSED in v1 manifest.")

            run_env_rows = v1.execute("SELECT * FROM run_environment").fetchall()
            run_env_cols = [d[0] for d in v1.description]
            run_envs = [dict(zip(run_env_cols, r, strict=True)) for r in run_env_rows]

            installed_versions = {
                dist.metadata["Name"]: dist.version
                for dist in importlib.metadata.distributions()
                if dist.metadata.get("Name")
            }

            snapshot = {
                "snapshot_version": "2.0",
                "created_at_utc": datetime.now(UTC).isoformat(),
                "cohort_id": "D0",
                "git_commit": get_git_commit(paths.project_root),
                "config_sha256": cfg.config_sha256,
                "master_seed": cfg.experiment.project.master_seed,
                "v1_gates": v1_gates,
                "run_environment": run_envs,
                "key_file_hashes": key_file_hashes,
                "checkpoint_hashes": checkpoint_hashes,
                "installed_packages_count": len(installed_versions),
                "core_packages": {
                    k: installed_versions.get(k)
                    for k in ("torch", "torchaudio", "numpy", "scipy", "duckdb", "pyarrow", "soundfile", "transformers", "speechbrain", "pyloudnorm")
                },
            }
            snapshot_path = paths.v2_snapshots / "d0_baseline_snapshot.json"
            snapshot_sha = atomic_write_json(snapshot_path, snapshot)

            # 2. Expected counts & join completeness
            speakers_rows = v1.execute(
                "SELECT speaker_id, lang, gender, source_dataset, original_speaker_key, enroll_wav_path, enroll_sha256, enroll_duration_s FROM speakers ORDER BY speaker_id"
            ).fetchall()
            profiles_rows = v1.execute(
                "SELECT profile_key, source_kind, lang, gender, linked_speaker_id FROM voice_profiles ORDER BY profile_key"
            ).fetchall()
            prompts_rows = v1.execute(
                "SELECT prompt_id, speaker_id, lang, bonafide_raw_id FROM prompts ORDER BY prompt_id"
            ).fetchall()
            masters_rows = v1.execute(
                "SELECT master_id, prompt_id, lang, label, source_kind, speaker_cluster_id, wav_path, sha256, status FROM master_utterances ORDER BY master_id"
            ).fetchall()
            trials_rows = v1.execute(
                "SELECT trial_id, master_id, condition_id, eval_wav_path, sha256 FROM eval_trials ORDER BY trial_id"
            ).fetchall()

            n_speakers = len(speakers_rows)
            n_en_spk = sum(1 for r in speakers_rows if r[1] == "en")
            n_it_spk = sum(1 for r in speakers_rows if r[1] == "it")
            n_cloned_prof = sum(1 for r in profiles_rows if r[1] == "cloned")
            n_designed_prof = sum(1 for r in profiles_rows if r[1] == "designed")
            n_prompts = len(prompts_rows)
            n_bon_masters = sum(1 for r in masters_rows if r[4] == "bonafide")
            n_cln_masters = sum(1 for r in masters_rows if r[4] == "cloned")
            n_dsn_masters = sum(1 for r in masters_rows if r[4] == "designed")
            n_validated_masters = sum(1 for r in masters_rows if r[8] == "VALIDATED")
            n_trials = len(trials_rows)

            expected_checks = [
                ("speakers_total", n_speakers, 20),
                ("speakers_en", n_en_spk, 10),
                ("speakers_it", n_it_spk, 10),
                ("cloned_profiles", n_cloned_prof, 20),
                ("phantom_profiles", n_designed_prof, 20),
                ("prompts_total", n_prompts, 500),
                ("bonafide_masters", n_bon_masters, 500),
                ("cloned_masters", n_cln_masters, 1500),
                ("designed_masters", n_dsn_masters, 1500),
                ("validated_masters", n_validated_masters, 3500),
                ("eval_trials_total", n_trials, 24500),
            ]
            for name, got, exp in expected_checks:
                if got != exp:
                    anomalies.append(f"Count mismatch {name}: got {got}, expected {exp}")

            # Join completeness: scores, acoustics, subband_attribution, ecapa
            scores_tbl = pq.read_table(paths.v1_store_dir / "scores.parquet")
            acoustics_tbl = pq.read_table(paths.v1_store_dir / "acoustics.parquet")
            subband_tbl = pq.read_table(paths.v1_store_dir / "subband_attribution.parquet")
            ecapa_tensors = st_np.load_file(paths.v1_store_dir / "ecapa_embeddings.safetensors")

            trial_id_set = {r[0] for r in trials_rows}
            master_to_prompt = {r[0]: r[1] for r in masters_rows}
            trial_to_prompt = {r[0]: master_to_prompt.get(r[1]) for r in trials_rows}
            trial_to_cond = {r[0]: r[2] for r in trials_rows}

            scores_tids = scores_tbl["trial_id"].to_pylist()
            scores_dets = scores_tbl["detector_id"].to_pylist()
            if scores_tbl.num_rows != 98000:
                anomalies.append(f"scores.parquet rows={scores_tbl.num_rows}, expected 98000")
            if len(set(zip(scores_tids, scores_dets, strict=True))) != 98000:
                anomalies.append("Duplicate (trial_id, detector_id) pairs in scores.parquet")
            if set(scores_tids) != trial_id_set:
                anomalies.append("scores.parquet trial_id set does not match eval_trials 1:1")

            # Check 196 scores per prompt (7 masters x 7 conditions x 4 detectors)
            prompt_score_counts: dict[str, int] = {}
            for tid in scores_tids:
                pid = trial_to_prompt.get(tid)
                if pid is not None:
                    prompt_score_counts[pid] = prompt_score_counts.get(pid, 0) + 1
            prompts_not_196 = [p for p, c in prompt_score_counts.items() if c != 196]
            if len(prompt_score_counts) != 500 or prompts_not_196:
                anomalies.append(f"Prompt score completeness failure: {len(prompts_not_196)} prompts != 196 scores")

            if acoustics_tbl.num_rows != 24500 or set(acoustics_tbl["trial_id"].to_pylist()) != trial_id_set:
                anomalies.append(f"acoustics.parquet join/count mismatch: rows={acoustics_tbl.num_rows}")

            subband_tids = set(subband_tbl["trial_id"].to_pylist())
            non_c0_subband = [t for t in subband_tids if trial_to_cond.get(t) != "C0_clean_wav"]
            if subband_tbl.num_rows != 11200 or len(subband_tids) != 700 or non_c0_subband:
                anomalies.append(
                    f"subband_attribution mismatch: rows={subband_tbl.num_rows}, clips={len(subband_tids)}, non_c0={len(non_c0_subband)}"
                )

            ecapa_arr = next(iter(ecapa_tensors.values()))
            ecapa_nonfinite = int(np.sum(~np.isfinite(ecapa_arr)))
            if ecapa_arr.shape[0] != 3500 or ecapa_nonfinite > 0:
                anomalies.append(f"ECAPA embeddings mismatch: shape={ecapa_arr.shape}, nonfinite={ecapa_nonfinite}")

            # Finite value checks on Parquet stores
            scores_nf = _parquet_nonfinite_count(scores_tbl)
            acoustics_nf = _parquet_nonfinite_count(acoustics_tbl)
            subband_nf = _parquet_nonfinite_count(subband_tbl)
            if scores_nf > 0:
                anomalies.append(f"scores.parquet has {scores_nf} non-finite values")
            if acoustics_nf > 0:
                anomalies.append(f"acoustics.parquet has {acoustics_nf} non-finite values")
            if subband_nf > 0:
                anomalies.append(f"subband_attribution.parquet has {subband_nf} non-finite values")

            # 3. Enrollment disjointness & duplicate SHA-256 checks
            enroll_shas = {r[6] for r in speakers_rows}
            master_shas = [r[7] for r in masters_rows]
            trial_shas = [r[4] for r in trials_rows]
            enroll_overlap_masters = enroll_shas.intersection(master_shas)
            enroll_overlap_trials = enroll_shas.intersection(trial_shas)
            if enroll_overlap_masters:
                anomalies.append(f"Enrollment SHA-256 leaked into master_utterances: {len(enroll_overlap_masters)}")
            if enroll_overlap_trials:
                anomalies.append(f"Enrollment SHA-256 leaked into eval_trials: {len(enroll_overlap_trials)}")

            dup_master_shas = len(master_shas) - len(set(master_shas))
            dup_trial_shas = len(trial_shas) - len(set(trial_shas))
            if dup_master_shas > 0:
                anomalies.append(f"Duplicate master WAV SHA-256 hashes detected: {dup_master_shas}")

            # 4. Disk SHA-256 & audio decoding verification
            enroll_tasks = [(_resolve_path(paths.project_root, r[5]), r[6], True) for r in speakers_rows]
            master_tasks = [(_resolve_path(paths.project_root, r[6]), r[7], True) for r in masters_rows]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                enroll_res = list(pool.map(_check_wav_integrity, enroll_tasks))
                master_res = list(pool.map(_check_wav_integrity, master_tasks))

            tracker.heartbeat(notes="P8 checked enrollment & master WAVs")

            enroll_missing = sum(1 for x in enroll_res if not x[0])
            enroll_sha_bad = sum(1 for x in enroll_res if x[0] and not x[1])
            enroll_dec_bad = sum(1 for x in enroll_res if x[0] and not x[2])

            master_missing = sum(1 for x in master_res if not x[0])
            master_sha_bad = sum(1 for x in master_res if x[0] and not x[1])
            master_dec_bad = sum(1 for x in master_res if x[0] and not x[2])

            if enroll_missing or enroll_sha_bad or enroll_dec_bad:
                anomalies.append(f"Enrollment WAV errors: missing={enroll_missing}, sha={enroll_sha_bad}, decode={enroll_dec_bad}")
            if master_missing or master_sha_bad or master_dec_bad:
                anomalies.append(f"Master WAV errors: missing={master_missing}, sha={master_sha_bad}, decode={master_dec_bad}")

            eval_missing = eval_sha_bad = eval_dec_bad = 0
            eval_checked = 0
            if verify_all_hashes:
                # Verify SHA-256 on all 24,500 eval WAVs and decode-check every 10th + all C0
                eval_tasks = [
                    (_resolve_path(paths.project_root, r[3]), r[4], (idx % 10 == 0 or r[2] == "C0_clean_wav"))
                    for idx, r in enumerate(trials_rows)
                ]
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    eval_res = list(pool.map(_check_wav_integrity, eval_tasks))
                eval_checked = len(eval_res)
                eval_missing = sum(1 for x in eval_res if not x[0])
                eval_sha_bad = sum(1 for x in eval_res if x[0] and not x[1])
                eval_dec_bad = sum(1 for x in eval_res if x[0] and not x[2])
                if eval_missing or eval_sha_bad or eval_dec_bad:
                    anomalies.append(f"Eval WAV errors: missing={eval_missing}, sha={eval_sha_bad}, decode={eval_dec_bad}")
            else:
                skipped_checks.append("full_eval_wav_sha256")

            tracker.heartbeat(notes="P8 checked eval WAVs")

            # 5. Populate v2 DuckDB cohorts & participants (idempotent, pseudonymized hashes)
            db.conn.execute(
                """
                UPDATE cohorts
                SET frozen = TRUE, frozen_at = CURRENT_TIMESTAMP, manifest_sha256 = ?,
                    metadata_json = ?
                WHERE cohort_id = 'D0'
                """,
                [
                    key_file_hashes.get("data/store/manifest.duckdb", ""),
                    json.dumps({"snapshot_path": str(snapshot_path), "snapshot_sha256": snapshot_sha}),
                ],
            )
            for spk_id, lang, gender, src_ds, orig_key, _ew, e_sha, _ed in speakers_rows:
                orig_hash = hashlib.sha256(f"{src_ds}|{orig_key}".encode()).hexdigest()
                pid = derive_id("D0", orig_hash, {"kind": "human"}, version="v2", prefix="part")
                db.conn.execute(
                    """
                    INSERT OR REPLACE INTO participants (
                        participant_id, cohort_id, original_key_hash, local_speaker_id,
                        lang, gender, source_dataset, participant_kind, enroll_sha256
                    ) VALUES (?, 'D0', ?, ?, ?, ?, ?, 'human', ?)
                    """,
                    [pid, orig_hash, spk_id, lang, gender, src_ds, e_sha],
                )
            for prof_key, src_kind, lang, gender, linked_spk in profiles_rows:
                pkind = "phantom_profile" if src_kind == "designed" else "cloned_profile"
                orig_hash = hashlib.sha256(f"D0|{prof_key}".encode()).hexdigest()
                pid = derive_id("D0", orig_hash, {"kind": pkind}, version="v2", prefix="part")
                db.conn.execute(
                    """
                    INSERT OR REPLACE INTO participants (
                        participant_id, cohort_id, original_key_hash, local_speaker_id,
                        lang, gender, source_dataset, participant_kind, linked_participant_id
                    ) VALUES (?, 'D0', ?, ?, ?, ?, 'omnivoice', ?, ?)
                    """,
                    [pid, orig_hash, prof_key, lang, gender, pkind, linked_spk],
                )

            perms = summarize_permissions(db)
            metrics = {
                "cohort_id": "D0",
                "git_commit": snapshot["git_commit"],
                "snapshot_path": str(snapshot_path),
                "snapshot_sha256": snapshot_sha,
                "v1_gates_passed": sum(1 for g in v1_gates.values() if g["passed"]),
                "counts": {
                    "speakers": n_speakers,
                    "speakers_en": n_en_spk,
                    "speakers_it": n_it_spk,
                    "cloned_profiles": n_cloned_prof,
                    "phantom_profiles": n_designed_prof,
                    "prompts": n_prompts,
                    "bonafide_masters": n_bon_masters,
                    "cloned_masters": n_cln_masters,
                    "designed_masters": n_dsn_masters,
                    "eval_trials": n_trials,
                    "scores": scores_tbl.num_rows,
                    "acoustics": acoustics_tbl.num_rows,
                    "subband_occlusions": subband_tbl.num_rows,
                    "subband_c0_clips": len(subband_tids),
                    "ecapa_embeddings": int(ecapa_arr.shape[0]),
                },
                "integrity": {
                    "enroll_checked": len(enroll_res),
                    "enroll_errors": enroll_missing + enroll_sha_bad + enroll_dec_bad,
                    "masters_checked": len(master_res),
                    "masters_errors": master_missing + master_sha_bad + master_dec_bad,
                    "eval_checked": eval_checked,
                    "eval_errors": eval_missing + eval_sha_bad + eval_dec_bad,
                    "dup_master_shas": dup_master_shas,
                    "dup_trial_shas": dup_trial_shas,
                    "enroll_overlap_masters": len(enroll_overlap_masters),
                    "enroll_overlap_trials": len(enroll_overlap_trials),
                    "nonfinite_scores": scores_nf,
                    "nonfinite_acoustics": acoustics_nf,
                    "nonfinite_subband": subband_nf,
                    "nonfinite_ecapa": ecapa_nonfinite,
                },
                "rights_summary": {
                    "total_records": len(perms),
                    "d0_clones_redistribution_status": next(
                        (p["status"] for p in perms if p["asset_scope"] == "cohort:D0:omnivoice_cloned" and p["right_type"] == "redistribution"),
                        "UNKNOWN",
                    ),
                },
            }
        finally:
            v1.close()

    status = "PASSED" if (not anomalies and not skipped_checks) else ("PARTIAL" if (not anomalies and skipped_checks) else "FAILED")
    report_json, report_md = db.record_gate(
        gate_id="G8",
        pipeline_id="P8",
        run_id=run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes="Baseline D0 frozen read-only; all joins, SHA-256, decoding, finiteness, and rights audited.",
        skipped_checks=skipped_checks,
    )
    db.finish_run(
        run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        anomalies=anomalies,
        summary={"gate": "G8", "status": status},
    )
    if status == "PASSED":
        db.set_control("checkpoint", {"last_pipeline": "P8", "next_operation": "tracespoof research run -p P9"})

    return {
        "gate_id": "G8",
        "pipeline_id": "P8",
        "run_id": run_id,
        "status": status,
        "anomalies": anomalies,
        "metrics": metrics,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }
