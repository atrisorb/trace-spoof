"""Pipeline P4: Multi-Architecture Detector Zoo Inference (GPU Stage C) & Gate G4."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

from tracespoof.config import load_configs
from tracespoof.db import ManifestDB
from tracespoof.detectors.framing import extract_deterministic_crops
from tracespoof.detectors.zoo import BaseTorchDetector, build_detector

console = Console()

EMBED_CONDITIONS = ("C0_clean_wav", "C4b_wild05_opus32")


@dataclass(frozen=True)
class P4Result:
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]


def check_vram_guard(min_free_vram_mib: int) -> tuple[str, int]:
    """Verify CUDA availability and free VRAM >= min_free_vram_mib (4 GB Isolation Rule)."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available for Pipeline P4 (GPU Stage C). "
            "Check PyTorch CUDA installation."
        )
    free_b, total_b = torch.cuda.mem_get_info()
    free_mib = int(free_b // (1024 * 1024))
    total_mib = int(total_b // (1024 * 1024))
    if free_mib < min_free_vram_mib:
        raise RuntimeError(
            f"GPU Stage C VRAM guard failed: only {free_mib} MiB free of {total_mib} MiB "
            f"(required >= {min_free_vram_mib} MiB). Close VoiceStudio or other GPU apps first."
        )
    return "cuda", free_mib


def _load_calibration_batches(
    trials: list[tuple[Any, ...]],
    root: Path,
    *,
    sr: int,
    window_samples: int,
    n_per_class: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a balanced mini-batch of EN C0_clean_wav bonafide and spoof crops for polarity check."""
    bon_crops: list[np.ndarray] = []
    spf_crops: list[np.ndarray] = []
    for _tid, _mid, cid, lang, label, rel_path in trials:
        if cid != "C0_clean_wav" or lang != "en":
            continue
        if label == "bonafide" and len(bon_crops) < n_per_class:
            wav, _ = sf.read(str(root / rel_path), dtype="float32")
            bon_crops.append(extract_deterministic_crops(wav, sr=sr, window_samples=window_samples, multi_crop_eval=1)[0])
        elif label == "spoof" and len(spf_crops) < n_per_class:
            wav, _ = sf.read(str(root / rel_path), dtype="float32")
            spf_crops.append(extract_deterministic_crops(wav, sr=sr, window_samples=window_samples, multi_crop_eval=1)[0])
        if len(bon_crops) >= n_per_class and len(spf_crops) >= n_per_class:
            break
    return np.stack(bon_crops, axis=0), np.stack(spf_crops, axis=0)


def _score_single_detector(
    detector: BaseTorchDetector,
    trials: list[tuple[Any, ...]],
    root: Path,
    *,
    sr: int,
    window_samples: int,
    multi_crop_eval: int,
    batch_size: int,
    shard_parquet: Path,
    shard_emb: Path,
) -> dict[str, Any]:
    """Run deterministic multi-crop inference for one detector across all trials."""
    bon_cal, spf_cal = _load_calibration_batches(
        trials, root, sr=sr, window_samples=window_samples
    )
    cal_info = detector.calibrate_polarity(bon_cal, spf_cal)
    console.print(
        f"  [green]{detector.detector_id} calibration:[/green] "
        f"sign={cal_info['polarity_sign']:+.0f}, "
        f"bonafide_mean={cal_info['bonafide_mean_llr']:.3f}, "
        f"spoof_mean={cal_info['spoof_mean_llr']:.3f}"
    )

    trial_ids: list[str] = []
    llr_scores: list[float] = []
    crop_counts: list[int] = []
    inf_ms_list: list[float] = []

    emb_c0: list[np.ndarray] = []
    emb_c4b: list[np.ndarray] = []

    # Process trials in small groups so crop batches saturate GPU without excess RAM
    crop_buf: list[np.ndarray] = []
    meta_buf: list[tuple[str, str, int, bool]] = []  # (trial_id, cond_id, n_crops, want_emb)

    def _flush() -> None:
        if not crop_buf:
            return
        all_crops = np.concatenate(crop_buf, axis=0)
        n_total = all_crops.shape[0]
        t0 = time.perf_counter()

        def _safe_infer(batch_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            try:
                return detector.score_and_embed_batch(batch_arr)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_arr.shape[0] <= 1:
                    raise
                mid = batch_arr.shape[0] // 2
                l1, e1 = _safe_infer(batch_arr[:mid])
                l2, e2 = _safe_infer(batch_arr[mid:])
                return np.concatenate([l1, l2], axis=0), np.concatenate([e1, e2], axis=0)

        llr_parts: list[np.ndarray] = []
        emb_parts: list[np.ndarray] = []
        for start in range(0, n_total, batch_size):
            batch = all_crops[start : start + batch_size]
            b_llr, b_emb = _safe_infer(batch)
            llr_parts.append(b_llr)
            emb_parts.append(b_emb)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        all_llr = np.concatenate(llr_parts, axis=0)
        all_emb = np.concatenate(emb_parts, axis=0)
        ms_per_crop = elapsed_ms / max(n_total, 1)

        offset = 0
        for tid, cid, nc, want_emb in meta_buf:
            sl_llr = all_llr[offset : offset + nc]
            trial_ids.append(tid)
            llr_scores.append(float(np.mean(sl_llr)))
            crop_counts.append(nc)
            inf_ms_list.append(round(ms_per_crop * nc, 3))
            if want_emb:
                mean_emb = np.mean(all_emb[offset : offset + nc], axis=0).astype(np.float16)
                if cid == "C0_clean_wav":
                    emb_c0.append(mean_emb)
                elif cid == "C4b_wild05_opus32":
                    emb_c4b.append(mean_emb)
            offset += nc

        crop_buf.clear()
        meta_buf.clear()

    t_start = time.perf_counter()
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        p_task = progress.add_task(f"Inferring {detector.detector_id}", total=len(trials))
        for idx, (tid, _mid, cid, _lang, _label, rel_path) in enumerate(trials, start=1):
            wav, _ = sf.read(str(root / rel_path), dtype="float32")
            crops = extract_deterministic_crops(
                wav,
                sr=sr,
                window_samples=window_samples,
                multi_crop_eval=multi_crop_eval,
            )
            crop_buf.append(crops)
            meta_buf.append((tid, cid, int(crops.shape[0]), cid in EMBED_CONDITIONS))
            if sum(m[2] for m in meta_buf) >= batch_size * 4:
                _flush()
            progress.advance(p_task)
            if idx % 2500 == 0 or idx == len(trials):
                elapsed = max(time.perf_counter() - t_start, 1e-3)
                rate = idx / elapsed
                eta_min = (len(trials) - idx) / max(rate, 1e-3) / 60.0
                console.print(
                    f"  [{detector.detector_id}] {idx}/{len(trials)} "
                    f"({rate:.1f} trials/s, ETA {eta_min:.1f} min)"
                )
        _flush()

    table = pa.table(
        {
            "trial_id": pa.array(trial_ids, type=pa.string()),
            "detector_id": pa.array([detector.detector_id] * len(trial_ids), type=pa.string()),
            "llr_score": pa.array(llr_scores, type=pa.float32()),
            "n_crops": pa.array(crop_counts, type=pa.int16()),
            "inference_ms": pa.array(inf_ms_list, type=pa.float32()),
        }
    )
    shard_parquet.parent.mkdir(parents=True, exist_ok=True)
    part_pq = shard_parquet.with_suffix(".parquet.part")
    pq.write_table(table, part_pq)
    part_pq.replace(shard_parquet)

    emb_tensors: dict[str, np.ndarray] = {}
    if emb_c0:
        emb_tensors[f"{detector.detector_id}__C0_clean_wav"] = np.stack(emb_c0, axis=0)
    if emb_c4b:
        emb_tensors[f"{detector.detector_id}__C4b_wild05_opus32"] = np.stack(emb_c4b, axis=0)
    if emb_tensors:
        part_emb = shard_emb.with_suffix(".safetensors.part")
        save_safetensors(emb_tensors, str(part_emb))
        part_emb.replace(shard_emb)

    return {
        "calibration": cal_info,
        "rows": len(trial_ids),
        "c0_embeddings": len(emb_c0),
        "c4b_embeddings": len(emb_c4b),
    }


def _verify_gate_g4(
    scores_path: Path,
    db: ManifestDB,
    detector_ids: list[str],
    expected_trials_per_det: int,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Verify Gate G4: 98,000 finite scores and positive bonafide separation on EN C0."""
    failures: list[str] = []
    if not scores_path.exists():
        return False, {"total_scores": 0}, ["data/store/scores.parquet missing"]

    tbl = pq.read_table(scores_path)
    total_rows = tbl.num_rows
    expected_total = expected_trials_per_det * len(detector_ids)

    scores_np = tbl["llr_score"].to_numpy(zero_copy_only=False)
    nan_count = int(np.sum(~np.isfinite(scores_np)))

    if total_rows != expected_total:
        failures.append(f"Expected {expected_total} total scores, found {total_rows}")
    if nan_count > 0:
        failures.append(f"Found {nan_count} NaN/Inf LLR scores in scores.parquet")

    # Sanity check on EN C0_clean_wav separation via DuckDB direct Parquet join
    sep_rows = db.conn.execute(
        f"""
        SELECT
            s.detector_id,
            AVG(CASE WHEN e.label = 'bonafide' THEN s.llr_score END) AS bon_mean,
            AVG(CASE WHEN e.label = 'spoof' THEN s.llr_score END) AS spf_mean,
            COUNT(*) AS cnt
        FROM read_parquet('{scores_path.as_posix()}') s
        JOIN eval_trials e ON e.trial_id = s.trial_id
        WHERE e.condition_id = 'C0_clean_wav' AND e.lang = 'en'
        GROUP BY s.detector_id
        ORDER BY s.detector_id
        """
    ).fetchall()

    c0_en_sanity: dict[str, dict[str, float]] = {}
    for det_id, bon_m, spf_m, cnt in sep_rows:
        bon_f = float(bon_m) if bon_m is not None else float("nan")
        spf_f = float(spf_m) if spf_m is not None else float("nan")
        c0_en_sanity[det_id] = {
            "bonafide_mean_llr": round(bon_f, 4),
            "spoof_mean_llr": round(spf_f, 4),
            "delta_llr": round(bon_f - spf_f, 4),
            "n_trials": int(cnt),
        }
        if not np.isfinite(bon_f) or not np.isfinite(spf_f) or bon_f <= spf_f:
            failures.append(
                f"Detector {det_id} failed EN C0 polarity sanity: "
                f"bonafide_mean={bon_f:.4f} <= spoof_mean={spf_f:.4f}"
            )

    metrics = {
        "total_scores": total_rows,
        "expected_total": expected_total,
        "nan_or_inf_count": nan_count,
        "c0_en_sanity": c0_en_sanity,
    }
    return len(failures) == 0, metrics, failures


def run_p4(
    project_root: Path | None = None,
    experiment_config: Path | None = None,
    *,
    only_detector: str | None = None,
) -> P4Result:
    """Execute Pipeline P4 (sequential per-detector GPU Stage C) and verify Gate G4."""
    root = (project_root or Path.cwd()).resolve()
    cfg = load_configs(project_root=root, experiment_config=experiment_config)
    db_path = root / "data" / "store" / "manifest.duckdb"
    hw = cfg.detectors.hardware_guard
    det_map = cfg.detectors.detectors

    if only_detector is not None and only_detector not in det_map:
        raise ValueError(f"Unknown detector '{only_detector}'. Available: {list(det_map)}")

    target_detectors = [only_detector] if only_detector else list(det_map.keys())
    device, free_vram_mib = check_vram_guard(hw.min_free_vram_mib)
    console.print(
        f"[cyan]P4 Hardware Guard OK: device={device}, free_vram={free_vram_mib} MiB "
        f"(min {hw.min_free_vram_mib} MiB)[/cyan]"
    )

    store_dir = root / "data" / "store"
    with ManifestDB(db_path) as db:
        db.require_gate("G3")
        trials = db.conn.execute(
            """
            SELECT trial_id, master_id, condition_id, lang, label, eval_wav_path
            FROM eval_trials
            ORDER BY trial_id
            """
        ).fetchall()

        per_detector_stats: dict[str, Any] = {}
        for det_id in target_detectors:
            entry = det_map[det_id]
            shard_pq = store_dir / f"scores_{det_id}.parquet"
            shard_emb = store_dir / f"emb_{det_id}.safetensors"

            if shard_pq.exists() and shard_emb.exists():
                existing_rows = pq.read_metadata(shard_pq).num_rows
                if existing_rows == len(trials):
                    console.print(
                        f"[green]P4: Skipping {det_id} (already complete: {existing_rows} rows)[/green]"
                    )
                    per_detector_stats[det_id] = {"skipped": True, "rows": existing_rows}
                    continue

            console.print(
                f"[bold cyan]P4: Loading {det_id} ({entry.family}, precision={entry.precision}, "
                f"batch_size={entry.batch_size})...[/bold cyan]"
            )
            detector = build_detector(det_id, entry, root)
            try:
                detector.load(device)
                per_detector_stats[det_id] = _score_single_detector(
                    detector,
                    trials,
                    root,
                    sr=hw.sample_rate_hz,
                    window_samples=hw.window_samples,
                    multi_crop_eval=hw.multi_crop_eval,
                    batch_size=entry.batch_size,
                    shard_parquet=shard_pq,
                    shard_emb=shard_emb,
                )
            finally:
                detector.unload()

        # Consolidate all completed shards into scores.parquet & embeddings.safetensors
        all_det_ids = list(det_map.keys())
        shard_tables = []
        merged_embs: dict[str, np.ndarray] = {}
        for det_id in all_det_ids:
            spq = store_dir / f"scores_{det_id}.parquet"
            semb = store_dir / f"emb_{det_id}.safetensors"
            if spq.exists():
                shard_tables.append(pq.read_table(spq))
            if semb.exists():
                merged_embs.update(load_safetensors(str(semb)))

        scores_path = store_dir / "scores.parquet"
        if shard_tables:
            merged_tbl = pa.concat_tables(shard_tables)
            part_all = scores_path.with_suffix(".parquet.part")
            pq.write_table(merged_tbl, part_all)
            part_all.replace(scores_path)

        if merged_embs:
            emb_path = store_dir / "embeddings.safetensors"
            part_emb_all = emb_path.with_suffix(".safetensors.part")
            save_safetensors(merged_embs, str(part_emb_all))
            part_emb_all.replace(emb_path)
            # Save aligned trial_id index for embeddings
            c0_ids = [t[0] for t in trials if t[2] == "C0_clean_wav"]
            c4b_ids = [t[0] for t in trials if t[2] == "C4b_wild05_opus32"]
            (store_dir / "embeddings_index.json").write_text(
                json.dumps({"C0_clean_wav": c0_ids, "C4b_wild05_opus32": c4b_ids}, indent=2),
                encoding="utf-8",
            )

        passed, g4_metrics, failures = _verify_gate_g4(
            scores_path, db, all_det_ids, expected_trials_per_det=len(trials)
        )
        metrics = {
            **g4_metrics,
            "free_vram_mib_at_start": free_vram_mib,
            "per_detector": per_detector_stats,
            "failures": failures,
        }
        db.record_gate("G4", passed=passed, metrics=metrics)

    return P4Result(passed=passed, metrics=metrics, failures=failures)
