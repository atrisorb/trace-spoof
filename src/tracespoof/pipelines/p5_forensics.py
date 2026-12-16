"""Pipeline P5: Mechanistic Acoustic, Spectral & Speaker-Manifold Forensics & Gate G5."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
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
from safetensors.numpy import save_file as save_safetensors

from tracespoof.config import load_configs
from tracespoof.db import ManifestDB
from tracespoof.detectors.framing import extract_deterministic_crops
from tracespoof.detectors.zoo import build_detector
from tracespoof.dsp.audio_io import deterministic_rank
from tracespoof.forensics.spectral import (
    FORENSIC_BANDS_HZ,
    extract_spectral_features,
    occlude_subband,
)
from tracespoof.pipelines.p4_inference import check_vram_guard

console = Console()


@dataclass(frozen=True)
class P5Result:
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]


def _extract_acoustics_worker(args: tuple[str, str, int]) -> dict[str, Any]:
    trial_id, abs_wav, sr = args
    wav, _ = sf.read(abs_wav, dtype="float32")
    feats = extract_spectral_features(wav, sr=sr)
    return {"trial_id": trial_id, **feats}


def _run_acoustics_stage(
    db: ManifestDB,
    root: Path,
    out_parquet: Path,
    *,
    sr: int = 16000,
    workers: int | None = None,
) -> int:
    """Compute Welch sub-band PSD and spectral forensics for all 24,500 eval_trials."""
    trials = db.conn.execute(
        "SELECT trial_id, eval_wav_path FROM eval_trials ORDER BY trial_id"
    ).fetchall()
    if out_parquet.exists() and pq.read_metadata(out_parquet).num_rows == len(trials):
        console.print(f"[green]P5.1: acoustics.parquet already complete ({len(trials)} rows)[/green]")
        return len(trials)

    n_workers = workers if workers and workers > 0 else max(1, min(os.cpu_count() or 4, 8))
    jobs = [(tid, str((root / rel).resolve()), sr) for tid, rel in trials]

    results: list[dict[str, Any]] = []
    with (
        ProcessPoolExecutor(max_workers=n_workers) as pool,
        Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress,
    ):
        p_task = progress.add_task("P5.1 Spectral Forensics (CPU)", total=len(jobs))
        for item in pool.map(_extract_acoustics_worker, jobs, chunksize=32):
            results.append(item)
            progress.advance(p_task)

    cols: dict[str, list[Any]] = {k: [r[k] for r in results] for k in results[0]}
    tbl = pa.table(cols)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    part = out_parquet.with_suffix(".parquet.part")
    pq.write_table(tbl, part)
    part.replace(out_parquet)
    return len(results)


def _run_subband_occlusion_stage(
    db: ManifestDB,
    cfg: Any,
    root: Path,
    out_parquet: Path,
    *,
    device: str,
    n_per_stratum: int = 100,
) -> int:
    """Counterfactual sub-band occlusion on 700 stratified C0 trials across all 4 detectors."""
    if out_parquet.exists():
        n_existing = pq.read_metadata(out_parquet).num_rows
        if n_existing > 0:
            console.print(
                f"[green]P5.2: subband_attribution.parquet already exists ({n_existing} rows)[/green]"
            )
            return n_existing

    seed = cfg.experiment.project.master_seed
    hw = cfg.detectors.hardware_guard
    det_map = cfg.detectors.detectors

    # Select 100 bonafide + 100 per (cloned|designed) x (8|16|32) = 700 stratified C0 trials
    c0_rows = db.conn.execute(
        """
        SELECT trial_id, source_kind, diffusion_steps, label, eval_wav_path
        FROM eval_trials
        WHERE condition_id = 'C0_clean_wav'
        ORDER BY trial_id
        """
    ).fetchall()

    by_stratum: dict[tuple[str, int], list[tuple[Any, ...]]] = {}
    for row in c0_rows:
        key = (str(row[1]), int(row[2]) if row[2] is not None else 0)
        by_stratum.setdefault(key, []).append(row)

    selected: list[tuple[Any, ...]] = []
    for _key, items in sorted(by_stratum.items()):
        ranked = sorted(items, key=lambda r: deterministic_rank(seed, f"occ:{r[0]}"))
        selected.extend(ranked[:n_per_stratum])

    # Load baseline LLR from scores.parquet
    scores_path = root / "data" / "store" / "scores.parquet"
    sel_ids = {r[0] for r in selected}
    base_scores: dict[tuple[str, str], float] = {}
    for det_id, tid, llr in db.conn.execute(
        f"SELECT detector_id, trial_id, llr_score FROM read_parquet('{scores_path.as_posix()}')"
    ).fetchall():
        if tid in sel_ids:
            base_scores[(det_id, tid)] = float(llr)

    # Preload selected waveforms once into RAM (~700 clips * 4s * 4B = ~45 MB)
    wav_cache: dict[str, np.ndarray] = {}
    for tid, _src, _steps, _lbl, rel in selected:
        wav, _ = sf.read(str(root / rel), dtype="float32")
        wav_cache[tid] = wav

    out_rows: list[dict[str, Any]] = []
    bands = list(FORENSIC_BANDS_HZ.keys())

    # Calibration batch for polarity
    bon_cal = np.stack(
        [
            extract_deterministic_crops(wav_cache[r[0]], sr=hw.sample_rate_hz, window_samples=hw.window_samples, multi_crop_eval=1)[0]
            for r in selected
            if r[3] == "bonafide"
        ][:12],
        axis=0,
    )
    spf_cal = np.stack(
        [
            extract_deterministic_crops(wav_cache[r[0]], sr=hw.sample_rate_hz, window_samples=hw.window_samples, multi_crop_eval=1)[0]
            for r in selected
            if r[3] == "spoof"
        ][:12],
        axis=0,
    )

    for det_id, entry in det_map.items():
        console.print(f"[cyan]P5.2: Sub-band causal occlusion for {det_id} ({len(selected)} clips x {len(bands)} bands)...[/cyan]")
        detector = build_detector(det_id, entry, root)
        try:
            detector.load(device)
            detector.calibrate_polarity(bon_cal, spf_cal)

            def _flush_occ(
                crops_list: list[np.ndarray],
                meta_list: list[tuple[str, str, int | None, str, int]],
                b_name: str,
                d_id: str,
                det: Any,
                bs: int,
            ) -> None:
                if not crops_list:
                    return
                all_c = np.concatenate(crops_list, axis=0)
                parts = [det.score_batch(all_c[i : i + bs]) for i in range(0, all_c.shape[0], bs)]
                all_s = np.concatenate(parts, axis=0)
                off = 0
                for tid, src, steps, lbl, nc in meta_list:
                    occ_llr = float(np.mean(all_s[off : off + nc]))
                    orig_llr = base_scores.get((d_id, tid), float("nan"))
                    out_rows.append(
                        {
                            "trial_id": tid,
                            "detector_id": d_id,
                            "band": b_name,
                            "source_kind": src,
                            "diffusion_steps": steps,
                            "label": lbl,
                            "orig_llr": round(orig_llr, 5),
                            "occluded_llr": round(occ_llr, 5),
                            "delta_llr": round(occ_llr - orig_llr, 5),
                        }
                    )
                    off += nc
                crops_list.clear()
                meta_list.clear()

            for band in bands:
                batch_crops: list[np.ndarray] = []
                batch_meta: list[tuple[str, str, int | None, str, int]] = []

                for tid, src, steps, lbl, _rel in selected:
                    occ_wav = occlude_subband(wav_cache[tid], band, sr=hw.sample_rate_hz)
                    crops = extract_deterministic_crops(
                        occ_wav,
                        sr=hw.sample_rate_hz,
                        window_samples=hw.window_samples,
                        multi_crop_eval=hw.multi_crop_eval,
                    )
                    batch_crops.append(crops)
                    batch_meta.append(
                        (
                            tid,
                            str(src),
                            int(steps) if steps is not None else None,
                            str(lbl),
                            int(crops.shape[0]),
                        )
                    )
                    if sum(m[4] for m in batch_meta) >= entry.batch_size * 4:
                        _flush_occ(batch_crops, batch_meta, band, det_id, detector, entry.batch_size)
                _flush_occ(batch_crops, batch_meta, band, det_id, detector, entry.batch_size)
        finally:
            detector.unload()

    cols = {k: [r[k] for r in out_rows] for k in out_rows[0]}
    tbl = pa.table(cols)
    part = out_parquet.with_suffix(".parquet.part")
    pq.write_table(tbl, part)
    part.replace(out_parquet)
    return len(out_rows)


def _run_ecapa_manifold_stage(
    db: ManifestDB,
    root: Path,
    emb_out: Path,
    metrics_out: Path,
    *,
    device: str,
) -> dict[str, Any]:
    """Extract 192-dim ECAPA-TDNN speaker embeddings on 3,500 C0 trials & compute manifold stats."""
    if emb_out.exists() and metrics_out.exists():
        console.print("[green]P5.3: ECAPA-TDNN manifold metrics already complete[/green]")
        return json.loads(metrics_out.read_text(encoding="utf-8"))

    from speechbrain.inference.speaker import EncoderClassifier

    savedir = root / "data" / "checkpoints" / "ecapa_voxceleb"
    savedir.mkdir(parents=True, exist_ok=True)
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(savedir),
        run_opts={"device": device},
    )

    c0_rows = db.conn.execute(
        """
        SELECT trial_id, master_id, source_kind, speaker_cluster_id, diffusion_steps, eval_wav_path
        FROM eval_trials
        WHERE condition_id = 'C0_clean_wav'
        ORDER BY trial_id
        """
    ).fetchall()

    embs: list[np.ndarray] = []
    with (
        torch.inference_mode(),
        Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress,
    ):
        p_task = progress.add_task("P5.3 ECAPA-TDNN Speaker Manifold", total=len(c0_rows))
        for _tid, _mid, _src, _spk, _steps, rel in c0_rows:
            wav, _ = sf.read(str(root / rel), dtype="float32")
            t_wav = torch.from_numpy(wav).unsqueeze(0).to(device)
            vec = classifier.encode_batch(t_wav).squeeze().detach().cpu().numpy().astype(np.float32)
            # L2 normalize for cosine similarity
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
            embs.append(vec)
            progress.advance(p_task)

    del classifier
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emb_mat = np.stack(embs, axis=0)  # (3500, 192)
    part_emb = emb_out.with_suffix(".safetensors.part")
    save_safetensors({"ecapa_c0": emb_mat}, str(part_emb))
    part_emb.replace(emb_out)

    # Compute manifold geometry metrics
    by_group: dict[tuple[str, str, int], list[np.ndarray]] = {}
    for idx, (_tid, _mid, src, spk, steps, _rel) in enumerate(c0_rows):
        by_group.setdefault((str(src), str(spk), int(steps) if steps is not None else 0), []).append(emb_mat[idx])

    # 1. Bonafide speaker centroids
    bon_centroids: dict[str, np.ndarray] = {}
    for (src, spk, _st), vecs in by_group.items():
        if src == "bonafide":
            c = np.mean(np.stack(vecs, axis=0), axis=0)
            bon_centroids[spk] = c / max(float(np.linalg.norm(c)), 1e-12)

    # 2. Cloning fidelity: cosine(bonafide_centroid(SPK_i), cloned(SPK_i, steps=k))
    cloning_fidelity: dict[str, float] = {}
    for step in (8, 16, 32):
        sims: list[float] = []
        for (src, spk, st), vecs in by_group.items():
            if src == "cloned" and st == step and spk in bon_centroids:
                c_bon = bon_centroids[spk]
                sims.extend(float(np.dot(v, c_bon)) for v in vecs)
        cloning_fidelity[f"steps_{step:02d}"] = round(float(np.mean(sims)), 4) if sims else 0.0

    # 3. Intra-profile Identity Tightness (mean pairwise cosine sim within each speaker cluster)
    tightness: dict[str, float] = {}
    for src_kind in ("bonafide", "cloned", "designed"):
        cluster_sims: list[float] = []
        for (src, _spk, _st), vecs in by_group.items():
            if src != src_kind or len(vecs) < 2:
                continue
            mat = np.stack(vecs, axis=0)
            sim_mat = mat @ mat.T
            iu = np.triu_indices(len(vecs), k=1)
            cluster_sims.append(float(np.mean(sim_mat[iu])))
        tightness[src_kind] = round(float(np.mean(cluster_sims)), 4) if cluster_sims else 0.0

    # 4. Phantom Speaker biological manifold distance (1 - max cosine sim to any human centroid)
    human_mat = np.stack(list(bon_centroids.values()), axis=0)  # (20, 192)
    phantom_dists: list[float] = []
    for (src, _spk, st), vecs in by_group.items():
        if src == "designed" and st == 32:
            c_dsn = np.mean(np.stack(vecs, axis=0), axis=0)
            c_dsn = c_dsn / max(float(np.linalg.norm(c_dsn)), 1e-12)
            max_sim = float(np.max(human_mat @ c_dsn))
            phantom_dists.append(1.0 - max_sim)

    manifold_stats = {
        "n_embeddings": int(emb_mat.shape[0]),
        "embedding_dim": int(emb_mat.shape[1]),
        "cloning_fidelity_cosine": cloning_fidelity,
        "intra_speaker_tightness_cosine": tightness,
        "phantom_nearest_human_cosine_dist_mean": round(float(np.mean(phantom_dists)), 4)
        if phantom_dists
        else 0.0,
        "phantom_nearest_human_cosine_dist_std": round(float(np.std(phantom_dists)), 4)
        if phantom_dists
        else 0.0,
    }
    metrics_out.write_text(json.dumps(manifold_stats, indent=2), encoding="utf-8")
    return manifold_stats


def run_p5(
    project_root: Path | None = None,
    experiment_config: Path | None = None,
    *,
    workers: int | None = None,
) -> P5Result:
    """Execute Pipeline P5 (Spectral, Causal Occlusion, ECAPA-TDNN Manifold) and Gate G5."""
    root = (project_root or Path.cwd()).resolve()
    cfg = load_configs(project_root=root, experiment_config=experiment_config)
    db_path = root / "data" / "store" / "manifest.duckdb"
    store_dir = root / "data" / "store"

    device, free_vram_mib = check_vram_guard(min_free_vram_mib=2000)

    with ManifestDB(db_path) as db:
        db.require_gate("G4")

        acoustics_pq = store_dir / "acoustics.parquet"
        occ_pq = store_dir / "subband_attribution.parquet"
        ecapa_st = store_dir / "ecapa_embeddings.safetensors"
        manifold_json = store_dir / "manifold_metrics.json"

        n_acoustics = _run_acoustics_stage(
            db, root, acoustics_pq, sr=cfg.detectors.hardware_guard.sample_rate_hz, workers=workers
        )
        n_occ = _run_subband_occlusion_stage(db, cfg, root, occ_pq, device=device)
        manifold_stats = _run_ecapa_manifold_stage(
            db, root, ecapa_st, manifold_json, device=device
        )

        failures: list[str] = []
        if n_acoustics != 24500:
            failures.append(f"Expected 24500 rows in acoustics.parquet, found {n_acoustics}")
        if n_occ < 4 * 4 * 100:
            failures.append(f"Expected >= 1600 rows in subband_attribution.parquet, found {n_occ}")
        if manifold_stats.get("n_embeddings", 0) != 3500:
            failures.append(
                f"Expected 3500 ECAPA embeddings, found {manifold_stats.get('n_embeddings')}"
            )

        passed = len(failures) == 0
        metrics = {
            "acoustics_rows": n_acoustics,
            "subband_attribution_rows": n_occ,
            "manifold": manifold_stats,
            "free_vram_mib_at_start": free_vram_mib,
            "failures": failures,
        }
        db.record_gate("G5", passed=passed, metrics=metrics)

    return P5Result(passed=passed, metrics=metrics, failures=failures)
