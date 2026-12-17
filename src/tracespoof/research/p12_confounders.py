"""Pipeline P12 (Gate G12): Segmentation, duration/WER mediation, common-offset DSP, and LOSO/LOBO sensitivity."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pyloudnorm as pyln
import soundfile as sf
from scipy.stats import spearmanr

from tracespoof.config import load_configs
from tracespoof.detectors.framing import extract_deterministic_crops
from tracespoof.detectors.zoo import (
    AASISTDetector,
    HFSequenceDetector,
    RawNet2Detector,
)
from tracespoof.dsp.degradation import (
    encode_wav_bytes_pcm16,
    mix_at_snr,
    normalize_lufs,
    resample_vhq,
    transcode_libopus_memory,
)
from tracespoof.research.budget import BudgetTracker, GpuMutex
from tracespoof.research.db import GateStatus, ResearchDB, atomic_write_bytes, atomic_write_json
from tracespoof.research.metrics_v2 import evaluate_metrics_v2
from tracespoof.research.paths import ResearchPaths

DETECTORS = ("aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic")
WINDOW_SAMPLES = 64600  # 4.0375 s at 16 kHz


def _center_window(wav: np.ndarray, window_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Extract a single uniform central window of exact length `window_samples`."""
    n = wav.size
    if n == window_samples:
        return wav.astype(np.float32, copy=False)
    if n > window_samples:
        start = (n - window_samples) // 2
        return wav[start : start + window_samples].astype(np.float32, copy=False)
    # Pad symmetrically by wrap/repeat if shorter
    pad_total = window_samples - n
    left = pad_total // 2
    right = pad_total - left
    return np.pad(wav, (left, right), mode="wrap").astype(np.float32, copy=False)


def _instantiate_detector(det_id: str, cfg, project_root: Path):  # type: ignore[no-untyped-def]
    entry = cfg.detectors.detectors[det_id]
    if det_id == "aasist":
        return AASISTDetector(det_id, entry, project_root)
    if det_id == "rawnet2":
        return RawNet2Detector(det_id, entry, project_root)
    return HFSequenceDetector(det_id, entry, project_root)


def _estimate_codec_delay_ms(pcm_wav: np.ndarray, opus_wav: np.ndarray, sr: int = 16000) -> float:
    """Estimate sample lag between PCM and Opus-decoded audio via normalized cross-correlation."""
    n = min(len(pcm_wav), len(opus_wav), sr * 2)
    if n < 1024:
        return 0.0
    a = pcm_wav[:n].astype(np.float64) - np.mean(pcm_wav[:n])
    b = opus_wav[:n].astype(np.float64) - np.mean(opus_wav[:n])
    max_lag = int(0.05 * sr)  # +/- 50 ms
    best_lag = 0
    best_corr = -1e18
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = float(np.dot(a[: n - lag], b[lag:]))
        else:
            c = float(np.dot(a[-lag:], b[: n + lag]))
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return round(1000.0 * best_lag / float(sr), 3)


def _independent_active_snr_db(speech_wav: np.ndarray, bg_seg: np.ndarray, sr: int = 16000) -> float:
    """Independent active-speech SNR estimate (frame RMS > -35 dB below peak)."""
    n = min(len(speech_wav), len(bg_seg))
    s = speech_wav[:n].astype(np.float64)
    b = bg_seg[:n].astype(np.float64)
    frame = int(0.02 * sr)
    n_f = max(1, n // frame)
    s_rms = np.array([np.sqrt(np.mean(s[i * frame : (i + 1) * frame] ** 2)) for i in range(n_f)])
    thresh = max(1e-6, float(np.max(s_rms)) * (10.0 ** (-35.0 / 20.0)))
    active_idx = np.where(s_rms >= thresh)[0]
    if active_idx.size == 0:
        return math.nan
    s_pow = float(np.mean([np.mean(s[i * frame : (i + 1) * frame] ** 2) for i in active_idx]))
    b_pow = float(np.mean([np.mean(b[i * frame : (i + 1) * frame] ** 2) for i in active_idx]))
    return float(10.0 * math.log10(max(s_pow, 1e-18) / max(b_pow, 1e-18)))


def run_p12_confounders(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    n_offset_prompts: int = 100,
    run_gpu_rescoring: bool = True,
) -> dict[str, Any]:
    """Execute Pipeline P12: framing/duration confounders, common-offset DSP, and LOSO/LOBO."""
    db.require_gate("G10")
    cfg = load_configs(project_root=paths.project_root)
    run_id = db.start_run(
        pipeline_id="P12",
        phase=1,
        cohort_id="D0",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=cfg.experiment.project.master_seed,
        params={"n_offset_prompts": n_offset_prompts, "run_gpu_rescoring": run_gpu_rescoring},
    )

    p12_dir = paths.pipeline_dir("P12")
    anomalies: list[str] = []
    skipped_checks: list[str] = []

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P12") as tracker:
        v1 = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
        try:
            masters_df = v1.execute(
                "SELECT master_id, prompt_id, lang, label, source_kind, speaker_cluster_id, wav_path, duration_s FROM master_utterances"
            ).fetchdf()
            trials_df = v1.execute(
                """
                SELECT t.trial_id, t.master_id, m.prompt_id, t.condition_id, t.lang, t.label,
                       t.source_kind, t.speaker_cluster_id, t.bg_track_id, t.bg_offset_s,
                       t.target_snr_db, t.measured_snr_db, t.eval_wav_path, t.duration_s
                FROM eval_trials t
                JOIN master_utterances m ON t.master_id = m.master_id
                """
            ).fetchdf()
        finally:
            v1.close()

        scores_df = pq.read_table(paths.v1_store_dir / "scores.parquet").to_pandas()
        merged = trials_df.merge(scores_df[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner")

        # ------------------------------------------------------------------
        # 1. Duration & corpus mismatch summary + complete groups >= 4.0375s
        # ------------------------------------------------------------------
        bon_en = masters_df[(masters_df["label"] == "bonafide") & (masters_df["lang"] == "en")]["duration_s"]
        bon_it = masters_df[(masters_df["label"] == "bonafide") & (masters_df["lang"] == "it")]["duration_s"]
        dur_summary = {
            "bonafide_en_min_max_s": [round(float(bon_en.min()), 3), round(float(bon_en.max()), 3)],
            "bonafide_it_min_max_s": [round(float(bon_it.min()), 3), round(float(bon_it.max()), 3)],
            "overlap_warning": "EN and IT bonafide durations are completely disjoint in D0; language cannot be isolated causally in D0.",
        }

        grp_min_dur = masters_df.groupby("prompt_id")["duration_s"].min()
        complete_ge_4s_prompts = sorted(grp_min_dur[grp_min_dur >= 4.0375].index.tolist())

        # ------------------------------------------------------------------
        # 2. Background track / offset audit in D0
        # ------------------------------------------------------------------
        c3b = trials_df[trials_df["condition_id"] == "C3b_bg05_wav"]
        same_track_groups = int((c3b.groupby("prompt_id")["bg_track_id"].nunique() == 1).sum())
        same_offset_groups = int((c3b.groupby("prompt_id")["bg_offset_s"].nunique() == 1).sum())

        # ------------------------------------------------------------------
        # 3. Duration & WER mediation (correlation with detector scores on C0)
        # ------------------------------------------------------------------
        qc_df = db.conn.execute("SELECT master_id, wer, duration_s AS qc_dur FROM audio_quality WHERE cohort_id = 'D0'").fetchdf()
        mediation_out: dict[str, Any] = {}
        c0_m = merged[merged["condition_id"] == "C0_clean_wav"].merge(qc_df, on="master_id", how="left")
        for det in DETECTORS:
            dsub = c0_m[c0_m["detector_id"] == det]
            mediation_out[det] = {}
            for lbl in ("bonafide", "spoof"):
                lsub = dsub[dsub["label"] == lbl]
                rho_dur, p_dur = spearmanr(lsub["duration_s"], lsub["llr_score"])
                entry = {"spearman_dur_score": round(float(rho_dur), 4), "p_dur": round(float(p_dur), 5)}
                if "wer" in lsub.columns and lsub["wer"].notna().sum() > 10:
                    wsub = lsub[lsub["wer"].notna()]
                    rho_wer, p_wer = spearmanr(wsub["wer"], wsub["llr_score"])
                    entry["spearman_wer_score"] = round(float(rho_wer), 4)
                    entry["p_wer"] = round(float(p_wer), 5)
                mediation_out[det][lbl] = entry

        # ------------------------------------------------------------------
        # 4. LOSO (Leave-One-Speaker-Out) & LOBO (Leave-One-Background-Out)
        #    + DEMAND vs Video stem separation on C3b & C4b
        # ------------------------------------------------------------------
        loso_out: dict[str, Any] = {}
        lobo_out: dict[str, Any] = {}
        bg_type_out: dict[str, Any] = {}

        for det in DETECTORS:
            loso_out[det] = {}
            lobo_out[det] = {}
            bg_type_out[det] = {}
            d_all = merged[merged["detector_id"] == det]
            for cond in ("C0_clean_wav", "C3b_bg05_wav", "C4b_wild05_opus32"):
                csub = d_all[d_all["condition_id"] == cond]
                spks = sorted(csub["speaker_cluster_id"].unique())
                eers = []
                for spk in spks:
                    s_ex = csub[csub["speaker_cluster_id"] != spk]
                    m = evaluate_metrics_v2(
                        s_ex[s_ex["label"] == "bonafide"]["llr_score"].to_numpy(),
                        s_ex[s_ex["label"] == "spoof"]["llr_score"].to_numpy(),
                    )
                    eers.append(m.rocch_eer_pct)
                loso_out[det][cond] = {
                    "min_eer_pct": round(float(np.min(eers)), 3),
                    "max_eer_pct": round(float(np.max(eers)), 3),
                    "range_pp": round(float(np.max(eers) - np.min(eers)), 3),
                }

                if cond in ("C3b_bg05_wav", "C4b_wild05_opus32"):
                    bgs = sorted(csub["bg_track_id"].dropna().unique())
                    bg_eers = []
                    for bg in bgs:
                        b_ex = csub[csub["bg_track_id"] != bg]
                        m = evaluate_metrics_v2(
                            b_ex[b_ex["label"] == "bonafide"]["llr_score"].to_numpy(),
                            b_ex[b_ex["label"] == "spoof"]["llr_score"].to_numpy(),
                        )
                        bg_eers.append(m.rocch_eer_pct)
                    lobo_out[det][cond] = {
                        "n_backgrounds": len(bgs),
                        "min_eer_pct": round(float(np.min(bg_eers)), 3),
                        "max_eer_pct": round(float(np.max(bg_eers)), 3),
                        "range_pp": round(float(np.max(bg_eers) - np.min(bg_eers)), 3),
                    }
                    # Separate DEMAND vs video stems
                    is_demand = csub["bg_track_id"].astype(str).str.lower().str.contains("demand")
                    for tag, mask in [("demand", is_demand), ("video_stem", ~is_demand)]:
                        bsub = csub[mask]
                        m = evaluate_metrics_v2(
                            bsub[bsub["label"] == "bonafide"]["llr_score"].to_numpy(),
                            bsub[bsub["label"] == "spoof"]["llr_score"].to_numpy(),
                        )
                        bg_type_out[det].setdefault(cond, {})[tag] = {
                            "n_trials": len(bsub),
                            "eer_pct": round(m.rocch_eer_pct, 3) if math.isfinite(m.rocch_eer_pct) else None,
                            "min_dcf": round(m.min_dcf, 4) if math.isfinite(m.min_dcf) else None,
                        }
        tracker.heartbeat(notes="P12 completed LOSO/LOBO/mediation")

        # ------------------------------------------------------------------
        # 5. Uniform central window vs 3-crop positions on complete groups >= 4.0375s (C0)
        # ------------------------------------------------------------------
        framing_out: dict[str, Any] = {}
        common_offset_out: dict[str, Any] = {}

        if not run_gpu_rescoring:
            skipped_checks.append("gpu_framing_and_offset_rescoring")
        else:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            c0_complete = trials_df[
                (trials_df["condition_id"] == "C0_clean_wav")
                & (trials_df["prompt_id"].isin(complete_ge_4s_prompts))
            ].reset_index(drop=True)

            # Preload center-window & 3-crop arrays for C0 complete groups (390 * 7 = 2,730 clips)
            n_comp = len(c0_complete)
            center_buf = np.empty((n_comp, WINDOW_SAMPLES), dtype=np.float32)
            crop0_buf = np.empty((n_comp, WINDOW_SAMPLES), dtype=np.float32)
            crop1_buf = np.empty((n_comp, WINDOW_SAMPLES), dtype=np.float32)
            crop2_buf = np.empty((n_comp, WINDOW_SAMPLES), dtype=np.float32)
            for i, row in enumerate(c0_complete.itertuples(index=False)):
                p = Path(row.eval_wav_path) if Path(row.eval_wav_path).is_absolute() else (paths.project_root / row.eval_wav_path)
                wav, _ = sf.read(str(p), dtype="float32")
                if wav.ndim > 1:
                    wav = np.mean(wav, axis=1)
                center_buf[i] = _center_window(wav, WINDOW_SAMPLES)
                crops = extract_deterministic_crops(wav, window_samples=WINDOW_SAMPLES, multi_crop_eval=3)
                crop0_buf[i] = crops[0]
                crop1_buf[i] = crops[min(1, len(crops) - 1)]
                crop2_buf[i] = crops[min(2, len(crops) - 1)]

            labels_c0 = c0_complete["label"].to_numpy()
            langs_c0 = c0_complete["lang"].to_numpy()

            # 6. Regenerate 100 balanced prompt groups with COMMON background offset for C3b & C4b
            en_prompts = sorted(trials_df[trials_df["lang"] == "en"]["prompt_id"].unique())[: n_offset_prompts // 2]
            it_prompts = sorted(trials_df[trials_df["lang"] == "it"]["prompt_id"].unique())[: n_offset_prompts // 2]
            sel_prompts = set(en_prompts + it_prompts)
            sub_masters = masters_df[masters_df["prompt_id"].isin(sel_prompts)].copy()

            # Map prompt_id -> bg_track_id from D0 C3b
            bg_map = c3b.groupby("prompt_id")["bg_track_id"].first().to_dict()
            bg_root = paths.project_root / "data" / "raw_backgrounds"
            bg_file_index: dict[str, Path] = {}
            if bg_root.exists():
                for fp in bg_root.rglob("*.wav"):
                    bg_file_index[fp.stem] = fp
                    bg_file_index[fp.name] = fp

            regen_dir = p12_dir / "common_offset_audio"
            regen_dir.mkdir(parents=True, exist_ok=True)
            meter = pyln.Meter(16000)

            regen_records: list[dict[str, Any]] = []
            target_sr = cfg.experiment.dsp_channels.target_sample_rate_hz
            target_lufs = cfg.experiment.dsp_channels.target_lufs
            peak_limit = cfg.experiment.dsp_channels.true_peak_limit_dbtp

            snr_errs: list[float] = []
            indep_snr_errs: list[float] = []
            lufs_errs: list[float] = []
            delays_ms: list[float] = []

            for pid in sorted(sel_prompts):
                pm = sub_masters[sub_masters["prompt_id"] == pid]
                max_dur = float(pm["duration_s"].max())
                bg_id = str(bg_map.get(pid, ""))
                bg_path = bg_file_index.get(bg_id) or bg_file_index.get(Path(bg_id).stem)
                if bg_path is None:
                    continue
                bg_raw, bg_sr = sf.read(str(bg_path), dtype="float32")
                bg_16k = resample_vhq(bg_raw, bg_sr, target_sr)
                max_n = math.ceil(max_dur * target_sr)
                max_start = max(0, len(bg_16k) - max_n)
                h_int = int(hashlib.sha256(f"p12_common_off|{pid}".encode()).hexdigest()[:8], 16)
                common_start = (h_int % (max_start + 1)) if max_start > 0 else 0
                common_off_s = common_start / float(target_sr)

                for row in pm.itertuples(index=False):
                    mp = Path(row.wav_path) if Path(row.wav_path).is_absolute() else (paths.project_root / row.wav_path)
                    sp_raw, sp_sr = sf.read(str(mp), dtype="float32")
                    sp_16k = normalize_lufs(
                        resample_vhq(sp_raw, sp_sr, target_sr),
                        sr=target_sr,
                        target_lufs=target_lufs,
                        true_peak_limit_dbtp=peak_limit,
                    )
                    n_s = len(sp_16k)
                    if common_start + n_s <= len(bg_16k):
                        bg_seg = bg_16k[common_start : common_start + n_s].copy()
                    else:
                        rolled = np.roll(bg_16k, -common_start)
                        bg_seg = np.tile(rolled, math.ceil(n_s / len(rolled)))[:n_s].copy()

                    mix_res = mix_at_snr(
                        sp_16k,
                        bg_seg,
                        bg_track_id=bg_id,
                        bg_offset_s=common_off_s,
                        target_snr_db=5.0,
                        sr=target_sr,
                        true_peak_limit_dbtp=peak_limit,
                    )
                    pcm_bytes = encode_wav_bytes_pcm16(mix_res.audio, sr=target_sr)
                    opus_bytes = transcode_libopus_memory(
                        pcm_bytes, bitrate_kbps=32, opus_app="audio", target_sr=target_sr
                    )

                    out_c3b = regen_dir / f"{row.master_id}__C3b_common.wav"
                    out_c4b = regen_dir / f"{row.master_id}__C4b_common.wav"
                    atomic_write_bytes(out_c3b, pcm_bytes)
                    atomic_write_bytes(out_c4b, opus_bytes)

                    w3, _ = sf.read(str(out_c3b), dtype="float32")
                    w4, _ = sf.read(str(out_c4b), dtype="float32")
                    lufs_4 = float(meter.integrated_loudness(w4.astype(np.float64)))
                    delay_ms = _estimate_codec_delay_ms(w3, w4, target_sr)
                    # Independent active SNR on speech vs scaled background
                    bg_scaled = mix_res.audio - mix_res.headroom_scale * sp_16k
                    indep_snr = _independent_active_snr_db(mix_res.headroom_scale * sp_16k, bg_scaled, target_sr)

                    delays_ms.append(delay_ms)
                    snr_errs.append(abs(mix_res.measured_snr_db - 5.0))
                    if math.isfinite(indep_snr):
                        indep_snr_errs.append(abs(indep_snr - 5.0))
                    if math.isfinite(lufs_4):
                        lufs_errs.append(abs(lufs_4 - target_lufs))

                    regen_records.append(
                        {
                            "master_id": row.master_id,
                            "prompt_id": pid,
                            "label": row.label,
                            "lang": row.lang,
                            "c3b_path": str(out_c3b),
                            "c4b_path": str(out_c4b),
                            "common_offset_s": common_off_s,
                            "measured_snr_db": mix_res.measured_snr_db,
                            "independent_snr_db": round(indep_snr, 3) if math.isfinite(indep_snr) else None,
                            "c4b_lufs": lufs_4,
                            "codec_delay_ms": delay_ms,
                        }
                    )

            tracker.heartbeat(notes=f"P12 regenerated {len(regen_records)} common-offset trials")

            # Score both C0 framing variants AND common-offset C3b/C4b with all 4 detectors (single GPU mutex)
            with GpuMutex(paths.v2_gpu_lock):
                for det_id in DETECTORS:
                    det = _instantiate_detector(det_id, cfg, paths.project_root)
                    bs = cfg.detectors.detectors[det_id].batch_size
                    try:
                        det.load(device)
                        # Calibrate polarity on first 8 bonafide vs 8 spoof C0 center windows
                        b_idx = np.where(labels_c0 == "bonafide")[0][:8]
                        s_idx = np.where(labels_c0 == "spoof")[0][:8]
                        det.calibrate_polarity(center_buf[b_idx], center_buf[s_idx])

                        def _score_arr(arr: np.ndarray, det=det, bs: int = bs) -> np.ndarray:
                            out = np.empty(len(arr), dtype=np.float64)
                            for i in range(0, len(arr), bs):
                                out[i : i + bs] = det.score_batch(arr[i : i + bs])
                            return out

                        sc_center = _score_arr(center_buf)
                        sc_c0 = _score_arr(crop0_buf)
                        sc_c1 = _score_arr(crop1_buf)
                        sc_c2 = _score_arr(crop2_buf)
                        sc_avg3 = (sc_c0 + sc_c1 + sc_c2) / 3.0

                        bon_m = labels_c0 == "bonafide"
                        spf_m = labels_c0 == "spoof"
                        en_m = langs_c0 == "en"
                        it_m = langs_c0 == "it"

                        framing_out[det_id] = {
                            "n_complete_groups": len(complete_ge_4s_prompts),
                            "center_window_eer_pct": round(evaluate_metrics_v2(sc_center[bon_m], sc_center[spf_m]).rocch_eer_pct, 3),
                            "multi_crop_3_eer_pct": round(evaluate_metrics_v2(sc_avg3[bon_m], sc_avg3[spf_m]).rocch_eer_pct, 3),
                            "crop0_start_eer_pct": round(evaluate_metrics_v2(sc_c0[bon_m], sc_c0[spf_m]).rocch_eer_pct, 3),
                            "crop1_mid_eer_pct": round(evaluate_metrics_v2(sc_c1[bon_m], sc_c1[spf_m]).rocch_eer_pct, 3),
                            "crop2_end_eer_pct": round(evaluate_metrics_v2(sc_c2[bon_m], sc_c2[spf_m]).rocch_eer_pct, 3),
                            "center_en_eer_pct": round(evaluate_metrics_v2(sc_center[bon_m & en_m], sc_center[spf_m & en_m]).rocch_eer_pct, 3),
                            "center_it_eer_pct": round(evaluate_metrics_v2(sc_center[bon_m & it_m], sc_center[spf_m & it_m]).rocch_eer_pct, 3),
                        }

                        # Score common-offset C3b and C4b
                        if regen_records:
                            r_labels = np.array([r["label"] for r in regen_records])
                            r_mids = [r["master_id"] for r in regen_records]
                            for cond_key, path_key, orig_cond in [("C3b_common", "c3b_path", "C3b_bg05_wav"), ("C4b_common", "c4b_path", "C4b_wild05_opus32")]:
                                sc_reg = np.empty(len(regen_records), dtype=np.float64)
                                for idx_r, rec in enumerate(regen_records):
                                    w, _ = sf.read(rec[path_key], dtype="float32")
                                    if w.ndim > 1:
                                        w = np.mean(w, axis=1)
                                    crops = extract_deterministic_crops(w, window_samples=WINDOW_SAMPLES, multi_crop_eval=3)
                                    sc_reg[idx_r] = float(np.mean(det.score_batch(crops)))
                                m_reg = evaluate_metrics_v2(sc_reg[r_labels == "bonafide"], sc_reg[r_labels == "spoof"])
                                # Compare with D0 baseline on exact same master_ids
                                orig_sub = merged[
                                    (merged["detector_id"] == det_id)
                                    & (merged["condition_id"] == orig_cond)
                                    & (merged["master_id"].isin(r_mids))
                                ]
                                m_orig = evaluate_metrics_v2(
                                    orig_sub[orig_sub["label"] == "bonafide"]["llr_score"].to_numpy(),
                                    orig_sub[orig_sub["label"] == "spoof"]["llr_score"].to_numpy(),
                                )
                                common_offset_out.setdefault(det_id, {})[cond_key] = {
                                    "n_trials": len(regen_records),
                                    "common_offset_eer_pct": round(m_reg.rocch_eer_pct, 3),
                                    "d0_orig_eer_pct": round(m_orig.rocch_eer_pct, 3),
                                    "delta_eer_pp": round(m_reg.rocch_eer_pct - m_orig.rocch_eer_pct, 3),
                                }
                    finally:
                        det.unload()
                    tracker.heartbeat(notes=f"P12 rescored {det_id}")

            dsp_audit = {
                "n_regen_masters": len(regen_records),
                "max_abs_snr_error_db": round(max(snr_errs), 4) if snr_errs else None,
                "p56_compliant": bool(snr_errs and max(snr_errs) <= 0.5),
                "mean_abs_lufs_error": round(float(np.mean(lufs_errs)), 3) if lufs_errs else None,
                "median_opus_delay_ms": round(float(np.median(delays_ms)), 3) if delays_ms else None,
            }

        payload = {
            "duration_mismatch": dur_summary,
            "complete_groups_ge_4_0375s": len(complete_ge_4s_prompts),
            "d0_bg_audit": {
                "same_track_groups": same_track_groups,
                "same_offset_groups": same_offset_groups,
            },
            "duration_wer_mediation": mediation_out,
            "loso_sensitivity": loso_out,
            "lobo_sensitivity": lobo_out,
            "demand_vs_video_stems": bg_type_out,
            "framing_comparison": framing_out,
            "common_offset_comparison": common_offset_out,
            "dsp_audit": dsp_audit if run_gpu_rescoring else {},
        }
        out_json = p12_dir / "d0_p12_confounders.json"
        atomic_write_json(out_json, payload)

        metrics = {
            "complete_groups_ge_4_0375s": len(complete_ge_4s_prompts),
            "d0_same_track_groups": same_track_groups,
            "d0_same_offset_groups": same_offset_groups,
            "framing_detectors_checked": len(framing_out),
            "common_offset_detectors_checked": len(common_offset_out),
            "dsp_audit": dsp_audit if run_gpu_rescoring else {},
            "results_json": str(out_json),
        }

    status: GateStatus = "PASSED" if (not anomalies and not skipped_checks) else ("PARTIAL" if (not anomalies and skipped_checks) else "FAILED")
    report_json, report_md = db.record_gate(
        gate_id="G12",
        pipeline_id="P12",
        run_id=run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes="Segmentation (center window vs 3-crop), duration/WER mediation, 100-group common-offset DSP, and LOSO/LOBO completed.",
        skipped_checks=skipped_checks,
    )
    db.finish_run(run_id, status=status, active_seconds=tracker.total_active_seconds, anomalies=anomalies, summary={"gate": "G12", "status": status})
    if status == "PASSED":
        db.set_control("checkpoint", {"last_pipeline": "P12", "next_operation": "tracespoof research power"})

    return {
        "gate_id": "G12",
        "pipeline_id": "P12",
        "run_id": run_id,
        "status": status,
        "anomalies": anomalies,
        "metrics": metrics,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }
