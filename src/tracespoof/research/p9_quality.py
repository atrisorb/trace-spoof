"""Pipeline P9 (Gate G9): Full D0 ASR transcription (faster-whisper small) and acoustic QC."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyloudnorm as pyln
import soundfile as sf
import soxr
from scipy.signal import welch

from tracespoof.config import load_configs
from tracespoof.research.budget import BudgetTracker, GpuMutex
from tracespoof.research.db import GateStatus, ResearchDB, atomic_write_json, derive_id
from tracespoof.research.metrics_v2 import evaluate_metrics_v2
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import check_permission

# Compact number-to-word maps for EN/IT normalization (0..20 + tens)
_EN_NUMS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen", "14": "fourteen",
    "15": "fifteen", "16": "sixteen", "17": "seventeen", "18": "eighteen", "19": "nineteen",
    "20": "twenty", "30": "thirty", "40": "forty", "50": "fifty",
    "60": "sixty", "70": "seventy", "80": "eighty", "90": "ninety",
}
_IT_NUMS = {
    "0": "zero", "1": "uno", "2": "due", "3": "tre", "4": "quattro",
    "5": "cinque", "6": "sei", "7": "sette", "8": "otto", "9": "nove",
    "10": "dieci", "11": "undici", "12": "dodici", "13": "tredici", "14": "quattordici",
    "15": "quindici", "16": "sedici", "17": "diciassette", "18": "diciotto", "19": "diciannove",
    "20": "venti", "30": "trenta", "40": "quaranta", "50": "cinquanta",
    "60": "sessanta", "70": "settanta", "80": "ottanta", "90": "novanta",
}


def normalize_text(text: str, lang: str = "en") -> str:
    """Normalize Unicode, apostrophes, numbers, and punctuation without modifying the original."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).lower()
    # Standardize curly quotes/apostrophes
    s = re.sub(r"[\u2018\u2019\u201A\u201B\u02BC`´]", "'", s)
    s = re.sub(r"[\u201C\u201D\u201E\u00AB\u00BB\"]", " ", s)
    # Hyphens/dashes to spaces
    s = re.sub(r"[\-\u2010-\u2015]", " ", s)
    # Remove punctuation except apostrophes and alphanumeric (including accented letters)
    s = re.sub(r"[^\w\s']", " ", s, flags=re.UNICODE)
    # Normalize standalone apostrophes; split Italian elisions (e.g. l'uomo -> l uomo)
    if lang == "it":
        s = s.replace("'", " ")
    else:
        s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)
    # Map simple integer tokens to words
    num_map = _IT_NUMS if lang == "it" else _EN_NUMS
    tokens = [num_map.get(tok, tok) for tok in s.split()]
    return " ".join(tokens)


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Compute exact (substitutions, insertions, deletions) via Levenshtein DP."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[0] * (m + 1) for _ in range(n + 1)]  # 0=match, 1=sub, 2=del, 3=ins
    for i in range(1, n + 1):
        dp[i][0] = i
        op[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        op[0][j] = 3
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                op[i][j] = 0
            else:
                sub_c = dp[i - 1][j - 1] + 1
                del_c = dp[i - 1][j] + 1
                ins_c = dp[i][j - 1] + 1
                best = min(sub_c, del_c, ins_c)
                dp[i][j] = best
                op[i][j] = 1 if best == sub_c else (2 if best == del_c else 3)
    subs = ins = dels = 0
    i, j = n, m
    while i > 0 or j > 0:
        code = op[i][j]
        if code == 0:
            i -= 1
            j -= 1
        elif code == 1:
            subs += 1
            i -= 1
            j -= 1
        elif code == 2:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, ins, dels


def compute_wer_cer(ref_norm: str, hyp_norm: str) -> dict[str, Any]:
    """Compute WER, CER, S/I/D counts, and WER band flag."""
    ref_w = ref_norm.split()
    hyp_w = hyp_norm.split()
    subs, ins, dels = edit_ops(ref_w, hyp_w)
    ref_n = len(ref_w)
    wer = (subs + ins + dels) / float(ref_n) if ref_n > 0 else (0.0 if not hyp_w else 1.0)

    ref_c = list(ref_norm.replace(" ", ""))
    hyp_c = list(hyp_norm.replace(" ", ""))
    c_s, c_i, c_d = edit_ops(ref_c, hyp_c)
    cer = (c_s + c_i + c_d) / float(len(ref_c)) if ref_c else (0.0 if not hyp_c else 1.0)

    if wer <= 0.10:
        band = "<=10%"
    elif wer <= 0.20:
        band = "10-20%"
    elif wer <= 0.40:
        band = "20-40%"
    else:
        band = ">40%"

    return {
        "wer": float(wer),
        "cer": float(cer),
        "wer_band": band,
        "substitutions": int(subs),
        "insertions": int(ins),
        "deletions": int(dels),
        "ref_words": int(ref_n),
    }


def compute_repetition_score(hyp_norm: str) -> float:
    """Fraction of repeated trigrams in ASR hypothesis (detects TTS looping artifacts)."""
    words = hyp_norm.split()
    if len(words) < 6:
        return 0.0
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    unique = len(set(trigrams))
    return float(1.0 - unique / float(len(trigrams)))


def measure_acoustic_qc(wav_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    """Measure acoustic QC metrics and return `(metrics_dict, audio_16k_float32)`."""
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    audio_16k = data if sr == 16000 else soxr.resample(data, sr, 16000).astype(np.float32)
    n = data.size
    duration_s = float(n / float(sr)) if sr > 0 else 0.0

    rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2))) if n > 0 else 0.0
    rms_dbfs = float(20.0 * math.log10(max(rms, 1e-12)))
    peak = float(np.max(np.abs(data))) if n > 0 else 0.0
    peak_dbfs = float(20.0 * math.log10(max(peak, 1e-12)))
    clipping_samples = int(np.sum(np.abs(data) >= 0.999))
    clipping_ratio = float(clipping_samples / max(n, 1))

    # Integrated loudness (BS.1770-4)
    try:
        meter = pyln.Meter(sr)
        lufs = float(meter.integrated_loudness(data.astype(np.float64)))
        if not math.isfinite(lufs):
            lufs = rms_dbfs
    except (ValueError, RuntimeError):
        lufs = rms_dbfs

    # Frame-level activity (20 ms frames, 10 ms hop)
    frame_len = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    n_frames = max(1, (n - frame_len) // hop + 1)
    active_thresh = 10.0 ** (-40.0 / 20.0)
    frame_rms = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = data[i * hop : i * hop + frame_len]
        frame_rms[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if seg.size else 0.0
    active = frame_rms > active_thresh
    speech_activity_ratio = float(np.mean(active))
    if np.any(active):
        first_act = int(np.argmax(active))
        last_act = int(n_frames - 1 - np.argmax(active[::-1]))
        leading_silence_s = float(first_act * hop / float(sr))
        trailing_silence_s = float(max(0, (n_frames - 1 - last_act)) * hop / float(sr))
    else:
        leading_silence_s = duration_s
        trailing_silence_s = 0.0

    # Lightweight autocorrelation F0 on active 30 ms frames (65..450 Hz)
    f0_vals: list[float] = []
    f0_win = max(1, int(0.03 * sr))
    f0_hop = max(1, int(0.02 * sr))
    min_lag = max(1, int(sr / 450.0))
    max_lag = min(f0_win - 1, int(sr / 65.0))
    for start in range(0, max(0, n - f0_win), f0_hop):
        seg = data[start : start + f0_win].astype(np.float64)
        e0 = float(np.dot(seg, seg))
        if e0 < (active_thresh**2) * f0_win:
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[f0_win - 1 :]
        if ac[0] <= 1e-12 or max_lag <= min_lag:
            continue
        ac_norm = ac[min_lag:max_lag] / ac[0]
        pk = int(np.argmax(ac_norm))
        if ac_norm[pk] >= 0.45:
            f0_vals.append(float(sr / float(min_lag + pk)))
    if f0_vals:
        f0_arr = np.asarray(f0_vals, dtype=np.float64)
        f0_median_hz = float(np.median(f0_arr))
        f0_iqr_hz = float(np.percentile(f0_arr, 75) - np.percentile(f0_arr, 25))
    else:
        f0_median_hz = math.nan
        f0_iqr_hz = math.nan

    # Relative band energies (0-1, 1-2, 2-4, 4-8 kHz)
    nperseg = min(1024, max(64, n))
    freqs, psd = welch(data.astype(np.float64), fs=sr, nperseg=nperseg)
    tot_p = float(np.sum(psd)) + 1e-18
    bands = {}
    for bname, lo, hi in [("B1_0_1k", 0.0, 1000.0), ("B2_1_2k", 1000.0, 2000.0), ("B3_2_4k", 2000.0, 4000.0), ("B4_4_8k", 4000.0, 8000.0)]:
        mask = (freqs >= lo) & (freqs < hi)
        bands[bname] = round(float(np.sum(psd[mask]) / tot_p), 5)

    return (
        {
            "duration_s": round(duration_s, 4),
            "rms_dbfs": round(rms_dbfs, 3),
            "loudness_lufs": round(lufs, 3),
            "peak_dbfs": round(peak_dbfs, 3),
            "clipping_samples": clipping_samples,
            "clipping_ratio": round(clipping_ratio, 6),
            "leading_silence_s": round(leading_silence_s, 3),
            "trailing_silence_s": round(trailing_silence_s, 3),
            "speech_activity_ratio": round(speech_activity_ratio, 4),
            "f0_median_hz": round(f0_median_hz, 2) if math.isfinite(f0_median_hz) else None,
            "f0_iqr_hz": round(f0_iqr_hz, 2) if math.isfinite(f0_iqr_hz) else None,
            "band_energy": bands,
        },
        audio_16k,
    )


def _register_torch_cuda_dlls() -> None:
    """Expose bundled PyTorch CUDA DLLs (e.g. cublas64_12.dll) to CTranslate2 on Windows."""
    try:
        import torch

        torch_lib = Path(torch.__file__).parent / "lib"
        if torch_lib.exists():
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
    except (ImportError, OSError, AttributeError):
        return


def _load_whisper_model(device_pref: str = "auto"):  # type: ignore[no-untyped-def]
    _register_torch_cuda_dlls()
    from faster_whisper import WhisperModel

    candidates = [("cuda", "int8_float16"), ("cpu", "int8")] if device_pref == "auto" else [(device_pref, "int8")]
    last_err: Exception | None = None
    for dev, ct in candidates:
        try:
            model = WhisperModel("small", device=dev, compute_type=ct)
            return model, f"faster-whisper-small:{dev}:{ct}", dev == "cuda"
        except (RuntimeError, OSError, ValueError) as exc:
            last_err = exc
    raise RuntimeError(f"Failed to initialize faster-whisper small: {last_err}")


def run_p9_quality(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    limit: int | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Execute Pipeline P9 (D0 ASR + acoustic QC + 120-clip perceptual sheet + all vs QC comparison)."""
    db.require_gate("G8")
    # Verify analysis rights on D0 cohorts
    for scope in ("cohort:D0:librispeech_en", "cohort:D0:mls_it", "cohort:D0:omnivoice_designed", "cohort:D0:omnivoice_cloned"):
        check_permission(db, scope, "analysis")

    cfg = load_configs(project_root=paths.project_root)
    run_id = db.start_run(
        pipeline_id="P9",
        phase=1,
        cohort_id="D0",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=cfg.experiment.project.master_seed,
        params={"limit": limit, "device": device},
    )

    p9_dir = paths.pipeline_dir("P9")
    anomalies: list[str] = []
    skipped_checks: list[str] = []

    v1 = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
    try:
        masters = v1.execute(
            """
            SELECT m.master_id, m.prompt_id, m.lang, m.source_kind, m.wav_path, m.sha256, p.transcript
            FROM master_utterances m
            JOIN prompts p ON m.prompt_id = p.prompt_id
            WHERE m.status = 'VALIDATED'
            ORDER BY m.master_id
            """
        ).fetchall()
    finally:
        v1.close()

    # Check already completed records for resumability (hash-verified)
    done_rows = db.conn.execute(
        "SELECT master_id, wav_sha256 FROM audio_quality WHERE cohort_id = 'D0' AND asr_model IS NOT NULL"
    ).fetchall()
    done_map = {r[0]: r[1] for r in done_rows}
    pending = [m for m in masters if done_map.get(m[0]) != m[5]]
    if limit is not None:
        pending = pending[:limit]

    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P9") as tracker:
        processed_this_run = 0
        asr_label = "cached"
        if pending:
            model, asr_label, uses_gpu = _load_whisper_model(device)
            ctx = GpuMutex(paths.v2_gpu_lock) if uses_gpu else None
            if ctx is not None:
                ctx.__enter__()
            try:
                for idx, (master_id, _prompt_id, lang, source_kind, wav_rel, wav_sha, ref_text) in enumerate(pending, 1):
                    wav_path = Path(wav_rel) if Path(wav_rel).is_absolute() else (paths.project_root / wav_rel)
                    ac, audio_16k = measure_acoustic_qc(wav_path)
                    segs, info = model.transcribe(audio_16k, language=lang, beam_size=1, vad_filter=False)
                    hyp_raw = " ".join(s.text.strip() for s in segs).strip()
                    ref_norm = normalize_text(ref_text, lang=lang)
                    hyp_norm = normalize_text(hyp_raw, lang=lang)
                    wc = compute_wer_cer(ref_norm, hyp_norm)
                    rep = compute_repetition_score(hyp_norm)
                    active_dur = max(0.1, ac["duration_s"] * max(ac["speech_activity_ratio"], 0.05))
                    wps = round(len(hyp_norm.split()) / active_dur, 3)

                    flags: list[str] = []
                    if wc["wer"] > 0.40:
                        flags.append("HIGH_WER_GT_40")
                    elif wc["wer"] > 0.20:
                        flags.append("MOD_WER_20_40")
                    if ac["clipping_ratio"] >= 0.001:
                        flags.append("CLIPPING")
                    if ac["speech_activity_ratio"] < 0.20:
                        flags.append("LOW_SPEECH_ACTIVITY")
                    if rep >= 0.20:
                        flags.append("HIGH_REPETITION")

                    qc_id = derive_id("D0", wav_sha, {"master_id": master_id, "asr": "faster-whisper-small"}, version="p9_v2", prefix="qc")
                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO audio_quality (
                            qc_id, run_id, cohort_id, master_id, wav_path, wav_sha256, lang, source_kind,
                            reference_text, asr_model, asr_transcript_raw, asr_transcript_norm, reference_text_norm,
                            asr_detected_lang, wer, cer, wer_band, substitutions, insertions, deletions, ref_words,
                            duration_s, rms_dbfs, loudness_lufs, peak_dbfs, clipping_samples, clipping_ratio,
                            leading_silence_s, trailing_silence_s, speech_activity_ratio, f0_median_hz, f0_iqr_hz,
                            speaking_rate_wps, band_energy_json, repetition_score, qc_flags_json
                        ) VALUES (?, ?, 'D0', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            qc_id, run_id, master_id, wav_rel, wav_sha, lang, source_kind,
                            ref_text, asr_label, hyp_raw, hyp_norm, ref_norm,
                            getattr(info, "language", lang), wc["wer"], wc["cer"], wc["wer_band"],
                            wc["substitutions"], wc["insertions"], wc["deletions"], wc["ref_words"],
                            ac["duration_s"], ac["rms_dbfs"], ac["loudness_lufs"], ac["peak_dbfs"],
                            ac["clipping_samples"], ac["clipping_ratio"], ac["leading_silence_s"],
                            ac["trailing_silence_s"], ac["speech_activity_ratio"], ac["f0_median_hz"],
                            ac["f0_iqr_hz"], wps, json.dumps(ac["band_energy"], sort_keys=True),
                            round(rep, 4), json.dumps(flags),
                        ],
                    )
                    processed_this_run += 1
                    if idx % 25 == 0:
                        tracker.heartbeat(notes=f"P9 transcribed {idx}/{len(pending)}")
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)

        # Count total completed in DuckDB
        total_done = int(
            db.conn.execute("SELECT count(*) FROM audio_quality WHERE cohort_id = 'D0'").fetchone()[0]
        )
        if total_done < len(masters):
            skipped_checks.append(f"incomplete_asr_coverage:{total_done}/{len(masters)}")

        # Export Parquet store
        df_qc = db.conn.execute("SELECT * FROM audio_quality WHERE cohort_id = 'D0' ORDER BY master_id").fetchdf()
        parquet_path = p9_dir / "d0_audio_quality.parquet"
        pq.write_table(pa.Table.from_pandas(df_qc, preserve_index=False), parquet_path)

        # Stratified 120-clip perceptual verification sheet (lang x source_kind x wer_band)
        rng = np.random.default_rng(cfg.experiment.project.master_seed + 9)
        perceptual_rows: list[dict[str, Any]] = []
        if len(df_qc) > 0:
            groups = df_qc.groupby(["lang", "source_kind"], sort=True)
            per_group = max(1, 120 // max(1, len(groups)))
            for (_lg, _sk), grp in groups:
                # Prefer stratified by wer_band inside each (lang, source_kind)
                chosen_idx: list[int] = []
                by_band = list(grp.groupby("wer_band", sort=True))
                for _band, bgrp in by_band:
                    take = min(len(bgrp), max(1, per_group // max(1, len(by_band))))
                    sel = rng.choice(bgrp.index.to_numpy(), size=take, replace=False)
                    chosen_idx.extend(sel.tolist())
                # Top up to per_group if needed
                rem = [i for i in grp.index.tolist() if i not in chosen_idx]
                if len(chosen_idx) < per_group and rem:
                    extra = rng.choice(rem, size=min(len(rem), per_group - len(chosen_idx)), replace=False)
                    chosen_idx.extend(extra.tolist())
                for i in chosen_idx[:per_group]:
                    r = df_qc.loc[i]
                    perceptual_rows.append(
                        {
                            "master_id": r["master_id"],
                            "lang": r["lang"],
                            "source_kind": r["source_kind"],
                            "wer_band": r["wer_band"],
                            "wer": round(float(r["wer"]), 4),
                            "wav_path": r["wav_path"],
                            "reference_text": r["reference_text"],
                            "asr_transcript_raw": r["asr_transcript_raw"],
                            "human_intelligibility_1_5": "",
                            "human_artifacts_flag": "",
                            "human_notes": "",
                        }
                    )
        perceptual_csv = p9_dir / "perceptual_120_sheet.csv"
        if perceptual_rows:
            with perceptual_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(perceptual_rows[0].keys()))
                writer.writeheader()
                writer.writerows(perceptual_rows[:120])

        # Summary stats by source_kind & lang
        band_counts = (
            db.conn.execute(
                "SELECT source_kind, lang, wer_band, count(*) FROM audio_quality WHERE cohort_id = 'D0' GROUP BY all ORDER BY all"
            ).fetchall()
        )
        wer_summary = (
            db.conn.execute(
                """
                SELECT source_kind, lang, count(*), round(avg(wer)*100, 2), round(median(wer)*100, 2),
                       round(avg(cer)*100, 2), round(avg(duration_s), 3), round(avg(speech_activity_ratio), 3)
                FROM audio_quality WHERE cohort_id = 'D0'
                GROUP BY source_kind, lang ORDER BY source_kind, lang
                """
            ).fetchall()
        )

        # All-valid vs QC-pass subset comparison on C0 & C4b (never selecting on detector outcomes)
        qc_pass_ids = {
            r[0]
            for r in db.conn.execute(
                """
                SELECT master_id FROM audio_quality
                WHERE cohort_id = 'D0' AND wer <= 0.20 AND clipping_ratio < 0.001 AND speech_activity_ratio >= 0.20
                """
            ).fetchall()
        }
        all_vs_qc = _compare_all_vs_qc_subset(paths, qc_pass_ids)
        atomic_write_json(p9_dir / "all_vs_qc_comparison.json", all_vs_qc)

        metrics = {
            "masters_expected": len(masters),
            "masters_transcribed": total_done,
            "processed_this_run": processed_this_run,
            "asr_model": asr_label,
            "qc_pass_subset_count": len(qc_pass_ids),
            "qc_pass_subset_pct": round(100.0 * len(qc_pass_ids) / max(1, total_done), 2),
            "perceptual_120_sheet": str(perceptual_csv),
            "perceptual_verification_status": "SHEET_GENERATED_HUMAN_LISTENING_NOT_YET_PERFORMED",
            "wer_summary_by_source_lang": [
                {
                    "source_kind": r[0], "lang": r[1], "n": r[2],
                    "mean_wer_pct": r[3], "median_wer_pct": r[4],
                    "mean_cer_pct": r[5], "mean_dur_s": r[6], "mean_speech_act": r[7],
                }
                for r in wer_summary
            ],
            "wer_band_counts": [
                {"source_kind": r[0], "lang": r[1], "wer_band": r[2], "count": r[3]}
                for r in band_counts
            ],
            "all_vs_qc_delta_eer_pp": all_vs_qc,
            "parquet_path": str(parquet_path),
        }

    status: GateStatus = "PASSED" if (not anomalies and not skipped_checks) else ("PARTIAL" if (not anomalies and skipped_checks) else "FAILED")
    report_json, report_md = db.record_gate(
        gate_id="G9",
        pipeline_id="P9",
        run_id=run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes="Full D0 ASR (faster-whisper small) + acoustic QC complete. Perceptual 120-clip sheet generated; human listening explicitly declared not yet performed.",
        skipped_checks=skipped_checks,
    )
    db.finish_run(run_id, status=status, active_seconds=tracker.total_active_seconds, anomalies=anomalies, summary={"gate": "G9", "status": status})
    if status == "PASSED":
        db.set_control("checkpoint", {"last_pipeline": "P9", "next_operation": "tracespoof research run -p P10"})

    return {
        "gate_id": "G9",
        "pipeline_id": "P9",
        "run_id": run_id,
        "status": status,
        "anomalies": anomalies,
        "metrics": metrics,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }


def _compare_all_vs_qc_subset(paths: ResearchPaths, qc_pass_ids: set[str]) -> dict[str, Any]:
    """Compare detector EER/minDCF on ALL valid D0 trials vs QC-filtered subset (C0 & C4b)."""
    v1 = duckdb.connect(str(paths.v1_manifest_db), read_only=True)
    try:
        trials_df = v1.execute(
            "SELECT trial_id, master_id, condition_id, label FROM eval_trials WHERE condition_id IN ('C0_clean_wav', 'C4b_wild05_opus32')"
        ).fetchdf()
    finally:
        v1.close()
    scores_df = pq.read_table(paths.v1_store_dir / "scores.parquet").to_pandas()
    merged = trials_df.merge(scores_df[["trial_id", "detector_id", "llr_score"]], on="trial_id", how="inner")
    merged["qc_pass"] = merged["master_id"].isin(qc_pass_ids)

    out: dict[str, Any] = {}
    for det in sorted(merged["detector_id"].unique()):
        out[det] = {}
        for cond in ("C0_clean_wav", "C4b_wild05_opus32"):
            sub = merged[(merged["detector_id"] == det) & (merged["condition_id"] == cond)]
            m_all = evaluate_metrics_v2(
                sub[sub["label"] == "bonafide"]["llr_score"].to_numpy(),
                sub[sub["label"] == "spoof"]["llr_score"].to_numpy(),
            )
            sub_qc = sub[sub["qc_pass"]]
            m_qc = evaluate_metrics_v2(
                sub_qc[sub_qc["label"] == "bonafide"]["llr_score"].to_numpy(),
                sub_qc[sub_qc["label"] == "spoof"]["llr_score"].to_numpy(),
            )
            out[det][cond] = {
                "all_eer_pct": round(m_all.rocch_eer_pct, 3),
                "qc_eer_pct": round(m_qc.rocch_eer_pct, 3),
                "delta_eer_pp": round(m_qc.rocch_eer_pct - m_all.rocch_eer_pct, 3),
                "all_min_dcf": round(m_all.min_dcf, 4),
                "qc_min_dcf": round(m_qc.min_dcf, 4),
                "n_all": len(sub),
                "n_qc": len(sub_qc),
            }
    return out
