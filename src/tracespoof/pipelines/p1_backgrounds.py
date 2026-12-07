"""Background acoustic pool curation: DEMAND scenes + HTDemucs CC-BY video stems."""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import httpx
import soundfile as sf

from tracespoof.dsp.audio_io import compute_rms_dbfs, write_pcm16_wav_atomic

DEMAND_ZENODO_BASE = "https://zenodo.org/api/records/1227121/files"
DEMAND_SCENES = ("DKITCHEN", "OOFFICE", "PCAFETER", "PSTATION", "SPSQUARE")

# Verified CC-BY / CC-BY-SA documentary & interview videos on Wikimedia Commons
CCBY_VIDEO_SOURCES: tuple[tuple[str, str, str], ...] = (
    (
        "video_stem_01",
        "CC BY 3.0",
        "https://upload.wikimedia.org/wikipedia/commons/0/00/TUF_18_Finale_Media_Day_with_Raquel_Pennington.webm",
    ),
    (
        "video_stem_02",
        "CC BY-SA 3.0",
        "https://upload.wikimedia.org/wikipedia/commons/9/94/The_Journey-6835700.webm",
    ),
    (
        "video_stem_03",
        "CC BY-SA 4.0",
        "https://upload.wikimedia.org/wikipedia/commons/c/ce/Interviewing_about_Purushavesha_during_Karavali_Wikimedians_Documentary_Day1.webm",
    ),
    (
        "video_stem_04",
        "CC BY-SA 3.0",
        "https://upload.wikimedia.org/wikipedia/commons/8/83/Bernard_Mabille_-_Interview_par_Marc_Delomez.webm",
    ),
    (
        "video_stem_05",
        "CC BY-SA 4.0",
        "https://upload.wikimedia.org/wikipedia/commons/8/89/Interview_of_a_Baiga_tribe_named_Lakhan_Lal_in_Hindi_Language_by_Suyash_Dwivedi.webm",
    ),
    (
        "video_stem_06",
        "CC BY 3.0",
        "https://upload.wikimedia.org/wikipedia/commons/2/20/Why_was_the_Kawthoolei_Army_Formed_%28Nerdah_Mya_Karen_language_interview%29.webm",
    ),
)

USER_AGENT = "TRACE-Spoof/0.1 (research; https://github.com/atrisorb/trace-spoof)"


def download_demand_scenes(demand_dir: Path, target_sr: int = 16000) -> list[Path]:
    """Download and extract 5 DEMAND 16kHz environmental noise scenes (idempotent)."""
    demand_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    with httpx.Client(timeout=180.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for scene in DEMAND_SCENES:
            out_wav = demand_dir / f"demand_{scene}.wav"
            if out_wav.exists() and out_wav.stat().st_size > 10_000:
                outputs.append(out_wav)
                continue

            url = f"{DEMAND_ZENODO_BASE}/{scene}_16k.zip/content"
            resp = client.get(url)
            resp.raise_for_status()

            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                ch01 = next(
                    (m for m in zf.namelist() if m.lower().endswith("ch01.wav")),
                    None,
                )
                if ch01 is None:
                    raise RuntimeError(f"ch01.wav not found inside {scene}_16k.zip")
                raw_bytes = zf.read(ch01)

            audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            if sr != target_sr:
                import soxr

                audio = soxr.resample(audio, sr, target_sr, quality="VHQ")
            write_pcm16_wav_atomic(out_wav, audio, target_sr)
            outputs.append(out_wav)

    return outputs


def extract_htdemucs_video_stems(
    stems_dir: Path,
    target_sr: int = 16000,
    clip_seconds: int = 45,
) -> list[Path]:
    """Extract 6 real preserve_bg residual stems via HTDemucs (two-stems=vocals) on CPU."""
    stems_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for stem_id, _license_str, url in CCBY_VIDEO_SOURCES:
        out_wav = stems_dir / f"{stem_id}.wav"
        if out_wav.exists() and out_wav.stat().st_size > 10_000:
            outputs.append(out_wav)
            continue

        with tempfile.TemporaryDirectory(prefix=f"tracespoof_{stem_id}_") as tmp:
            tmp_path = Path(tmp)
            raw_stereo = tmp_path / f"{stem_id}_src.wav"
            demucs_out = tmp_path / "demucs_out"

            # Stream up to clip_seconds of audio from Wikimedia Commons directly via ffmpeg
            ff_cmd = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-user_agent",
                USER_AGENT,
                "-i",
                url,
                "-t",
                str(clip_seconds),
                "-vn",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(raw_stereo),
            ]
            proc = subprocess.run(ff_cmd, capture_output=True, text=True, timeout=180, check=False)
            if proc.returncode != 0 or not raw_stereo.exists():
                raise RuntimeError(
                    f"ffmpeg failed extracting audio for {stem_id} from {url}: {proc.stderr[-400:]}"
                )

            # Run HTDemucs on CPU (preserves GPU Stage A isolation for VoiceStudio!)
            demucs_cmd = [
                sys.executable,
                "-m",
                "demucs",
                "-n",
                "htdemucs",
                "--two-stems",
                "vocals",
                "-d",
                "cpu",
                "-o",
                str(demucs_out),
                str(raw_stereo),
            ]
            d_proc = subprocess.run(
                demucs_cmd,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if d_proc.returncode != 0:
                raise RuntimeError(
                    f"HTDemucs failed for {stem_id}: {d_proc.stderr[-500:]}"
                )

            no_vocals = demucs_out / "htdemucs" / raw_stereo.stem / "no_vocals.wav"
            if not no_vocals.exists():
                raise FileNotFoundError(f"Expected HTDemucs output missing: {no_vocals}")

            # Convert no_vocals.wav to 16 kHz mono PCM16 with soxr precision
            audio, sr = sf.read(str(no_vocals), dtype="float32")
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            if sr != target_sr:
                import soxr

                audio = soxr.resample(audio, sr, target_sr, quality="VHQ")

            rms_db = compute_rms_dbfs(audio)
            if rms_db < -75.0:
                raise RuntimeError(
                    f"Extracted no_vocals stem {stem_id} is silent ({rms_db:.1f} dBFS)"
                )
            # Peak-safe RMS normalization to -26 dBFS before PCM16 storage
            gain = 10.0 ** ((-26.0 - rms_db) / 20.0)
            peak = float(abs(audio).max())
            max_gain = (10.0 ** (-1.0 / 20.0)) / peak if peak > 1e-12 else 1.0
            audio = audio * min(gain, max_gain)
            write_pcm16_wav_atomic(out_wav, audio, target_sr)
            outputs.append(out_wav)

    return outputs


def prepare_backgrounds(project_root: Path, target_sr: int = 16000) -> dict[str, list[Path]]:
    """Prepare both DEMAND and HTDemucs video_stems background pools."""
    demand_files = download_demand_scenes(
        project_root / "data" / "raw_backgrounds" / "demand",
        target_sr=target_sr,
    )
    stem_files = extract_htdemucs_video_stems(
        project_root / "data" / "raw_backgrounds" / "video_stems",
        target_sr=target_sr,
    )
    return {"demand": demand_files, "video_stems": stem_files}
