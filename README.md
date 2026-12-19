# TRACE-Spoof 2.0

**T**rajectory, **R**eal-world **A**coustics, **C**odec & **E**ntity-genesis Benchmark for Speech Anti-Spoofing.

> **TRACE-Spoof 2.0 (Benchmark `2.0` / Toolkit `0.1.0`, target `1.0.0` / Report `2.0` / Open `1.0` — Completion Level L4 + L5 local readiness)**
> - **EN Scientific Report**: [`reports/v2/trace_spoof_v2_report_en.pdf`](reports/v2/trace_spoof_v2_report_en.pdf)
> - **IT Executive Synthesis**: [`reports/v2/trace_spoof_v2_sintesi_it.pdf`](reports/v2/trace_spoof_v2_sintesi_it.pdf)
> - **Technical Supplement**: [`reports/v2/trace_spoof_v2_supplement.pdf`](reports/v2/trace_spoof_v2_supplement.pdf)
> - **Preregistration (`prereg-v2.0`)**: [`docs/preregistration_protocol_v2.md`](docs/preregistration_protocol_v2.md)
> - **Governance & Cards**: [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) · [`docs/DETECTOR_CARDS.md`](docs/DETECTOR_CARDS.md) · [`docs/ETHICS.md`](docs/ETHICS.md) · [`docs/LICENSES_MATRIX.md`](docs/LICENSES_MATRIX.md) · [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) · [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)
> - **Legacy v1 Working Paper**: [`paper/main.pdf`](paper/main.pdf) (immutable historical `D0` baseline)

The [cohort inventory](reports/v2/tables/tab01_corpus_overview.csv) covers **219,632 stored scores** across D0–D4, including repeat trials. The [18 figures](reports/v2/figures/) are available as vector PDFs and 220 dpi PNGs. See the [reproduction guide](docs/REPRODUCIBILITY.md#3-rebuilding-the-v2-reports) for input requirements.

### Headline Cross-Cohort Results (`C4b`: +5 dB Noise + Opus 32 kbps, `D1`-Frozen Calibration)

| Cohort | Generator / Corpus | AASIST EER | RawNet2 EER | SSL-AASIST (XLS-R) EER | WavLM-Forensic EER | #1 Leader |
|---|---|---:|---:|---:|---:|---|
| **D0** (Hist.) | OmniVoice (20 spk, 98,000 scores) | 45.41% | **36.45%** | 45.79% | 43.69% | RawNet2 |
| **D2** (Conf.) | OmniVoice Scenario B (48 spk, 67,032 scores) | 45.17% | **22.49%** | 41.54% | 43.05% | **RawNet2** |
| **D3** (Cross-Gen) | Supertonic-3 ONNX CPU (640 masters, 17,920 scores) | 48.88% | 36.42% | **28.29%** | 44.11% | **SSL-AASIST** |
| **D4** (External) | MLAAD-tiny 64 EN models + MLS (994 masters, 19,880 scores) | 46.78% | 37.11% | 42.34% | **33.73%** | **WavLM-Forensic** |

[![EER changes from baseline and calibration penalties on C4b for D2, D3 and D4](reports/v2/figures/fig18_verdict_synthesis.png)](reports/v2/figures/fig18_verdict_synthesis.pdf)

**Key Takeaways**:
1. **Three-way ranking reversal across generators**: No single detector dominates on `C4b` (`D2`: RawNet2, `D3`: SSL-AASIST, `D4`: WavLM-Forensic).
2. **Calibration stability splits SSL vs raw-waveform**: Under `D1`-frozen thresholds, SSL models maintain tiny calibration drift (`actDCF − minDCF` = `+0.02` to `+0.15`), while raw-waveform detectors suffer severe Opus calibration collapse (`+0.65` to `+1.19`).
3. **Confirmatory `H1` on `D2`**: Increasing OmniVoice diffusion steps (`8 → 32`) degrades SSL detectors (`+8.91 pp` XLS-R, `+6.21 pp` WavLM, `p_adj=0.0018`), while `RawNet2` is step-invariant (`+0.37 pp`, equivalent within `±3 pp`).
4. **CPU-only Reproducibility (`R1`)**: All `104/104` cohort × detector × condition cells verified on CPU via `uv run tracespoof research reproduce --from-scores`. External data validation (`D4`) is explicitly distinct from independent third-party code replication (`NOT_YET_PERFORMED_BY_EXTERNAL_REVIEWER`).

---

## v1 Baseline Overview (`D0`)

TRACE-Spoof is a controlled, bilingual (EN + IT) factorial benchmark and an open-source toolkit
(`tracespoof`) for **auditing** speech deepfake detectors. It measures how detector performance shifts
along three axes that existing benchmarks (ASVspoof 2019/2021/5, MLAAD, WaveFake) mostly treat as fixed:

1. **Diffusion trajectory**: the same TTS engine sampled at `steps ∈ {8, 16, 32}`.
2. **Identity genesis**: zero-shot **cloned** voices vs parametric **designed** *Phantom Speakers*
   (voices with no real human counterpart), same engine.
3. **Real-world channel**: ambient/dubbing background mixing and `libopus` compression
   (WhatsApp/Telegram voice notes, automatic video dubbing), applied **symmetrically** to bona fide and spoof.

The full architectural and scientific protocol is in [`plan.md`](plan.md) (Italian).

---

## Research hypotheses

| ID | Hypothesis | Factor(s) |
| --- | --- | --- |
| **H1** | EER of raw-waveform detectors (AASIST, RawNet2) changes monotonically with diffusion steps; SSL detectors are less step-sensitive on clean audio. | `steps ∈ {8,16,32}` |
| **H2** | Designed Phantom Speakers shift LLR distributions and calibration (`Cllr`) relative to zero-shot clones, at identical engine/vocoder. | `source ∈ {cloned, designed}` |
| **H3** | Background mixing **followed by** Opus 32k degrades EER/minDCF super-additively vs either factor alone. | `C0 … C4b` |
| **H4** | Denoising-pretrained SSL backbones (WavLM-Base+) stay more separable under C3/C4 than XLS-R and raw-waveform models, with an EN vs IT (cross-lingual) gap. | detector × language |

## Experimental design

| Item | Count |
| --- | --- |
| Bona fide speakers | 20 (10 EN + 10 IT, 5M/5F each) — LibriSpeech `test.clean`, MLS Italian |
| Bona fide masters | 500 (25 utterances/speaker) |
| Cloned masters | 20 profiles × 25 prompts × 3 steps = **1,500** |
| Designed masters | 20 Phantom profiles × 25 prompts × 3 steps = **1,500** |
| Lossless masters | **3,500** |
| Channel conditions | 7 (table below) → **24,500** trials |
| Detectors | 4 (AASIST, RawNet2, SSL-AASIST XLS-R, WavLM-Base+ probe) → **98,000** scores |

| Condition | Background SNR | Codec |
| --- | --- | --- |
| `C0_clean_wav` | — | PCM 16-bit |
| `C1_opus_16k` | — | libopus 16 kbps (voip) |
| `C2_opus_32k` | — | libopus 32 kbps (audio) |
| `C3a_bg15_wav` | 15 dB | PCM |
| `C3b_bg05_wav` | 5 dB | PCM |
| `C4a_wild15_opus32` | 15 dB | libopus 32 kbps |
| `C4b_wild05_opus32` | 5 dB | libopus 32 kbps |

**Anti-confounder invariants** (see `plan.md` §4.2): condition-matched scoring (spoof in `Ck` only vs bona fide
in `Ck`), lexical alignment (all sources speak the same 500 sentences), zero enrollment leakage, deterministic
noise pairing (`HMAC-SHA256(master_seed, prompt_id)`), and loudness normalisation to −23 LUFS / ≤ −1 dBTP
before the codec.

## Pipelines and gates

Each pipeline is idempotent/resumable and protected by a blocking gate stored in
`data/store/manifest.duckdb` (`pipeline_gates`): `P(k+1)` refuses to run unless `G(k)` passed.

| Milestone | Pipeline | Stage | What it does | Status |
| --- | --- | --- | --- | --- |
| M1 | `P0` | CPU | Config validation, DuckDB schema, FFmpeg/CUDA/disk checks, VoiceStudio MCP handshake | ✅ Gate `G0` PASSED |
| M2 | `P1` | CPU + light GPU | Bona fide curation, DEMAND + HTDemucs background stems, 40 VoiceStudio profiles | ✅ Gate `G1` PASSED |
| M3 | `P2` | **GPU A** (VoiceStudio only) | 3,000 diffusion masters (`8/16/32` steps), QC + auto-retry | ✅ Gate `G2` PASSED (`3,500/3,500`) |
| M4 | `P3` | CPU multi-core | `-23 LUFS` normalisation, ITU-T P.56 SNR background mixing, `libopus` chain → 24,500 trials | ✅ Gate `G3` PASSED (`24,500/24,500`, `0.0 dB` SNR err) |
| M5 | `P4` | **GPU C** (VoiceStudio off) | Detector zoo inference (`AASIST`, `RawNet2`, `XLS-R 300M`, `WavLM-Base+`, OOM-safe 4 GB VRAM) | ✅ Gate `G4` PASSED (`98,000/98,000`, `0` NaN) |
| M5 | `P5` | CPU + light GPU | Welch sub-band PSD (`0–8 kHz`), causal band occlusion (`700×4×4`), ECAPA-TDNN manifold | ✅ Gate `G5` PASSED (`24.5k` acoustics, `11.2k` occlusion, `3.5k` ECAPA) |
| M6 | `P6` | CPU | Protocol A/B metrics, speaker-cluster bootstrap (`B=2000`), `H1`–`H4` Holm-Bonferroni, LaTeX + 5 PDF figures | ✅ Gate `G6` PASSED (`129` macros, `4` tables, `5` PDF figures) |
| M6 | `P7` | CPU | ONNX/TorchScript `tracespoof audit`, `paper/main.tex` verification, `protocol_manifests_v1.parquet`, `uv build` | ✅ Gate `G7` PASSED |

### Headline Experimental Findings (Gate `G6`, `98,000` scores)

| Condition | AASIST EER (%) | RawNet2 EER (%) | XLS-R 300M EER (%) | WavLM-Base+ EER (%) |
| --- | :---: | :---: | :---: | :---: |
| `C0` (Clean WAV) | 32.93 | **6.21** | 34.98 | 27.01 |
| `C1` (Opus 16k) | 35.60 | 37.70 | 37.85 | **33.45** |
| `C2` (Opus 32k) | 33.99 | 37.63 | 31.11 | **27.96** |
| `C3a` (BG 15 dB) | 36.94 | **13.10** | 42.71 | 38.33 |
| `C3b` (BG 5 dB) | 44.48 | **27.97** | 47.24 | 43.69 |
| `C4a` (15 dB + Op32) | 37.42 | **37.31** | 41.47 | 38.10 |
| `C4b` (5 dB + Op32) | 45.41 | **36.45** | 45.79 | 43.69 |

- **Opus Cliff**: RawNet2 dominates on clean WAV (`6.21%` EER, `minDCF=0.173`) but suffers a **6× EER collapse** under `libopus 32k` (`37.63%`, `C_llr=1.734`).
- **Diffusion Trajectory (`H1`, Holm-Bonferroni `p_adj = 0.02`)**: Increasing diffusion steps `8 → 32` significantly degrades SSL detection on clean audio (XLS-R +7.78 pp, WavLM +4.70 pp) and Opus 32 kb/s (XLS-R +7.20 pp, WavLM +4.03 pp).
- **Cross-Lingual Gap (`C0`)**: SSL models show a massive Italian generalization penalty (`XLS-R`: `22.95%` EN vs `44.05%` IT; `WavLM`: `17.07%` EN vs `29.86%` IT).
- **Phantom Speaker Manifold (`ECAPA-TDNN`)**: Zero-shot clones are hyper-consistent (`0.830` intra-speaker cosine vs `0.771` human), whereas parametric Phantom Speakers show strong identity drift (`0.473`, nearest-human cosine distance `0.681 ± 0.113`).

### Verified Detector Zoo (`configs/detectors.yaml`)

| `detector_id` | Architecture | Checkpoint Source | Precision / Batch (4 GB GTX 1650) |
| --- | --- | --- | --- |
| `aasist` | Raw Graph Attention | `clovaai/aasist` (`AASIST.pth`) | `fp32` / `batch_size=8` (✅ completed) |
| `rawnet2` | SincConv + GRU | `caa-speech-detection-asvspoof2019/rawnet2-plateau` (`RawNet2.pth`) | `fp32` / `batch_size=8` (✅ completed) |
| `ssl_aasist_xlsr` | Wav2Vec2 XLS-R 300M | `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | native `fp16` / `batch_size=8` (✅ completed) |
| `wavlm_forensic` | WavLM-Base+ | `DavidCombei/wavLM-base-Deepfake_V2` | native `fp16` / `batch_size=12` (✅ completed) |

> **GPU mutex (4 GB rule).** Developed on a GTX 1650 (4 GB). VoiceStudio must be running for `P1`/`P2`
> and **must be closed** for `P4`/`P5` (P4 exits with code `75` if free VRAM < 3200 MiB).

## Requirements

- Windows x64 + PowerShell 7 (Linux should work but is untested)
- [`uv`](https://docs.astral.sh/uv/) (manages an isolated Python **3.12**; PyTorch CUDA `cu124` wheels)
- NVIDIA GPU with CUDA (≥ 4 GB VRAM)
- `ffmpeg` on `PATH`, built with `libopus` and `soxr`
- VoiceStudio (`v0.6.1+`) with the `omnivoice` engine, exposing MCP Streamable HTTP at `http://127.0.0.1:3900/mcp/`
  (only for `P0`–`P2`)
- `HF_HOME` pointed to a data drive (e.g. `F:\AI\huggingface`) so model caches stay off the OS drive
- ~15 GB free disk (gate `G0` requires ≥ 25 GB free)

## Installation

```powershell
git clone https://github.com/atrisorb/trace-spoof.git trace-spoof
cd trace-spoof
uv sync --extra dev
uv run tracespoof version
```

## Quickstart

```powershell
# M1 — environment + manifest (VoiceStudio running)
uv run tracespoof init

# M2 — corpus curation, backgrounds, 40 voice profiles
uv run tracespoof run -p P1

# M3 — diffusion synthesis (hours; resumable: just re-run the same command)
uv run tracespoof run -p P2
uv run tracespoof run -p P2 --limit 200     # process at most 200 pending items, then stop

# M4 — symmetric acoustic mixing + libopus codec chain (CPU multi-core, resumable)
uv run tracespoof run -p P3 --workers 6

# M5 — close VoiceStudio first (4 GB VRAM mutex), then run detector zoo & forensics
$env:HF_HOME = "F:\AI\huggingface"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
uv run tracespoof run -p P4                 # optional: --detector aasist
uv run tracespoof run -p P5 --workers 6

# M6 — biometric stats, H1–H4 cluster bootstrap, LaTeX tables/macros & 5 vector PDF figures
uv run tracespoof run -p P6                 # or: uv run tracespoof report
```

`P2` can be interrupted at any time (Ctrl+C): every validated file is committed immediately and is
skipped on the next run. Items that failed QC or hit a VoiceStudio/network error are retried on resume.
After 5 consecutive transport failures (backend down) the run stops cleanly and records gate `G2`.

## Paper and figures

Compile the [paper](paper/main.tex) from the repository root with `tectonic paper/main.tex`.
The first build downloads TeX packages. All figure PDFs, tables and macros are checked in,
so reading or compiling the paper requires no audio, GPU or model checkpoints.

| Figure | Reading guide |
| --- | --- |
| [1 · Protocol](paper/generated/figures/fig1_protocol.pdf) | Follow the two sources through seven shared channels and four detectors. |
| [2 · Diffusion](paper/generated/figures/fig2_trajectory_eer.pdf) | Rows separate C0, C2 and C4b. Vertical bars show 95% speaker-cluster bootstrap intervals at each step. |
| [3 · Spectrum](paper/generated/figures/fig3_spectral_causality.pdf) | Bars compare spoof and bona fide power. The heatmap uses only C0 spoof clips and reports mean absolute score changes. |
| [4 · Calibration](paper/generated/figures/fig4_calibration_shift.pdf) | Each curve shows the percentage scoring at or above the threshold. Dots mark C4b spoof FAR at the locked C0 threshold. |
| [5 · Identity](paper/generated/figures/fig5_phantom_manifold.pdf) | PCA shows clean embeddings. Bars report cosine similarities in the original embedding space. |

To recompute results, run `uv run tracespoof report` with the local DuckDB manifest,
G4/G5 passes, scores, acoustics, sub-band attribution, ECAPA tensors and manifold metrics.
Then run `uv run tracespoof run -p P7` to export the protocol, verify the paper,
run the audit smoke test, lint, test and build the package. Without a TeX compiler
P7 checks the paper statically.

## CLI reference

| Command | Description | Status |
| --- | --- | --- |
| `tracespoof version` | Print version | ✅ |
| `tracespoof init [-c CONFIG] [--skip-voicestudio]` | Run `P0` and check gate `G0` | ✅ |
| `tracespoof run -p P0\|P1\|P2\|P3\|P4\|P5\|P6\|P7 [--workers N] [--detector ID] [--limit N]` | Run a pipeline with gate enforcement | ✅ (`P0`–`P7`) |
| `tracespoof degrade IN_DIR OUT_DIR --preset clean-lufs23\|whatsapp-opus32\|voip-opus16\|dubbing-bg05` | Standalone BS.1770 + P.56 SNR + `libopus` degradation for any speech dataset | ✅ |
| `tracespoof report [-c CONFIG]` | Regenerate LaTeX tables, result macros, and vector PDF figures from the manifest and P4/P5 artifacts | ✅ |
| `tracespoof audit --detector-onnx MODEL.onnx\|.pt [--manifest …] [--out report/]` | Audit a third-party ONNX or TorchScript detector on the full matrix | ✅ |

Exit codes: `0` gate passed, `1` gate failed / not yet passed, `2` not implemented, `75` insufficient VRAM.

## Repository layout

```
configs/            experiment_matrix.yaml, voice_design_grid.yaml, detectors.yaml
sql/schema.sql      DuckDB manifest schema
src/tracespoof/     cli.py, config.py (Pydantic), db.py, mcp_client.py, protocols.py
  pipelines/        p0_bootstrap.py, p1_curation.py, p1_backgrounds.py, p2_synthesis.py,
                    p3_degradation.py, p4_inference.py, p5_forensics.py, p6_report.py, p7_release.py
  dsp/              audio_io.py, degradation.py (BS.1770-4, P.56 SNR, libopus pipes)
  detectors/        framing.py, aasist_arch.py, rawnet2_arch.py, zoo.py
  forensics/        spectral.py (Welch sub-band PSD, zero-phase band occlusion)
  metrics/          biometric.py (ROCCH-EER, minDCF/actDCF, C_llr, cluster bootstrap, Holm-Bonferroni)
tests/              pytest suite (no GPU / VoiceStudio needed)
data/               (git-ignored) raw corpora, master WAVs, matrix, checkpoints, manifest.duckdb
paper/              main.tex, references.bib, generated tables, macros and figures
plan.md             full protocol & blueprint (IT)
```

## Inspecting progress

```powershell
uv run python -c "import duckdb; c=duckdb.connect('data/store/manifest.duckdb', read_only=True); print(c.sql('select source_kind, status, count(*) from master_utterances group by all order by all')); print(c.sql('select gate_id, passed, checked_at from pipeline_gates order by gate_id'))"
```

## As-Built Pipeline & Engineering Notes

Key verified implementation details established during execution of `G0`–`G7`:

- **P2 (Synthesis QC & MCP)**: VoiceStudio standard (`v0.6.1+`) runs on `http://127.0.0.1:3900/mcp/`. `MIN_DURATION_RATIO` is set to `0.30` in `p2_synthesis.py` to accommodate bonafide references with long inter-sentence pauses (e.g., `BON_EN_PRM_069.wav`).
- **P3 (Symmetric Channels)**: All 24,500 trials pass `max_abs_snr_error_db = 0.0 dB` via ITU-T P.56 active speech power measurement, ITU-R BS.1770-4 (`-23 LUFS` / `-1.0 dBTP`), and in-memory `ffmpeg` `libopus` pipes.
- **P4 (4 GB VRAM Isolation & Detector Fixes)**:
  - Resumable per-detector shards are saved directly in `data/store/scores_{det}.parquet` and `emb_{det}.safetensors`, then consolidated into `scores.parquet` (98,000 rows) and `embeddings.safetensors`.
  - `RawNet2` uses the exact linear SincConv filterbank of `caa-speech-detection-asvspoof2019/rawnet2-plateau` (`min_low_hz=0.0`, `min_band_hz=0.0`, 128 bands spaced at `62.5 Hz`) with automatic polarity calibration (`sign=-1`).
  - `HFSequenceDetector` (`ssl_aasist_xlsr`, `wavlm_forensic`) uses `transformers`-native checkpoints (no `fairseq` dependency on Windows/Python 3.12), native `.half()` `fp16` weights, and a single last-layer forward hook (`output_hidden_states=False`), reducing peak XLS-R VRAM from `3852 MiB` (PCIe paging) to `965 MiB`.
  - `_safe_infer` automatically catches `torch.cuda.OutOfMemoryError`, clears cache, and halves the batch recursively.
- **P5 (Mechanistic Forensics)**: Welch PSD (`1024` Hann, 50% overlap) on 24,500 trials; zero-phase Butterworth sub-band occlusion (`B1_0_1k..B4_4_8k`) on 700 stratified `C0` clips × 4 detectors (`11,200` rows); `ECAPA-TDNN` (`speechbrain/spkrec-ecapa-voxceleb`) on 3,500 `C0` trials (`192`-dim).
- **P6 (Biometrics & Auto-LaTeX)**: Protocol A/B metrics, speaker-stratified cluster bootstrap (`B=2000`), 32 paired hypothesis tests (`H1`–`H4`) with Holm-Bonferroni correction, `129` alphabetic TeX macros (`paper/generated/results_macros.tex`), 4 `booktabs` tables, and 5 vector PDF figures (using deterministic NumPy SVD/PCA for Fig. 5 without extra ML dependencies).

## Development

```powershell
uv run pytest -q
uv run ruff check src tests --exclude src/tracespoof/detectors/aasist_arch.py
```

## Licensing and ethics

- **Code**: Apache-2.0.
- **Generated benchmark corpus and protocol**: CC BY-NC 4.0 (academic, non-commercial).
- Bona fide audio comes only from public CC-BY 4.0 academic corpora (LibriSpeech, MLS); background stems
  from DEMAND and CC-BY videos. Voice cloning is restricted to these licensed corpus speakers.
- The goal of this project is **defensive**: measuring and improving detector robustness. Synthetic audio is
  released solely for evaluation and must not be used to impersonate real people.

## Citation

Use [CITATION.cff](CITATION.cff) for TRACE-Spoof 2.0. The entry below refers to the historical v1 paper.

```bibtex
@misc{tracespoof2026,
  author = {Sorbello, Adriano},
  title  = {TRACE-Spoof: Auditing Speech Deepfake Detectors Across Diffusion Trajectories,
            Phantom Voice Design, and In-the-Wild Opus Channels},
  year   = {2026},
  note   = {Working paper}
}
```
