# TRACE-Spoof — Master Plan Architetturale, Protocollo Scientifico & Blueprint Open-Source

> **Acronimo Progetto**: **TRACE-Spoof** (*Trajectory, Real-world Acoustics, Codec & Entity-genesis Benchmark for Speech Anti-Spoofing*)
> **Titolo Working Paper**: *"TRACE-Spoof: Auditing Speech Deepfake Detectors Across Diffusion Trajectories, Phantom Voice Design, and In-the-Wild Opus Channels"*
> **Repository / CLI Open-Source**: `trace-spoof` / comando CLI `tracespoof`
> **Workspace Root**: `F:\Progetti\trace-spoof`
> **Lingue Protocollo**: Bilingue controllato **`EN + IT`** (`10` speaker Inglese + `10` speaker Italiano)
> **Deliverable Finali**:
> 1. **Paper Scientifico Peer-Reviewed** (Target primario: *Interspeech* / *ICASSP* / *ASVspoof Workshop*; estensione journal: *IEEE TIFS* / *Computer Speech & Language*).
> 2. **Toolkit & Benchmark Suite Open-Source** (Codice framework sotto licenza **Apache-2.0**; protocollo e corpus generato con *OmniVoice* sotto licenza accademica **CC BY-NC 4.0**).

---

## Indice Generale

1. [Visione Scientifica, Domande di Ricerca e Ipotesi Formali (`H1`–`H4`)](#1-visione-scientifica-domande-di-ricerca-e-ipotesi-formali-h1h4)
2. [Specifiche Hardware Verificate & Governance della VRAM (4 GB Isolation Rule)](#2-specifiche-hardware-verificate--governance-della-vram-4-gb-isolation-rule)
3. [Runbook Completo di Inizializzazione da Zero (Bootstrap Copy-Paste)](#3-runbook-completo-di-inizializzazione-da-zero-bootstrap-copy-paste)
4. [Disegno Sperimentale Fattoriale & Protocollo Anti-Confounder](#4-disegno-sperimentale-fattoriale--protocollo-anti-confounder)
5. [Architettura delle 8 Pipeline Rigide (`P0`–`P7`) & Gate Bloccanti (`G0`–`G7`)](#5-architettura-delle-8-pipeline-rigide-p0p7--gate-bloccanti-g0g7)
6. [Architettura del Progetto Open-Source (`tracespoof` Package & CLI)](#6-architettura-delle-classi-e-del-progetto-open-source-tracespoof)
7. [Blueprint del Paper Scientifico (Mappa Sezioni, Tabelle e Figure Auto-Generate)](#7-blueprint-del-paper-scientifico-mappa-sezioni-tabelle-e-figure-auto-generate)
8. [Budget Computazionale, Storage e Roadmap Operativa per Milestone](#8-budget-computazionale-storage-e-roadmap-operativa-per-milestone)

---

## 1. Visione Scientifica, Domande di Ricerca e Ipotesi Formali (`H1`–`H4`)

La letteratura attuale sullo Speech Anti-Spoofing (*ASVspoof 2019/2021/5*, *MLAAD*, *WaveFake*) presenta tre lacune critiche rispetto agli scenari operativi contemporanei (note vocali truffa su WhatsApp/Telegram e pipeline moderne di video dubbing automatico):

1. ** Trattamento statico dei generatori a diffusione**: i TTS vengono valutati a un singolo punto operativo di default, ignorando come la **traiettoria di campionamento iterativo (`steps ∈ {8, 16, 32}`)** modifichi gli artefatti spettrali e di fase su cui si appoggiano i detector.
2. **Assunzione implicita del Voice Cloning**: quasi tutti i dataset costruiscono campioni *spoof* clonando identità umane esistenti (`clone_voice`), trascurando il **Parametric Voice Design (`design_voice`)**, che sintetizza *Phantom Speakers* (identità vocali stabili prive di corrispettivo biologico reale).
3. **Gap tra laboratorio WAV e canali social/dubbing**: nel mondo reale una voce sintetica viene quasi sempre immersa in un **background acustico ambientale** (o nella traccia residuale `preserve_bg` separata da un video) e subito dopo compressa con il codec percettivo **`libopus`** (`16–32 kbps`), il cui modello psicoacustico elimina proprio le componenti ad alta frequenza non udibili dall'orecchio umano ma decisive per molti detector forensi.

### Ipotesi Sperimentali Formalizzate

| ID | Ipotesi Scientifica Testabile | Variabili Indipendenti | Predizione & Impatto sul Paper |
| :--- | :--- | :--- | :--- |
| **`H1`** | **Dipendenza dalla Traiettoria di Diffusione**: l'EER cresce monotonicamente passando da `steps=8` a `steps=32` nei detector raw-waveform (`AASIST`, `RawNet2`), mentre i modelli SSL (`XLS-R`, `WavLM`) mostrano minore sensibilità agli step in condizione pulita `C0`. | `steps ∈ {8, 16, 32}` a parità di testo e `profile_id` | Dimostra se i detector rilevano "rumore di sotto-convergenza diffusiva" invece di vere incongruenze prosodiche/articolatorie. |
| **`H2`** | **Asimmetria *Phantom Design* vs *Zero-Shot Cloning***: i *Phantom Speakers* (`design_voice`) presentano una regolarità latente diversa dai cloni zero-shot (`clone_voice`), producendo uno shift sistematico delle distribuzioni LLR e della calibrazione ($C_{\text{llr}}$) anche a parità di motore generativo. | `source ∈ {cloned, designed}` su identico corpus lessicale EN+IT | Primo audit controllato intra-motore che isola l'effetto della *genesi dell'identità* a parità esatta di vocoder/architettura diffusiva. |
| **`H3`** | **Crollo Sinergico (*Super-Additive Degradation*)**: la combinazione di mixing ambientale reale (`preserve_bg` / rumore `+5 dB`) **seguita** da codifica `libopus 32k` (`C4b`) degrada EER e minDCF in modo super-additivo rispetto ai due fattori presi singolarmente (`C2` e `C3b`). | `cond ∈ {C0, C1, C2, C3a, C3b, C4a, C4b}` simmetriche su bonafide e spoof | Spiega perché i detector da `<1%` EER in laboratorio falliscono sulle note vocali WhatsApp/Telegram e sui video doppiati. |
| **`H4`** | **Vantaggio del Pre-Training Denoising SSL**: backbone auto-supervisionati addestrati con *masked speech denoising* (`WavLM-Base+`) mantengono una migliore separabilità in `C3/C4` rispetto a backbone SSL puramente predittivi (`Wav2Vec2-XLS-R`) e modelli raw-waveform, e tale tenuta varia tra `EN` (in-domain per molti detector) e `IT` (cross-lingual). | `detector ∈ {AASIST, RawNet2, SSL-AASIST, WavLM-Probe}` × `lang ∈ {en, it}` | Fornisce linee guida architetturali concrete per la progettazione della prossima generazione di detector forensi. |

---

## 2. Specifiche Hardware Verificate & Governance della VRAM (4 GB Isolation Rule)

L'intero sistema è ingegnerizzato attorno all'ambiente verificato sulla macchina di sviluppo:

- **OS & Shell**: Windows x64, PowerShell 7 (`pwsh`).
- **GPU**: `NVIDIA GeForce GTX 1650` (`4096 MiB` VRAM totali, architettura Turing `sm_75`, driver `621.47`).
- **Package Manager**: `uv 0.13.12` (usato per isolare un ambiente Python `3.12` dedicato, indipendente dal Python `3.14` di sistema, garantendo compatibilità 100% con wheel precompilate PyTorch CUDA `cu124`, `torchaudio`, `duckdb`, `soundfile`, `onnxruntime-gpu`).
- **DSP Engine**: `ffmpeg version 9.1-full_build` con supporto nativo `libopus` e filtro `soxr`.
- **Motore TTS Locale**: `VoiceStudio v2026.1125.0` con engine `omnivoice` su CUDA, esposto via MCP Streamable HTTP su `http://127.0.0.1:3802/mcp/` (header `X-OmniVoice-Client-Id: claude-code`).
- **Storage**: Disco `F:\` (`134.55 GB` liberi; budget totale stimato progetto completo `< 15 GB`).

### Regola Ferrea di Isolamento Hardware (*Sequential GPU Mutex*)

Con `VoiceStudio` (`omnivoice`) caricato in memoria grafica, la VRAM residua sulla GTX 1650 è di circa **`2.34 GB`**. Caricare contemporaneamente `Wav2Vec2-XLS-R-300M` o `HTDemucs` su CUDA causerebbe `CUDA out of memory` o thrashing su RAM di sistema. Pertanto le pipeline rispettano una **separazione fisica rigorosa in tre stadi**:

```mermaid
flowchart LR
    subgraph StageA["GPU STAGE A: Solo VoiceStudio Attivo"]
        P1["P1: Voice Registry"] --> P2["P2: Diffusion Synthesis"]
    end
    subgraph StageB["CPU STAGE B: 100% CPU Deterministic DSP"]
        P3["P3: LUFS + Background Mixing + libopus"]
    end
    subgraph StageC["GPU STAGE C: VoiceStudio Spento - 4 GB VRAM ai Detector"]
        P4["P4: Detector Zoo fp16"] --> P5["P5: Spectral & ECAPA Forensics"]
    end
    StageA --> StageB --> StageC
```

- **Regola programmatica**: `P4` interroga `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits` all'avvio e **rifiuta di partire** (exit code `75`) se la VRAM libera è inferiore a **`3200 MiB`**, istruendo l'utente a chiudere prima il backend VoiceStudio.

---

## 3. Runbook Completo di Inizializzazione da Zero (Bootstrap Copy-Paste)

Questa sezione contiene **tutto** il necessario per inizializzare `F:\Progetti\trace-spoof` da zero senza alcuna ambiguità.

### 3.1 Creazione Alberatura Directory e `.gitignore`

Eseguire in PowerShell dalla root `F:\Progetti\trace-spoof`:

```powershell
Set-Location "F:\Progetti\trace-spoof"

$dirs = @(
    "configs",
    "sql",
    "data\raw_bonafide\en",
    "data\raw_bonafide\it",
    "data\raw_backgrounds\demand",
    "data\raw_backgrounds\video_stems",
    "data\master_wav\bonafide",
    "data\master_wav\cloned\steps_08",
    "data\master_wav\cloned\steps_16",
    "data\master_wav\cloned\steps_32",
    "data\master_wav\designed\steps_08",
    "data\master_wav\designed\steps_16",
    "data\master_wav\designed\steps_32",
    "data\matrix_eval",
    "data\checkpoints",
    "data\store",
    "src\tracespoof\pipelines",
    "src\tracespoof\dsp",
    "src\tracespoof\detectors",
    "src\tracespoof\forensics",
    "src\tracespoof\metrics",
    "tests",
    "paper\generated\tables",
    "paper\generated\figures",
    "paper\sections"
)

foreach ($d in $dirs) {
    New-Item -ItemType Directory -Path $d -Force | Out-Null
}
```

Creare `.gitignore` nella root:

```gitignore
.venv/
__pycache__/
*.pyc
data/raw_bonafide/
data/raw_backgrounds/
data/master_wav/
data/matrix_eval/
data/checkpoints/
data/store/*.duckdb*
data/store/*.safetensors
*.wav
*.opus
*.ogg
!paper/generated/**
```

### 3.2 File `pyproject.toml` e Setup Ambiente Virtuale `uv` (Python `3.12` + CUDA `cu124`)

Salvare `F:\Progetti\trace-spoof\pyproject.toml`:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "tracespoof"
version = "0.1.0"
description = "TRACE-Spoof: Speech Anti-Spoofing Benchmark & Auditing Toolkit across Diffusion Trajectories, Voice Genesis, and In-the-Wild Opus Channels"
readme = "plan.md"
license = { text = "Apache-2.0" }
requires-python = "==3.12.*"
dependencies = [
    "torch>=2.5.1",
    "torchaudio>=2.5.1",
    "numpy>=1.26.4,<2.2",
    "scipy>=1.14.1",
    "soundfile>=0.12.1",
    "soxr>=0.5.0",
    "pyloudnorm>=0.1.1",
    "duckdb>=1.1.3",
    "pyarrow>=18.0.0",
    "pydantic>=2.10.0",
    "pyyaml>=6.0.2",
    "httpx>=0.28.0",
    "mcp>=1.2.0",
    "transformers>=4.47.0",
    "safetensors>=0.4.5",
    "datasets>=3.2.0",
    "speechbrain>=1.0.2",
    "demucs>=4.0.1",
    "typer>=0.15.1",
    "rich>=13.9.4",
    "matplotlib>=3.9.3",
    "seaborn>=0.13.2",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.3.4",
    "ruff>=0.8.4",
]

[project.scripts]
tracespoof = "tracespoof.cli:app"

[[tool.uv.index]]
name = "pytorch-cu124"
url = "https://download.pytorch.org/whl/cu124"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu124" }]
torchaudio = [{ index = "pytorch-cu124" }]

[tool.hatch.build.targets.wheel]
packages = ["src/tracespoof"]

[tool.ruff]
line-length = 100
target-version = "py312"
```

Comandi di installazione ambiente:

```powershell
Set-Location "F:\Progetti\trace-spoof"
uv python install 3.12
uv venv --python 3.12
uv sync --all-extras

# Smoke test immediato GPU + PyTorch + Audio
uv run python -c "import torch, torchaudio, duckdb, soundfile; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3.3 File di Configurazione Master (`configs/*.yaml`)

#### A. `configs/experiment_matrix.yaml`

```yaml
project:
  name: "TRACE-Spoof"
  version: "1.0.0"
  master_seed: 20261207
  code_license: "Apache-2.0"
  benchmark_license: "CC-BY-NC-4.0"

voicestudio:
  mcp_url: "http://127.0.0.1:3802/mcp/"
  client_id_header: "claude-code"
  primary_engine: "omnivoice"
  ablation_engine: "supertonic3"
  request_timeout_s: 180
  max_retries: 2

corpus:
  languages:
    en:
      dataset_id: "openslr/librispeech_asr"
      split: "test.clean"
      license: "CC-BY-4.0"
      num_speakers: 10        # 5 male, 5 female
      utterances_per_speaker: 25
    it:
      dataset_id: "facebook/multilingual_librispeech"
      config: "italian"
      split: "test"
      license: "CC-BY-4.0"
      num_speakers: 10        # 5 male, 5 female
      utterances_per_speaker: 25
  enrollment:
    min_duration_s: 11.0
    max_duration_s: 16.0
    min_snr_db: 25.0
  eval_utterance:
    min_duration_s: 3.5
    max_duration_s: 9.5

synthesis:
  diffusion_steps: [8, 16, 32]
  speed: 1.0
  format: "wav"
  trim_engine_silence: true
  qc_min_rms_dbfs: -45.0
  qc_peak_ceiling_dbfs: -0.5
  qc_asr_sample_rate: 0.10    # Verifica ASR automatica sul 10% stratificato + outlier durata

dsp_channels:
  target_sample_rate_hz: 16000
  archive_sample_rate_hz: 24000
  target_lufs: -23.0
  true_peak_limit_dbtp: -1.0
  conditions:
    C0_clean_wav:
      bg_snr_db: null
      codec: "pcm_s16le"
      bitrate_kbps: null
    C1_opus_16k:
      bg_snr_db: null
      codec: "libopus"
      bitrate_kbps: 16
      opus_app: "voip"
    C2_opus_32k:
      bg_snr_db: null
      codec: "libopus"
      bitrate_kbps: 32
      opus_app: "audio"
    C3a_bg15_wav:
      bg_snr_db: 15.0
      codec: "pcm_s16le"
      bitrate_kbps: null
    C3b_bg05_wav:
      bg_snr_db: 5.0
      codec: "pcm_s16le"
      bitrate_kbps: null
    C4a_wild15_opus32:
      bg_snr_db: 15.0
      codec: "libopus"
      bitrate_kbps: 32
      opus_app: "audio"
    C4b_wild05_opus32:
      bg_snr_db: 5.0
      codec: "libopus"
      bitrate_kbps: 32
      opus_app: "audio"

evaluation:
  bootstrap_iterations: 2000
  confidence_level: 0.95
  asvspoof5_dcf:
    p_target: 0.95
    c_miss: 1.0
    c_fa: 10.0
```

#### B. `configs/voice_design_grid.yaml` (20 *Phantom Speakers* già validati sulla grammatica `describe_voice`)

> **Invariante Linguistico**: per i 10 profili `en` vengono variati anche gli accenti inglesi supportati; per i 10 profili `it` l'accento inglese resta `Auto` (omesso) passando `language: "it"` a `design_voice`, così da preservare fonetica italiana nativa pura senza interferenze anglofone. Tutti i token seguenti restituiscono `unmatched: []` su `describe_voice`.

```yaml
designed_profiles:
  # === ENGLISH PHANTOM SPEAKERS (10: 5 Female, 5 Male) ===
  - id: "DSN_EN_F01"
    lang: "en"
    gender: "female"
    description: "female, young adult, moderate pitch, american accent"
  - id: "DSN_EN_F02"
    lang: "en"
    gender: "female"
    description: "female, middle-aged, low pitch, british accent"
  - id: "DSN_EN_F03"
    lang: "en"
    gender: "female"
    description: "female, young adult, high pitch, australian accent"
  - id: "DSN_EN_F04"
    lang: "en"
    gender: "female"
    description: "female, elderly, low pitch, canadian accent"
  - id: "DSN_EN_F05"
    lang: "en"
    gender: "female"
    description: "female, young adult, moderate pitch, indian accent, whisper"
  - id: "DSN_EN_M01"
    lang: "en"
    gender: "male"
    description: "male, middle-aged, moderate pitch, american accent"
  - id: "DSN_EN_M02"
    lang: "en"
    gender: "male"
    description: "male, young adult, low pitch, british accent"
  - id: "DSN_EN_M03"
    lang: "en"
    gender: "male"
    description: "male, elderly, very low pitch, american accent"
  - id: "DSN_EN_M04"
    lang: "en"
    gender: "male"
    description: "male, teenager, high pitch, canadian accent"
  - id: "DSN_EN_M05"
    lang: "en"
    gender: "male"
    description: "male, middle-aged, low pitch, australian accent, whisper"

  # === ITALIAN PHANTOM SPEAKERS (10: 5 Female, 5 Male) ===
  - id: "DSN_IT_F01"
    lang: "it"
    gender: "female"
    description: "female, young adult, moderate pitch"
  - id: "DSN_IT_F02"
    lang: "it"
    gender: "female"
    description: "female, middle-aged, low pitch"
  - id: "DSN_IT_F03"
    lang: "it"
    gender: "female"
    description: "female, teenager, very high pitch"
  - id: "DSN_IT_F04"
    lang: "it"
    gender: "female"
    description: "female, elderly, low pitch"
  - id: "DSN_IT_F05"
    lang: "it"
    gender: "female"
    description: "female, middle-aged, moderate pitch, whisper"
  - id: "DSN_IT_M01"
    lang: "it"
    gender: "male"
    description: "male, young adult, moderate pitch"
  - id: "DSN_IT_M02"
    lang: "it"
    gender: "male"
    description: "male, middle-aged, low pitch"
  - id: "DSN_IT_M03"
    lang: "it"
    gender: "male"
    description: "male, elderly, very low pitch"
  - id: "DSN_IT_M04"
    lang: "it"
    gender: "male"
    description: "male, young adult, high pitch"
  - id: "DSN_IT_M05"
    lang: "it"
    gender: "male"
    description: "male, middle-aged, low pitch, whisper"
```

#### C. `configs/detectors.yaml` (Calibrato per `< 2.5 GB` VRAM sulla GTX 1650)

```yaml
hardware_guard:
  min_free_vram_mib: 3200
  sample_rate_hz: 16000
  window_samples: 64600       # ~4.0375s standard ASVspoof / AASIST / SSL-AASIST
  multi_crop_eval: 3          # Media deterministica su 3 crop equidistanti per audio > 4.5s

detectors:
  aasist:
    family: "raw_graph_attention"
    repo_source: "clovaai/aasist"
    weights_file: "data/checkpoints/AASIST.pth"
    precision: "fp32"         # 297K params (~400 MiB VRAM), fp32 per stabilita' Sinc/Graph
    batch_size: 16
    score_polarity: "positive_bonafide"

  rawnet2:
    family: "raw_sincconv_gru"
    repo_source: "asvspoof-baseline/rawnet2"
    weights_file: "data/checkpoints/RawNet2.pth"
    precision: "fp32"         # ~600 MiB VRAM
    batch_size: 16
    score_polarity: "positive_bonafide"

  ssl_aasist_xlsr:
    family: "ssl_wav2vec2_graph"
    backbone_hf: "facebook/wav2vec2-xls-r-300m"
    weights_file: "data/checkpoints/SSL_AASIST_LA.pth"
    precision: "fp16"         # ~1.85 GiB VRAM in fp16 a batch_size=6 sulla GTX 1650
    batch_size: 6
    score_polarity: "positive_bonafide"

  wavlm_forensic:
    family: "ssl_denoising_attentive"
    backbone_hf: "microsoft/wavlm-base-plus"
    weights_file: "data/checkpoints/WavLM_BasePlus_Spoof.pth"
    precision: "fp16"         # ~1.10 GiB VRAM in fp16 a batch_size=8
    batch_size: 8
    score_polarity: "positive_bonafide"
```

### 3.4 Schema SQL Transazionale (`sql/schema.sql` per `manifest.duckdb`)

Salvare `F:\Progetti\trace-spoof\sql\schema.sql`:

```sql
CREATE TABLE IF NOT EXISTS run_environment (
    run_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    master_seed BIGINT NOT NULL,
    gpu_name VARCHAR NOT NULL,
    driver_version VARCHAR NOT NULL,
    ffmpeg_version VARCHAR NOT NULL,
    voicestudio_version VARCHAR NOT NULL,
    voicestudio_engine VARCHAR NOT NULL,
    config_sha256 VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS speakers (
    speaker_id VARCHAR PRIMARY KEY,         -- es. EN_SPK_01, IT_SPK_01
    lang VARCHAR NOT NULL,                  -- 'en' | 'it'
    gender VARCHAR NOT NULL,                -- 'male' | 'female'
    source_dataset VARCHAR NOT NULL,
    original_speaker_key VARCHAR NOT NULL,
    enroll_wav_path VARCHAR NOT NULL,
    enroll_sha256 VARCHAR NOT NULL,
    enroll_duration_s DOUBLE NOT NULL,
    enroll_ref_text VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS voice_profiles (
    profile_key VARCHAR PRIMARY KEY,        -- es. CLN_EN_SPK_01 | DSN_EN_F01
    voicestudio_profile_id VARCHAR UNIQUE NOT NULL,
    source_kind VARCHAR NOT NULL,           -- 'cloned' | 'designed'
    lang VARCHAR NOT NULL,
    gender VARCHAR NOT NULL,
    linked_speaker_id VARCHAR,              -- FK logica verso speakers per 'cloned', NULL per 'designed'
    design_description VARCHAR,             -- Popolato solo per 'designed'
    matched_attrs_json VARCHAR,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS prompts (
    prompt_id VARCHAR PRIMARY KEY,          -- es. EN_PRM_001 .. EN_PRM_250, IT_PRM_001 .. IT_PRM_250
    speaker_id VARCHAR NOT NULL,            -- Speaker bonafide proprietario della frase reale
    lang VARCHAR NOT NULL,
    transcript VARCHAR NOT NULL,
    char_len INTEGER NOT NULL,
    bonafide_raw_id VARCHAR NOT NULL        -- Garantisce disgiunzione da enroll_wav
);

CREATE TABLE IF NOT EXISTS master_utterances (
    master_id VARCHAR PRIMARY KEY,          -- es. BON_EN_PRM_001 | CLN_S16_EN_PRM_001 | DSN_S32_EN_PRM_001
    prompt_id VARCHAR NOT NULL,
    lang VARCHAR NOT NULL,
    label VARCHAR NOT NULL,                 -- 'bonafide' | 'spoof'
    source_kind VARCHAR NOT NULL,           -- 'bonafide' | 'cloned' | 'designed'
    speaker_cluster_id VARCHAR NOT NULL,    -- Unita' di cluster per lo Speaker-Stratified Bootstrap
    profile_key VARCHAR,
    diffusion_steps INTEGER,                -- NULL per bonafide, 8 | 16 | 32 per spoof
    engine_id VARCHAR,                      -- 'human' | 'omnivoice' | 'supertonic3'
    wav_path VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    sample_rate_hz INTEGER NOT NULL,
    duration_s DOUBLE NOT NULL,
    generation_time_s DOUBLE,
    active_rms_dbfs DOUBLE NOT NULL,
    peak_dbfs DOUBLE NOT NULL,
    status VARCHAR NOT NULL                 -- 'VALIDATED' | 'FAILED_QC'
);

CREATE TABLE IF NOT EXISTS eval_trials (
    trial_id VARCHAR PRIMARY KEY,           -- {master_id}__{condition_id}
    master_id VARCHAR NOT NULL,
    condition_id VARCHAR NOT NULL,          -- C0_clean_wav .. C4b_wild05_opus32
    lang VARCHAR NOT NULL,
    label VARCHAR NOT NULL,
    source_kind VARCHAR NOT NULL,
    speaker_cluster_id VARCHAR NOT NULL,
    diffusion_steps INTEGER,
    bg_track_id VARCHAR,
    bg_offset_s DOUBLE,
    target_snr_db DOUBLE,
    measured_snr_db DOUBLE,
    codec VARCHAR NOT NULL,
    bitrate_kbps INTEGER,
    eval_wav_path VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    duration_s DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_gates (
    gate_id VARCHAR PRIMARY KEY,            -- G0 .. G7
    passed BOOLEAN NOT NULL,
    checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metrics_json VARCHAR NOT NULL
);
```

---

## 4. Disegno Sperimentale Fattoriale & Protocollo Anti-Confounder

### 4.1 Cardinalità Esatta della Matrice Principale (`EN + IT`)

1. **Parlanti Reali (`bonafide`)**: $20$ parlanti ($10$ `en` = $5\text{M}+5\text{F}$; $10$ `it` = $5\text{M}+5\text{F}$).
2. **Enunciati per Parlante**: $25$ enunciati disgiunti dall'audio di enrollment $\Rightarrow \mathbf{500}$ **Master Bonafide** ($250$ `en` + $250$ `it`).
3. **Profili Sintetici**:
   - $20$ profili `cloned` (`1:1` dai $20$ parlanti reali) $\times 25$ frasi (le stesse frasi del parlante accoppiato) $\times 3$ step (`8, 16, 32`) $= \mathbf{1\,500}$ **Master Cloned**.
   - $20$ profili `designed` (*Phantom Speakers* stratificati) $\times 25$ frasi (accoppiate `1:1` per lingua/genere alle stesse $500$ trascrizioni) $\times 3$ step (`8, 16, 32`) $= \mathbf{1\,500}$ **Master Designed**.
4. **Totale Master Lossless**: $500 + 1\,500 + 1\,500 = \mathbf{3\,500}$ **Master WAV**.
5. **Moltiplicatore Canali Simmetrici (`7` condizioni `C0`–`C4b`)**:
   $$3\,500 \times 7 = \mathbf{24\,500} \text{ file di trial (} 3\,500 \text{ bonafide} + 21\,000 \text{ spoof)}$$
6. **Inferenze Detector (`4` architetture)**:
   $$24\,500 \times 4 = \mathbf{98\,000} \text{ log-likelihood score forensi}$$

### 4.2 I Cinque Invarianti Anti-Confounder (Garanzia Reviewer-Proof)

1. **Invariante di Simmetria di Canale (*No Codec/Noise Shortcut*)**: nei protocolli primari *Condition-Matched*, i punteggi di `spoof` nella condizione $C_k$ vengono confrontati **esclusivamente** contro i punteggi di `bonafide` sottoposti alla **medesima condizione $C_k$** (stesso target `-23.0 LUFS`, stesso segmento di background acustico allo stesso SNR, stesso encoder `libopus` allo stesso bitrate).
2. **Invariante di Allineamento Lessicale**: `bonafide`, `cloned` e `designed` pronunciano esattamente lo stesso multinsieme di $500$ frasi. Nessuna differenza di EER può derivare da parole o fonemi diversi.
3. **Invariante di Disgiunzione Biometrica (*Zero Enrollment Leakage*)**: per ogni parlante `SPK_i`, l'audio usato per `clone_voice` proviene da un capitolo/sessione diverso da quelli delle $25$ frasi `bonafide` di test.
4. **Invariante di Accoppiamento del Rumore (`Deterministic Noise Pairing`)**: data una frase base `prompt_id` (es. `IT_PRM_042`), la selezione della traccia di sottofondo e l'offset temporale dipendono solo da `HMAC_SHA256(master_seed, prompt_id)`. Di conseguenza, il file `bonafide`, i 3 file `cloned` (`8, 16, 32`) e i 3 file `designed` (`8, 16, 32`) di `IT_PRM_042` ricevono **al campione esatto lo stesso identico spezzone di rumore ambientale**.
5. **Invariante di Loudness Pre-Codec**: tutti i segnali entrano in `libopus` normalizzati a `-23.0 LUFS` con true-peak $\le -1.0\text{ dBTP}$, impedendo che differenze di guadagno tra VoiceStudio e registrazioni reali alterino l'allocazione dinamica dei bit dell'encoder Opus.

---

## 5. Architettura delle 8 Pipeline Rigide (`P0`–`P7`) & Gate Bloccanti (`G0`–`G7`)

Ogni pipeline è progettata come modulo autonomo in `src/tracespoof/pipelines/p{k}_*.py`, invocabile via CLI (`tracespoof run -p P0`), **idempotente** (rieseguirla non duplica dati e riprende dal punto di interruzione) e protetta da un **Gate Bloccante `Gk`**: la pipeline $P_{k+1}$ legge la tabella `pipeline_gates` in `manifest.duckdb` e abortisce immediatamente se `G_{k}.passed != TRUE`.

---

### Pipeline `P0` — Environment, Governance & MCP Handshake
- **Stadio Hardware**: CPU + check passivo MCP.
- **Input**: `pyproject.toml`, `configs/*.yaml`, `sql/schema.sql`.
- **Sequenza Operativa**:
  1. Valida i 3 file YAML tramite modelli `Pydantic v2` (`StrictConfigModel`).
  2. Inizializza `data/store/manifest.duckdb` eseguendo `sql/schema.sql`.
  3. Interroga `ffmpeg -codecs` verificando la presenza di `libopus` in encoding/decoding e `soxr` nei filtri.
  4. Esegue handshake JSON-RPC 2.0 Streamable HTTP (`initialize` → `tools/call: check_health`) verso `http://127.0.0.1:3802/mcp/` con header `X-OmniVoice-Client-Id: claude-code`.
  5. Registra l'ambiente verificato e l'hash SHA-256 della configurazione in `run_environment`.
- **Gate Bloccante `G0`**:
  - `torch.cuda.is_available() == True`
  - `libopus` disponibile in `ffmpeg`
  - Spazio libero su `F:\ >= 25.0 GB`
  - `voicestudio.status == "ok"` e `voicestudio.engine == "omnivoice"`

---

### Pipeline `P1` — Bonafide Curation, Background Stem Extraction & Voice Identity Registry
- **Stadio Hardware**: CPU (streaming dataset) + GPU leggera per registrazione `clone_voice` / `design_voice` via VoiceStudio.
- **Input**: Stream HuggingFace `datasets` (*LibriSpeech test.clean*, *MLS Italian test*), dataset *DEMAND*, 6 brevi clip video documentari/conversazionali CC-BY.
- **Sequenza Operativa**:
  1. **Selezione Speaker Bilanciata**: estrae deterministicamente (ordinamento lessicografico hashato col `master_seed`) `5M + 5F` per `en` e `5M + 5F` per `it` aventi almeno `35` enunciati distinti di durata `3.5–9.5 s`.
  2. **Costruzione Enrollment Reference Disgiunto**: per ogni speaker seleziona `2–3` enunciati di un capitolo dedicato, applica trim dei silenzi di testa/coda (`-40 dBFS`), li concatena con `150 ms` di cross-room silence fino a `12–15 s` (`enroll_ref_{spk}.wav`) e **banna** quel capitolo dal pool di test. Dal pool residuo estrae `25` enunciati per `prompts` e `master_utterances (bonafide)`.
  3. **Preparazione Doppio Pool di Background Acustici**:
     - *Scene Ambientali Pure (`DEMAND`)*: `DKITCHEN` (domestico), `OOFFICE` (ufficio), `PCAFETER` (bar/caffetteria), `PSTATION` / `SPSQUARE` (strada urbana).
     - *Stem Residuali da Video Dubbing (`preserve_bg` simulation)*: applica `demucs` (`htdemucs`, modello `two-stems=vocals`) su 6 tracce audio tratte da video reali CC-BY, salvando la traccia `no_vocals.wav` in `data/raw_backgrounds/video_stems/`. Questo cattura i **veri artefatti di separazione sorgente** (micro-residui spettrali e pumping del background) presenti nei video doppiati automaticamente con `preserve_bg=true`.
  4. **Registrazione dei 20 Profili `cloned` in VoiceStudio**:
     - Invoca `clone_voice` passando `ref_audio_path` (o `ref_audio_base64` se fuori da `OMNIVOICE_MCP_BASE_PATH`), `ref_text` esatto, `language` (`"en"` o `"it"`) e `consent_basis="speaker_permission"` (attestato dalla licenza pubblica CC-BY 4.0 dei corpus accademici registrata in `speakers`).
  5. **Validazione & Registrazione dei 20 Profili `designed` (*Phantom Speakers*)**:
     - Per ciascuna voce in `configs/voice_design_grid.yaml`, invoca prima `describe_voice(description)` verificando `unmatched == []`, poi invoca `design_voice(name, description, language)` salvando `voicestudio_profile_id` e gli attributi mappati in `voice_profiles`.
- **Gate Bloccante `G1`**:
  - `COUNT(speakers) == 20` (`10 en`, `10 it`, `5M/5F` per lingua)
  - `COUNT(prompts) == 500` e intersezione `enroll` $\cap$ `eval == 0`
  - `COUNT(voice_profiles) == 40` (`20 cloned`, `20 designed`), tutti verificati in `list_voices` con zero token `unmatched`

---

### Pipeline `P2` — Diffusion Trajectory Synthesis (`GPU Stage A`)
- **Stadio Hardware**: **GPU Stage A** (solo VoiceStudio attivo su GTX 1650).
- **Input**: Tabelle `prompts` e `voice_profiles` in `manifest.duckdb`.
- **Sequenza Operativa**:
  1. Costruisce in memoria la coda deterministica di $3\,000$ task: per ogni `prompt_id` ($1\dots 500$), accoppia il profilo `cloned` dello stesso speaker e il profilo `designed` corrispondente (stessa lingua e genere), ciascuno declinato su `steps ∈ {8, 16, 32}`.
  2. Filtra i task già marcati `VALIDATED` in `master_utterances` (resume istantaneo).
  3. Per ogni task chiama `generate_speech(text=transcript, profile_id=..., language=lang, steps=k, speed=1.0, format="wav", trim_engine_silence=True)`.
  4. Scrive il WAV in file temporaneo `.part`, verifica integrità header RIFF/WAVE, misura:
     - durata $d_{\text{synth}}$, RMS attivo (dBFS), picco massimo (dBFS),
     - rapporto di durata $r = d_{\text{synth}} / d_{\text{bonafide}}$.
  5. **Quality Control & Auto-Retry**: se $r \notin [0.40, 2.60]$ oppure `active_rms_dbfs < -45.0` (generazione muta o collassata), scarta il file e ripete fino a `max_retries = 2`. Sul `10%` stratificato dei file esegue `transcribe` per certificare il Word Error Rate del sintetizzatore pulito.
  6. Rinomina atomicamente `.part` → `.wav` e fa commit della riga in `master_utterances`.
- **Gate Bloccante `G2`**:
  - `COUNT(master_utterances WHERE status='VALIDATED') == 3500` (`500 bonafide` + `1500 cloned` + `1500 designed`)
  - Tutti i `3500` SHA-256 corrispondono ai file fisici su disco; zero file con `NaN`/`Inf` o durata `< 1.0 s`.

---

### Pipeline `P3` — Symmetric Acoustic Mixing & Opus Codec Chain (`CPU Stage B`)
- **Stadio Hardware**: **100% CPU** (parallelizzabile su worker multi-core Python `ProcessPoolExecutor`).
- **Input**: `3.500` file `master_utterances` + pool `raw_backgrounds/`.
- **Sequenza Operativa Matematica per ogni Master $x(t)$**:
  1. **Resampling & Loudness Normalization (`C0_clean_wav`)**:
     - Ricampiona $x(t)$ a $f_s = 16\,000\text{ Hz}$ mono float64 con `soxr` (`VHQ` preset).
     - Calcola la loudness integrata $L_x$ secondo **ITU-R BS.1770-4** (`pyloudnorm`) e scala a $-23.0\text{ LUFS}$. Se il picco supera $-1.0\text{ dBTP}$, applica soft-knee true-peak limiting identico per tutte le classi.
     - Esporta `C0_clean_wav` in PCM 16-bit signed (`pcm_s16le`) con dithering TPDF deterministico.
  2. **Mixing Ambientale Calibrato su Potenza Vocale Attiva (`C3a_bg15_wav`, `C3b_bg05_wav`)**:
     - Determina tramite hash deterministico `HMAC_SHA256(seed, prompt_id)` la traccia background $b(t)$ (`50%` *DEMAND* + `50%` *Video Stems `preserve_bg`*) e l'offset iniziale $t_0$, estraendo un segmento della stessa lunghezza di $x_{\text{C0}}(t)$ con fade-in/out di `15 ms`.
     - Calcola la potenza attiva del parlato $P_{\text{speech}}$ tramite rilevatore di attività ITU-T P.56 (escludendo le pause inter-parola!) e la potenza media del segmento rumore $P_{\text{bg}}$.
     - Per ciascun target $\text{SNR}_{\text{dB}} \in \{+15.0, +5.0\}$, applica il fattore di scala esatto:
       $$g(\text{SNR}_{\text{dB}}) = \sqrt{\frac{P_{\text{speech}}}{P_{\text{bg}} \cdot 10^{\text{SNR}_{\text{dB}} / 10}}}$$
       $$y_{\text{mix}}(t) = \alpha \cdot \left( x_{\text{C0}}(t) + g \cdot b(t) \right)$$
       dove $\alpha \le 1.0$ è un fattore di headroom costante per gruppo `prompt_id` se e solo se il mix supera `-1.0 dBTP` (preservando il rapporto segnale/rumore al centesimo di dB!).
  3. **Transcodifica `libopus` Real-World (`C1`, `C2`, `C4a`, `C4b`)**:
     - Invoca `ffmpeg 9.1` via pipe in memoria (zero I/O temporaneo superfluo su SSD) con due passaggi esatti (encode Ogg/Opus → decode a `16 kHz` PCM16 per i detector):
       ```text
       # Encode (es. C2 / C4 a 32 kbps profilo WhatsApp/Telegram):
       ffmpeg -nostdin -y -i input.wav -c:a libopus -b:a 32k -vbr on -application audio -ar 48000 temp.opus
       # Decode uniforme verso front-end detector 16 kHz:
       ffmpeg -nostdin -y -i temp.opus -af "aresample=resampler=soxr:precision=28" -ar 16000 -ac 1 -c:a pcm_s16le out_eval.wav
       ```
       *(Nota tecnica: Opus opera internamente a `48 kHz` fullband; lasciare che `libopus` codifichi a `48 kHz` e ricampionare in uscita a `16 kHz` riproduce fedelmente la catena reale di decodifica di un client mobile/forense!).*
- **Gate Bloccante `G3`**:
  - `COUNT(eval_trials) == 24500`
  - Errore assoluto $|\text{SNR}_{\text{misurato}} - \text{SNR}_{\text{target}}| \le 0.20\text{ dB}$ sul `100%` dei file `C3*` e `C4*`
  - Verifica parità esatta per condizione: per ogni $C_k$, esattamente `500` trial `bonafide` e `3000` trial `spoof`.

---

### Pipeline `P4` — Multi-Architecture Detector Zoo Inference (`GPU Stage C`)
- **Stadio Hardware**: **GPU Stage C** (VoiceStudio spento; VRAM libera $\ge 3200\text{ MiB}$ verificata all'avvio).
- **Input**: `24.500` file `eval_trials` + `configs/detectors.yaml`.
- **Sequenza Operativa**:
  1. **Hardware Guard & Checkpoint Verification**: controlla VRAM libera e verifica gli hash SHA-256 dei 4 checkpoint pre-addestrati in `data/checkpoints/` (scaricandoli automaticamente dai repository ufficiali se mancanti).
  2. **Calibration Smoke Test (Pre-Gate)**: valuta i 4 modelli su un mini-set di riferimento *ASVspoof 2019 LA* (o set sintetico di calibrazione noto) per accertare polarità LLR positiva per `bonafide` e negativa per `spoof`.
  3. **Framing Deterministico Multi-Crop**: invece di troncare ciecamente ai primi `4.04 s` (`64600` campioni) o fare padding casuale (fonte nota di non-riproducibilità in `AASIST`!), per clip più corte applica *repeat-padding deterministico*, mentre per clip $> 4.5\text{ s}$ estrae `K = 3` finestre equidistanti (`inizio`, `centro`, `fine`) mediando gli LLR.
  4. **Esecuzione Sequenziale per Modello** (carica 1 modello → inferisce tutti i `24.500` trial → svuota cache CUDA `torch.cuda.empty_cache()` → modello successivo):
     - `aasist` (`fp32`, `batch_size=16`)
     - `rawnet2` (`fp32`, `batch_size=16`)
     - `ssl_aasist_xlsr` (`torch.amp.autocast('cuda', dtype=torch.float16)`, `batch_size=6`)
     - `wavlm_forensic` (`torch.amp.autocast('cuda', dtype=torch.float16)`, `batch_size=8`)
  5. Salva `data/store/scores.parquet` (`98.000` righe) ed estrae gli embedding penultimi sui `3.500` trial `C0` + `3.500` trial `C4b` in `data/store/embeddings.safetensors`.
- **Gate Bloccante `G4`**:
  - `98.000` score presenti senza alcun `NaN` o `±Inf`
  - EER dei detector su condizione baseline inglese pulita `C0 (EN)` coerente coi valori di letteratura (nessun bug di normalizzazione ampiezza `[-1, 1]` vs `int16`).

---

### Pipeline `P5` — Mechanistic Acoustic, Spectral & Speaker-Manifold Forensics
- **Stadio Hardware**: CPU + GPU leggera (`ECAPA-TDNN` da SpeechBrain, `< 700 MiB` VRAM).
- **Input**: `eval_trials`, `scores.parquet`, `embeddings.safetensors`.
- **Sequenza Operativa**:
  1. **Analisi Spettrale Differenziale ($\Delta\text{PSD}$ & Roll-Off)**:
     - Calcola la densità spettrale di potenza di Welch (finestra Hann `1024`, overlap `50%`) mediata sui segmenti vocalizzati per `(source_kind, diffusion_steps, condition_id)` nelle 4 sotto-bande forensi:
       - $B_1: [0, 1]\text{ kHz}$ (fondamentale e prime armoniche),
       - $B_2: [1, 2]\text{ kHz}$ (formanti vocaliche centrali),
       - $B_3: [2, 4]\text{ kHz}$ (formanti alte / frizione consonanti),
       - $B_4: [4, 8]\text{ kHz}$ (alta frequenza / artefatti di diffusione e taglio psicoacustico).
     - Calcola anche **Spectral Flatness**, **Phase Group-Delay Variance** e **Modulation Spectrum Energy (`2–16 Hz`)**.
  2. **Esperimento Controfattuale di Occlusione in Banda (*Sub-Band Causal Attribution*)**:
     - Su un subset stratificato di `700` file in `C0_clean_wav`, applica filtri FIR a fase lineare che attenuano una banda $B_j$ alla volta (sostituendola con rumore gaussiano abbinato in potenza o notch zero-phase) e riesegue i 4 detector, misurando $\Delta\text{LLR}(B_j)$: dimostra **causalmente** quale banda di frequenza sostiene la decisione di ciascun detector a `steps=8` rispetto a `steps=32`!
  3. **Geometria del Manifold Identitario (`ECAPA-TDNN`)**:
     - Estrae gli speaker embedding `192-dim` con `speechbrain/spkrec-ecapa-voxceleb` sui `3.500` master `C0`.
     - Calcola:
       - **Fedeltà di Clonazione**: similarità coseno `bonafide(SPK_i)` vs `cloned(SPK_i, steps=k)`.
       - **Dispersione Intra-Profilo (*Identity Tightness*)**: varianza coseno tra le 25 frasi di uno stesso `designed` (*Phantom Speaker*) rispetto a `cloned` e `bonafide` (testa se le voci `design_voice` sono "innaturalmente iper-stabili" o al contrario più disperse).
       - **Distanza dal Manifold Biologico**: distanza $k$-NN nel piano degli embedding tra i 20 *Phantom Speakers* e la distribuzione dei parlanti umani reali.
- **Gate Bloccante `G5`**:
  - `data/store/acoustics.parquet` completo e matrice di attribuzione causale per tutte le 4 bande × 4 detector popolata.

---

### Pipeline `P6` — Biometric Statistical Evaluation & Auto-LaTeX Compiler
- **Stadio Hardware**: CPU.
- **Input**: `scores.parquet`, `acoustics.parquet`, `manifest.duckdb`.
- **Sequenza Operativa**:
  1. **Protocolli di Valutazione Calcolati**:
     - **Protocollo A (*Condition-Matched Factorials*)**: per ogni tupla `(detector, lang ∈ {ALL, en, it}, condition ∈ C0..C4b, source ∈ {ALL, cloned, designed}, steps ∈ {ALL, 8, 16, 32})`, confronta `spoof` contro i `bonafide` della stessa lingua e **stessa condizione $C_k$**.
     - **Protocollo B (*Cross-Condition Calibration Shift*)**: fissa la soglia decisionale ottima $\tau^*_{\text{C0}}$ calcolata in laboratorio su `C0_clean_wav` e misura **Actual DCF (`actDCF`)**, **False Acceptance Rate (FAR — deepfake che passano come umani!)** e **$C_{\text{llr}}$** quando il sistema riceve audio reale `C1..C4b` senza ricalibrazione.
  2. **Metriche Rigorose Standard ASVspoof**:
     - **ROCCH-EER (%)** tramite inviluppo convesso PAV (*Pool Adjacent Violators*).
     - **minDCF & actDCF** coi priors *ASVspoof 5* ($P_{\text{tar}}=0.95, C_{\text{miss}}=1, C_{\text{fa}}=10$).
     - **$C_{\text{llr}}$** (*Log-Likelihood-Ratio Cost* in bit, Brümmer & du Preez) previa trasformazione affine LLR calibrata su `C0` o *prior-weighted logistic calibration*.
  3. **Inferenza Statistica Non-Parametrica (*Speaker-Stratified Cluster Bootstrap*)**:
     - Esegue $B = 2\,000$ iterazioni bootstrap ricampionando con reinserimento i **cluster parlante (`speaker_cluster_id`)** (non le singole frasi!), producendo intervalli di confidenza `[CI_2.5%, CI_97.5%]` e test di ipotesi appaiati per `H1` (`steps=32 - steps=8`), `H2` (`designed - cloned`), `H3` (`interazione C4b - (C2 + C3b - C0)`), `H4` (`WavLM - XLSR` in `C4b`), con correzione per confronti multipli di **Holm-Bonferroni**.
  4. **Compilazione Automatica Artefatti Editoriali**:
     - Scrive tutte le costanti numeriche in `paper/generated/results_macros.tex` (es. `\newcommand{\eerAasistCleanS08}{...}`).
     - Esporta le 4 tabelle LaTeX `booktabs` in `paper/generated/tables/tab1..tab4.tex`.
     - Genera le 5 figure vettoriali PDF (DejaVu Sans incorporato, colori e marcatori distinti) in `paper/generated/figures/fig1..fig5.pdf`.
- **Gate Bloccante `G6`**:
  - Zero macro `NaN`/`TODO` in `results_macros.tex`; tutte le 4 tabelle e 5 figure generate e non vuote.

---

### Pipeline `P7` — Dual-Deliverable Packaging (LaTeX Paper + Open-Source Release)
- **Stadio Hardware**: CPU.
- **Input**: `paper/`, `src/tracespoof/`, `tests/`.
- **Sequenza Operativa**:
  1. Esegue l'intera suite `pytest` e il linter `ruff check src tests`.
  2. Verifica la CLI pubblica `tracespoof --help` e un ciclo end-to-end `tracespoof audit` su un mini-fixture sintetico di 10 file (per garantire che un utente GitHub esterno possa usare il tool senza avere l'intero corpus da 12 GB).
  3. Genera il pacchetto di rilascio protocolli (`protocol_manifests_v1.parquet` + script di riproduzione deterministici + `CITATION.cff` + `DATA_LICENSE_CC_BY_NC_4.0.md` + `LICENSE` Apache-2.0).
  4. Compila `paper/main.tex` (se `pdflatex`/`tectonic` è presente sul sistema) verificando zero riferimenti o macro non risolte.
- **Gate Finale `G7`**:
  - `pytest` 100% verde, build wheel `uv build` completata senza errori, paper compilabile senza undefined citations/macros.

---

## 6. Architettura delle Classi e del Progetto Open-Source (`tracespoof`)

Affinché il progetto non sia "codice usa-e-getta da paper", ma un **vero strumento open-source riutilizzabile dalla community di Audio Forensics**, `src/tracespoof/` è progettato attorno a **due interfacce estensibili (`Protocol`)** e una **CLI a 5 comandi**:

### 6.1 Contratti Estensibili (`Plugin Protocols`)

```python
from typing import Protocol
import numpy as np

class SynthesisBackend(Protocol):
    """Permette di collegare VoiceStudio MCP o qualsiasi altro TTS futuro."""
    def health_check(self) -> dict: ...
    def clone_voice(self, name: str, ref_wav: str, ref_text: str, lang: str) -> str: ...
    def design_voice(self, name: str, description: str, lang: str) -> str: ...
    def synthesize(self, text: str, profile_id: str, lang: str, steps: int, out_wav: str) -> dict: ...

class SpoofDetector(Protocol):
    """Permette a chiunque di testare il proprio detector PyTorch o ONNX."""
    detector_id: str
    def load(self, device: str) -> None: ...
    def score_batch(self, waveforms_16k: np.ndarray) -> np.ndarray:
        """Restituisce LLR float32: valori piu' alti = piu' probabile bonafide."""
        ...
```

### 6.2 Interfaccia CLI Pubblica (`tracespoof`)

1. `tracespoof init [--config configs/experiment_matrix.yaml]` — Esegue `P0` e valida l'ambiente locale.
2. `tracespoof run --pipeline <P0|P1|P2|P3|P4|P5|P6|P7|ALL>` — Esegue le pipeline del benchmark con barre di avanzamento `rich`, logging strutturato e verifica automatica dei gate `G0..G7`.
3. `tracespoof degrade <input_dir> <output_dir> --preset <whatsapp-opus32|voip-opus16|dubbing-bg05>` — **Utility standalone ad altissimo valore open-source**: chiunque può usarla su *qualsiasi* dataset vocale per applicare la catena normalizzata ITU-R BS.1770-4 + mixing SNR ITU-T P.56 + `libopus`.
4. `tracespoof audit --detector-onnx <model.onnx> --manifest data/store/manifest.duckdb --out report/` — Valuta un detector esterno di terze parti sull'intera matrice `TRACE-Spoof` producendo istantaneamente la scheda di robustezza forense (EER, minDCF, $C_{\text{llr}}$, CI 95%).
5. `tracespoof report` — Rigenera tutte le tabelle LaTeX, macro e figure del paper dal manifest DuckDB e dagli artefatti locali di P4 e P5.

---

## 7. Blueprint del Paper Scientifico (Mappa Sezioni, Tabelle e Figure Auto-Generate)

Target formato primario: **Interspeech / ICASSP** (`4` pagine di contenuto tecnico denso + `1` pagina solo bibliografia; espandibile a `10–12` pagine per *IEEE TIFS*).

### Struttura Sezioni

1. **Introduction** (`~0.75 pp.`): Il divario tra EER `< 1%` sui benchmark WAV puliti e i fallimenti operativi sulle note vocali social (`libopus` + rumore) e sui nuovi *Phantom Speakers* generati tramite *Parametric Voice Design*; sintesi dei 3 contributi chiave (protocollo fattoriale simmetrico `TRACE-Spoof` EN+IT, studio meccanicistico della traiettoria di diffusione + genesi identità, rilascio toolkit open-source `tracespoof`).
2. **Threat Model & The TRACE-Spoof Protocol** (`~1.0 p.`): Formalizzazione matematica dei 3 assi ortogonali (`Source × Diffusion Steps × Symmetric Channel`), prevenzione del *Channel Shortcut*, estrazione stem residuali `preserve_bg` via *HTDemucs*, calibrazione SNR ITU-T P.56 e normalizzazione `-23 LUFS`.
3. **Detector Zoo & Forensic Metrics** (`~0.5 p.`): Razionale della scelta delle 4 famiglie (`AASIST`, `RawNet2`, `SSL-AASIST XLS-R`, `WavLM-Base+`), protocolli *Condition-Matched* vs *Cross-Condition Calibration Shift*, ROCCH-EER, minDCF, $C_{\text{llr}}$ e *Speaker-Stratified Bootstrap*.
4. **Experimental Results** (`~1.0 p.`): Verifica quantitativa delle ipotesi `H1` (traiettoria `8 → 16 → 32`), `H2` (`designed` vs `cloned`), `H3` (crollo sinergico `preserve_bg + libopus`), `H4` (tenuta differenziale `WavLM` vs `XLS-R` e confronto cross-linguale `EN` vs `IT`).
5. **Mechanistic Spectral & Manifold Analysis** (`~0.5 p.`): Evidenze fisiche da `P5` ($\Delta\text{PSD}$, occlusione causale nelle bande `4–8 kHz`, geometria `ECAPA-TDNN` dei *Phantom Speakers*).
6. **Conclusion, Limitations & Ethics Statement** (`~0.25 p.`): Raccomandazioni pratiche per il training/calibrazione di detector anti-spoofing resilienti ai codec social e governance etica (licenza CC BY-NC 4.0, solo sorgenti pubbliche CC-BY).

### Mappa Esatta Figure & Tabelle → Pipeline Generatrice

| Elemento | Contenuto Visualizzato | Pipeline Sorgente | Path Output |
| :--- | :--- | :---: | :--- |
| **Fig. 1** | Diagramma architetturale della matrice simmetrica `TRACE-Spoof` (Bonafide vs Cloned vs Phantom Designed × Diffusione × Canali) | `P6` (Matplotlib) | `paper/generated/figures/fig1_protocol.pdf` |
| **Fig. 2** | Curve di EER (con barre verticali per gli IC al 95%) lungo `steps ∈ {8, 16, 32}` per `cloned` vs `designed` attraverso `C0`, `C2 (Opus 32k)` e `C4b (BG 5dB + Opus 32k)` | `P6` | `paper/generated/figures/fig2_trajectory_eer.pdf` |
| **Fig. 3** | **Spettro Differenziale $\Delta\text{PSD}$ + Heatmap di Occlusione Causale per Sotto-Banda (`0–8 kHz`)**: confronta C0, C2 e C4b per lo spettro e misura la variazione assoluta media dello score sui soli spoof C0 per l’occlusione | `P5` + `P6` | `paper/generated/figures/fig3_spectral_causality.pdf` |
| **Fig. 4** | Percentuale di campioni accettati in funzione della soglia LLR e metriche di calibrazione ($C_{\text{llr}}$ / FAR a soglia fissa $\tau^*_{\text{C0}}$) tra `C0` e `C4b` | `P6` | `paper/generated/figures/fig4_calibration_shift.pdf` |
| **Fig. 5** | Geometria `ECAPA-TDNN` (PCA via SVD sui 3.500 embedding C0, similarità intra-speaker e fedeltà della clonazione per numero di passi) | `P5` + `P6` | `paper/generated/figures/fig5_phantom_manifold.pdf` |
| **Tab. 1** | Statistiche del corpus `TRACE-Spoof` (`EN` + `IT`, durate, SNR, bitrate, cardinalità) | `P6` | `paper/generated/tables/tab1_corpus.tex` |
| **Tab. 2** | **Tabella Master Condition-Matched**: EER (%) e minDCF `[±CI 95%]` per i 4 detector sulle 7 condizioni `C0..C4b` | `P6` | `paper/generated/tables/tab2_main_results.tex` |
| **Tab. 3** | Analisi Fattoriale Disaggregata: `Phantom Designed` vs `Zero-Shot Cloned` × `Steps (8, 16, 32)` + $p$-value Holm-Bonferroni | `P6` | `paper/generated/tables/tab3_genesis_steps.tex` |
| **Tab. 4** | Confronto Cross-Linguale (`EN` vs `IT`) e Cross-Condition `actDCF` / $C_{\text{llr}}$ a soglia di laboratorio bloccata | `P6` | `paper/generated/tables/tab4_crosslingual_calib.tex` |

---

## 8. Budget Computazionale, Storage e Roadmap Operativa per Milestone

Stime calibrate su **`NVIDIA GeForce GTX 1650 (4 GB VRAM)`** + SSD **`F:\` (`134.55 GB` liberi)**:

| Milestone | Pipeline | Carico Hardware Principale | Tempo Stimato su Macchina Locale | Spazio Disco Cumulato | Deliverable Verificabile |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **M1 — Foundation & Bootstrap** | `P0` | CPU + Handshake MCP | `~10–15 min` (setup codice + venv) | `~2.5 GB` (`.venv` CUDA) | Gate `G0` verde, CLI `tracespoof` attiva, `manifest.duckdb` inizializzato |
| **M2 — Corpus & Voice Registry** | `P1` | Rete + CPU + VoiceStudio MCP | `~25–40 min` | `~4.0 GB` | Gate `G1` verde, `500` bonafide curati, stem `HTDemucs` pronti, `40` profili in VoiceStudio |
| **M3 — Diffusion Synthesis** | `P2` | **GPU Stage A** (`VoiceStudio`) | `~3.5 – 5.0 ore` (riprendibile a blocchi) | `~5.2 GB` (`3.500` WAV) | Gate `G2` verde, `3.000` master sintetici `8/16/32` validati |
| **M4 — Acoustic & Codec Matrix** | `P3` | **CPU Multi-Core** (`ffmpeg` + DSP) | `~35–50 min` | `~11.5 GB` (`24.500` WAV) | Gate `G3` verde, matrice simmetrica `C0..C4b` completa a SNR esatto |
| **M5 — Detector Zoo & Forensics** | `P4` + `P5` | **GPU Stage C** (`4 GB` isolati `fp16`) | `~1.5 – 2.5 ore` | `~14.2 GB` (con checkpoint) | Gate `G4` + `G5` verdi, `98.000` score + causalità spettrale + embedding ECAPA |
| **M6 — Stats, Paper & OSS Release** | `P6` + `P7` | CPU (`Bootstrap` + LaTeX + `pytest`) | `~15–20 min` (calcolo) + stesura testo | **`< 14.5 GB` totali** | Gate `G6` + `G7` verdi, `paper/main.pdf` compilato + pacchetto `tracespoof v0.1.0` |

### Ordine Operativo Consigliato per la Prossima Sessione
1. Impostare **`F:\Progetti\trace-spoof`** come workspace attivo in Antigravity IDE.
2. Avviare la **Milestone M1 (`P0`)**: eseguire lo script di bootstrap della Sezione 3, scrivere i moduli core (`schemas.py`, `mcp_client.py`, `p0_bootstrap.py`, `cli.py`) e superare il **Gate `G0`**.
3. Procedere sequenzialmente da **`M2` (`P1`)** a **`M6` (`P6`–`P7`)**, validando un gate alla volta senza mai saltare i controlli di integrità.

---

## 9. Appendice As-Built (Stato Effettivo Verificato `G0`–`G7`, 2026-12-17)

Tutte le pipeline **`P0`–`P7`** hanno superato i relativi gate bloccanti (`G0`–`G7 PASSED`). Scostamenti ingegneristici verificati rispetto al blueprint iniziale:

1. **VoiceStudio MCP (`P0`–`P2`)**: migrato a VoiceStudio standard `v0.6.1` sulla porta `http://127.0.0.1:3900/mcp/` (runtime su `F:\AI\VoiceStudioPro\runtime\VoiceStudio`). In `p2_synthesis.py` soglia `MIN_DURATION_RATIO` portata da `0.40` a `0.30` per `BON_EN_PRM_069.wav` (41% pause); `3500/3500` master validati (`G2 PASSED`).
2. **Symmetric DSP & Opus (`P3`)**: `24500/24500` trial completati su 6 worker CPU in 18m 50s con `max_abs_snr_error_db = 0.0 dB` (`G3 PASSED`).
3. **Detector Zoo & 4 GB VRAM (`P4`)**:
   - Checkpoint SSL nativi `transformers` (`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` e `DavidCombei/wavLM-base-Deepfake_V2`) in `F:\AI\huggingface` (evitato `fairseq` su Windows/Python 3.12).
   - Pesi `HFSequenceDetector` caricati in `fp16` nativo (`.half()`) + forward hook sul solo ultimo layer (`output_hidden_states=False`), riducendo il picco VRAM XLS-R da `3852 MiB` a `965 MiB`; aggiunto `_safe_infer` OOM-safe.
   - `RawNet2` (`caa-speech-detection-asvspoof2019/rawnet2-plateau`): corretto il banco SincConv lineare a `min_low_hz=0.0, min_band_hz=0.0` (passo `62.5 Hz`, `sign=-1`), portando `C0 EN ΔLLR` da `-0.61` a `+28.71` (`6.21%` EER su `C0`).
   - Batch finali in `configs/detectors.yaml`: `aasist=8`, `rawnet2=8`, `ssl_aasist_xlsr=8`, `wavlm_forensic=12`. `98000/98000` score finiti (`G4 PASSED`).
4. **Forensica Meccanicistica (`P5`)**: Welch PSD su `24.500` file, occlusione causale Butterworth zero-phase (`B1..B4`) su `700×4×4 = 11.200` valutazioni, `ECAPA-TDNN` su `3.500` file `C0` (`G5 PASSED`).
5. **Statistiche & Auto-LaTeX (`P6`)**: `B=2000` cluster bootstrap, `32` test `H1`–`H4` con Holm-Bonferroni, `129` macro LaTeX, `4` tabelle `booktabs`, `5` figure PDF vettoriali (proiezione 2D di `fig5` via SVD/PCA deterministica NumPy senza dipendenze esterne) (`G6 PASSED`).
6. **Release & Auditing (`P7`)**: implementato `tracespoof audit` (supporto `.onnx` via extra `[audit]` `onnxruntime` + TorchScript `.pt`/`.ts` nativo), esportazione `data/store/protocol_manifests_v1.parquet` (`24.500` righe), stesura completa [paper/main.tex](paper/main.tex) + [paper/references.bib](paper/references.bib) con verifica di macro, figure e citazioni e compilazione tramite `tectonic paper/main.tex`, `pytest`, `ruff` e `uv build` (`G7 PASSED`).

---

## 10. Evoluzione TRACE-Spoof 2.0 (Stato Verificato `G8`–`G20`, 2026-12-19)

Il programma **`TRACE-Spoof 2.0`** ([PLAN_V2.md](PLAN_V2.md)) ha esteso il baseline storico `D0` (mantenuto crittograficamente immutabile) fino al **Livello di Completamento L4 + predisposizione L5** (`Benchmark 2.0`, `Toolkit 0.1.0, obiettivo 1.0.0`, `Rapporto 2.0`, `Open 1.0`):

- **Fase 1 (`P8`–`P13`, `G8`–`G13 PASSED`)**: audit integrità SHA-256 `D0`, QC ASR Whisper, metriche indipendenti + audit FP16/FP32, inferenza bootstrap a cluster (`B=2.000`), sensibilità confondenti (framing, offset comune, LOSO/LOBO) e simulazioni di potenza gerarchiche (`5.000` repliche, `P13`).
- **Fase 2 (`P14`–`P16`, `G14`–`G16 PASSED`, Scenario B)**: preregistrazione congelata (`docs/preregistration_protocol_v2.{json,md}`, tag `prereg-v2.0`), 60 nuovi parlanti MLS EN+IT (`D1=12`, `D2=48`), `2.994` master (`0` nuovi cloni senza `EXPLICIT_CONSENT`), `20.958` trial a 7 canali con offset comune, `83.832` score, calibrazione congelata su `D1` e conferma cieca su `D2` (`B=10.000`, Holm-Bonferroni).
- **Fase 3 (`P17`–`P18`, `G17`–`G18 PASSED`)**: secondo generatore `D3` (**Supertonic-3 ONNX CPU**, `640` master, `4.480` trial, `17.920` score) e corpus esterno `D4` (**`mueller91/MLAAD-tiny`** `CC-BY-NC-4.0`, 64 modelli TTS EN + MLS disgiunto, `994` master, `4.970` trial, `19.880` score) + matrice cross-coorte `D0/D2/D3/D4` che dimostra l'inversione totale di ranking su `C4b` (`RawNet2` #1 su `D2` `22.49%`, `SSL-AASIST` #1 su `D3` `28.29%`, `WavLM-Forensic` #1 su `D4` `33.73%`) e il divario sistematico di calibrazione tra SSL (`+0.02–0.15`) e raw-waveform (`+0.65–1.19`).
- **Inventario verificato** di [219.632 punteggi](reports/v2/tables/tab01_corpus_overview.csv), incluse le ripetizioni. D0 contribuisce con 98.000 punteggi, D1 con 16.800, D2 con 67.032, D3 con 17.920 e D4 con 19.880.
- **Finalizzazione (`P19`–`P20`, `G19`–`G20`)**: verifica CPU-only `R1` su tutte le `104/104` celle `D0/D2/D3/D4` + `R2` CPU (`<= 1e-5` LLR), 22 tabelle programmatiche, 18 figure PDF+PNG, 3 rapporti PDF compilati con `tectonic` (`reports/v2/`), pacchetti locali `Open 1.0` (`demo_only_missing_class`) / `Reproducible 2.0` / `Restricted` con `0` leak e test di accettazione con `pytest`.

