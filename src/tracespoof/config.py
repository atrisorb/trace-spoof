"""Strict Pydantic v2 configuration models for TRACE-Spoof."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictConfigModel(BaseModel):
    """Base model forbidding unknown YAML keys to prevent silent typos."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# --- experiment_matrix.yaml ---


class ProjectConfig(StrictConfigModel):
    name: str
    version: str
    master_seed: int
    code_license: str
    benchmark_license: str


class VoiceStudioConfig(StrictConfigModel):
    mcp_url: str
    client_id_header: str
    primary_engine: str
    ablation_engine: str
    request_timeout_s: int = Field(gt=0)
    max_retries: int = Field(ge=0)


class LanguageCorpusConfig(StrictConfigModel):
    dataset_id: str
    config: str | None = None
    split: str
    extra_splits: list[str] = Field(default_factory=list)
    license: str
    num_speakers: int = Field(gt=0)
    utterances_per_speaker: int = Field(gt=0)
    eval_min_duration_s: float | None = Field(default=None, gt=0)
    eval_max_duration_s: float | None = Field(default=None, gt=0)


class EnrollmentConfig(StrictConfigModel):
    min_duration_s: float = Field(gt=0)
    max_duration_s: float = Field(gt=0)
    min_snr_db: float

    @model_validator(mode="after")
    def _check_bounds(self) -> EnrollmentConfig:
        if self.min_duration_s >= self.max_duration_s:
            raise ValueError("enrollment.min_duration_s must be < max_duration_s")
        return self


class EvalUtteranceConfig(StrictConfigModel):
    min_duration_s: float = Field(gt=0)
    max_duration_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _check_bounds(self) -> EvalUtteranceConfig:
        if self.min_duration_s >= self.max_duration_s:
            raise ValueError("eval_utterance.min_duration_s must be < max_duration_s")
        return self


class CorpusConfig(StrictConfigModel):
    languages: dict[str, LanguageCorpusConfig]
    enrollment: EnrollmentConfig
    eval_utterance: EvalUtteranceConfig


class SynthesisConfig(StrictConfigModel):
    diffusion_steps: list[int] = Field(min_length=1)
    speed: float = Field(gt=0)
    format: Literal["wav"]
    trim_engine_silence: bool
    qc_min_rms_dbfs: float
    qc_peak_ceiling_dbfs: float
    qc_asr_sample_rate: float = Field(ge=0.0, le=1.0)


class ChannelConditionConfig(StrictConfigModel):
    bg_snr_db: float | None = None
    codec: Literal["pcm_s16le", "libopus"]
    bitrate_kbps: int | None = None
    opus_app: Literal["voip", "audio", "lowdelay"] | None = None

    @model_validator(mode="after")
    def _check_codec_fields(self) -> ChannelConditionConfig:
        if self.codec == "libopus" and (self.bitrate_kbps is None or self.bitrate_kbps <= 0):
            raise ValueError("libopus condition requires positive bitrate_kbps")
        return self


class DspChannelsConfig(StrictConfigModel):
    target_sample_rate_hz: int = Field(gt=0)
    archive_sample_rate_hz: int = Field(gt=0)
    target_lufs: float
    true_peak_limit_dbtp: float
    conditions: dict[str, ChannelConditionConfig] = Field(min_length=1)


class Asvspoof5DcfConfig(StrictConfigModel):
    p_target: float = Field(gt=0.0, lt=1.0)
    c_miss: float = Field(gt=0.0)
    c_fa: float = Field(gt=0.0)


class EvaluationConfig(StrictConfigModel):
    bootstrap_iterations: int = Field(gt=0)
    confidence_level: float = Field(gt=0.0, lt=1.0)
    asvspoof5_dcf: Asvspoof5DcfConfig


class ExperimentMatrixConfig(StrictConfigModel):
    project: ProjectConfig
    voicestudio: VoiceStudioConfig
    corpus: CorpusConfig
    synthesis: SynthesisConfig
    dsp_channels: DspChannelsConfig
    evaluation: EvaluationConfig


# --- voice_design_grid.yaml ---


class DesignedProfileSpec(StrictConfigModel):
    id: str
    lang: Literal["en", "it"]
    gender: Literal["male", "female"]
    description: str = Field(min_length=1)


class VoiceDesignGridConfig(StrictConfigModel):
    designed_profiles: list[DesignedProfileSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique_ids(self) -> VoiceDesignGridConfig:
        ids = [p.id for p in self.designed_profiles]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate designed_profiles IDs found")
        return self


# --- detectors.yaml ---


class HardwareGuardConfig(StrictConfigModel):
    min_free_vram_mib: int = Field(gt=0)
    sample_rate_hz: int = Field(gt=0)
    window_samples: int = Field(gt=0)
    multi_crop_eval: int = Field(ge=1)


class DetectorEntryConfig(StrictConfigModel):
    family: str
    repo_source: str | None = None
    backbone_hf: str | None = None
    weights_file: str
    precision: Literal["fp32", "fp16", "bf16"]
    batch_size: int = Field(ge=1)
    score_polarity: Literal["positive_bonafide", "negative_bonafide"]


class DetectorsConfig(StrictConfigModel):
    hardware_guard: HardwareGuardConfig
    detectors: dict[str, DetectorEntryConfig] = Field(min_length=1)


# --- Aggregated Config Bundle ---


class TraceSpoofConfig(StrictConfigModel):
    experiment: ExperimentMatrixConfig
    voice_design_grid: VoiceDesignGridConfig
    detectors: DetectorsConfig
    config_sha256: str


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return data


def compute_configs_sha256(paths: list[Path]) -> str:
    """Compute a deterministic SHA-256 digest across ordered config files."""
    hasher = hashlib.sha256()
    for p in paths:
        hasher.update(p.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(p.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def load_configs(
    project_root: Path | None = None,
    experiment_config: Path | None = None,
) -> TraceSpoofConfig:
    """Load and strictly validate all three TRACE-Spoof YAML config files."""
    root = project_root or Path.cwd()
    exp_path = experiment_config or (root / "configs" / "experiment_matrix.yaml")
    configs_dir = exp_path.parent
    grid_path = configs_dir / "voice_design_grid.yaml"
    det_path = configs_dir / "detectors.yaml"

    exp = ExperimentMatrixConfig.model_validate(_load_yaml(exp_path))
    grid = VoiceDesignGridConfig.model_validate(_load_yaml(grid_path))
    det = DetectorsConfig.model_validate(_load_yaml(det_path))
    digest = compute_configs_sha256([exp_path, grid_path, det_path])

    return TraceSpoofConfig(
        experiment=exp,
        voice_design_grid=grid,
        detectors=det,
        config_sha256=digest,
    )
