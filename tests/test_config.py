"""Tests for strict Pydantic v2 YAML configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from tracespoof.config import ExperimentMatrixConfig, load_configs

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_master_configs_valid() -> None:
    cfg = load_configs(project_root=REPO_ROOT)
    assert cfg.experiment.project.name == "TRACE-Spoof"
    assert cfg.experiment.project.master_seed == 20261207
    assert cfg.experiment.synthesis.diffusion_steps == [8, 16, 32]
    assert len(cfg.experiment.dsp_channels.conditions) == 7
    assert len(cfg.voice_design_grid.designed_profiles) == 20
    assert len(cfg.detectors.detectors) == 4
    assert len(cfg.config_sha256) == 64

    en_profiles = [p for p in cfg.voice_design_grid.designed_profiles if p.lang == "en"]
    it_profiles = [p for p in cfg.voice_design_grid.designed_profiles if p.lang == "it"]
    assert len(en_profiles) == 10
    assert len(it_profiles) == 10
    assert sum(p.gender == "female" for p in en_profiles) == 5
    assert sum(p.gender == "female" for p in it_profiles) == 5


def test_strict_config_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        ExperimentMatrixConfig.model_validate({"unknown_top_level_key": 123})
