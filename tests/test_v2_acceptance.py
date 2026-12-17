"""Extended acceptance tests for TRACE-Spoof 2.0: cohort isolation, preregistration, release PII guard, power, CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tracespoof.cli import app
from tracespoof.research.db import ResearchDB
from tracespoof.research.isolation import (
    audit_cohort_isolation,
    standardized_mean_difference,
    write_preregistration_freeze,
)
from tracespoof.research.p13_power import _estimate_compute_hours, _simulate_hierarchical_power
from tracespoof.research.p20_release import audit_release_candidates
from tracespoof.research.rights import seed_permissions

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "sql" / "research_schema.sql"


def _make_db(tmp_path: Path) -> ResearchDB:
    db = ResearchDB(tmp_path / "research.duckdb")
    db.init_schema(SCHEMA_PATH)
    seed_permissions(db)
    return db


def test_cohort_isolation_detects_speaker_audio_and_text_leakage() -> None:
    clean = [
        {"cohort_id": "D1", "speaker_key_hash": "spk_a", "audio_sha256": "sha_1", "transcript": "Hello world", "lang": "en"},
        {"cohort_id": "D2", "speaker_key_hash": "spk_b", "audio_sha256": "sha_2", "transcript": "Good morning", "lang": "en"},
        # D3 reusing D2 text is explicitly allowed when declared paired
        {"cohort_id": "D3", "speaker_key_hash": "spk_c", "audio_sha256": "sha_3", "transcript": "Good morning!", "lang": "en"},
    ]
    res_ok = audit_cohort_isolation(clean)
    assert res_ok.passed is True
    assert res_ok.declared_paired_overlaps == 1

    # Speaker leak D1 <-> D2
    leaky = clean + [
        {"cohort_id": "D2", "speaker_key_hash": "spk_a", "audio_sha256": "sha_4", "transcript": "Unique text", "lang": "en"},
    ]
    res_bad = audit_cohort_isolation(leaky)
    assert res_bad.passed is False
    assert len(res_bad.speaker_overlaps) == 1

    # Text leak D1 <-> D2 (not allowed!)
    leaky_txt = clean + [
        {"cohort_id": "D2", "speaker_key_hash": "spk_d", "audio_sha256": "sha_5", "transcript": "hello, world!", "lang": "en"},
    ]
    res_txt = audit_cohort_isolation(leaky_txt)
    assert res_txt.passed is False
    assert len(res_txt.text_overlaps) == 1


def test_standardized_mean_difference_balance() -> None:
    a = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    b = np.array([10.05, 11.05, 12.05, 13.05, 14.05])
    assert abs(standardized_mean_difference(a, b)) < 0.10
    c = np.array([20.0, 21.0, 22.0, 23.0, 24.0])
    assert abs(standardized_mean_difference(a, c)) > 5.0
    assert math.isnan(standardized_mean_difference(np.array([1.0]), np.array([2.0])))


def test_preregistration_freeze_requires_d2_blinded(tmp_path: Path) -> None:
    with _make_db(tmp_path) as db:
        jpath, mpath, sha = write_preregistration_freeze(
            db=db,
            out_dir=tmp_path / "freeze",
            design_spec={"n_d2_speakers": 64, "prompts_per_speaker": 12},
            d0_knowledge_summary={"eer_c0_rawnet2": 6.21},
            git_commit="0435c03",
        )
        assert jpath.exists() and mpath.exists() and len(sha) == 64

        # Once D2 is unblinded, prospective freeze MUST be refused
        db.set_control("d2_blinded", {"blinded": False})
        with pytest.raises(RuntimeError, match="already been unblinded"):
            write_preregistration_freeze(
                db=db,
                out_dir=tmp_path / "freeze2",
                design_spec={},
                d0_knowledge_summary={},
                git_commit="0435c03",
            )


def test_release_audit_blocks_pii_clones_and_labels_incomplete_open_as_demo(tmp_path: Path) -> None:
    with _make_db(tmp_path) as db:
        candidates = [
            {"asset_path": "audio/DSN_S08_EN_001.wav", "asset_scope": "cohort:D0:omnivoice_designed", "tier": "open", "label_class": "spoof"},
            {"asset_path": "audio/CLN_S08_EN_001.wav", "asset_scope": "cohort:D0:omnivoice_cloned", "tier": "open", "label_class": "spoof"},
            {"asset_path": "enroll/EN_SPK_01_enroll.wav", "asset_scope": "cohort:D0:omnivoice_designed", "tier": "open", "label_class": "bonafide"},
            {"asset_path": "store/ecapa_embeddings.safetensors", "asset_scope": "cohort:D0:omnivoice_designed", "tier": "open"},
            {"asset_path": "audio/BON_EN_001.wav", "asset_scope": "cohort:D0:librispeech_en", "tier": "open", "label_class": "bonafide"},
        ]
        rep = audit_release_candidates(db, candidates)
        # Only DSN_S08_EN_001.wav is authorized & non-PII -> missing bonafide class -> demo_only
        assert rep["accepted_count"] == 1
        assert rep["rejected_count"] == 4
        assert rep["effective_open_label"] == "demo_only_missing_class"


def test_power_simulation_monotonicity_and_type1_control() -> None:
    rng = np.random.default_rng(2026)
    pw_small, t1_small, _ = _simulate_hierarchical_power(
        n_d2_speakers=16, prompts_per_speaker=8, var_between=4.0, var_within=16.0,
        effect_size=3.0, alpha=0.05, n_sims=1000, rng=rng,
    )
    pw_large, t1_large, _ = _simulate_hierarchical_power(
        n_d2_speakers=64, prompts_per_speaker=12, var_between=4.0, var_within=16.0,
        effect_size=3.0, alpha=0.05, n_sims=1000, rng=rng,
    )
    assert pw_large > pw_small
    assert 0.02 <= t1_small <= 0.09
    assert 0.02 <= t1_large <= 0.09

    c_a = _estimate_compute_hours(80, 12, with_clones=True)
    c_b = _estimate_compute_hours(80, 12, with_clones=False)
    assert c_a["synth_masters"] == 5760
    assert c_b["synth_masters"] == 2880
    assert c_b["est_total_phase2_h"] < c_a["est_total_phase2_h"]


def test_cli_research_dry_run_and_estimate(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["research", "run", "--phase", "1", "--dry-run"])
    assert res.exit_code == 0
    assert "P8, P9, P10, P11, P12, P13" in res.stdout

    # Isolated temp root so test never contends with live data/v2/research.duckdb
    (tmp_path / "sql").mkdir(parents=True, exist_ok=True)
    (tmp_path / "sql" / "research_schema.sql").write_text(SCHEMA_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    res_est = runner.invoke(app, ["research", "estimate", "--budget-hours", "336", "--root", str(tmp_path)])
    assert res_est.exit_code == 0
    assert "336.0" in res_est.stdout
