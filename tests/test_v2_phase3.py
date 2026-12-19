"""Unit tests for Phase 3 pipelines: P17 (D3 Supertonic 3) and P18 (D4 External + Generalization Matrix)."""

from __future__ import annotations

import json
from pathlib import Path

from tracespoof.research.db import ResearchDB
from tracespoof.research.p17_d3_engine import (
    SUPERTONIC_STYLES_F,
    SUPERTONIC_STYLES_M,
    select_d3_prompts,
)
from tracespoof.research.p18_d4_external import (
    D4_CONDITIONS,
    DETECTOR_OVERLAP_MATRIX,
    build_generalization_matrix,
)
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import (
    check_permission,
    default_phase3_permissions,
    seed_permissions,
)


def test_select_d3_prompts_balanced_and_deterministic() -> None:
    """D3 selection must be balanced 160 EN / 160 IT, cover all speakers, and match gender styles."""
    prompts = []
    for lang in ("en", "it"):
        for spk_i in range(24):
            gender = "F" if spk_i < 12 else "M"
            for p_i in range(12):
                prompts.append(
                    {
                        "cohort_id": "D2",
                        "prompt_id": f"D2_{lang}_S{spk_i:02d}_P{p_i:02d}",
                        "participant_id": f"part_{lang}_{spk_i:02d}",
                        "local_speaker_id": f"{lang.upper()}_SPK_{spk_i:02d}",
                        "lang": lang,
                        "gender": gender,
                        "transcript": "sample text",
                    }
                )
    pool = {"prompts": prompts}
    sel1 = select_d3_prompts(pool, master_seed=42, per_lang=160)
    sel2 = select_d3_prompts(pool, master_seed=42, per_lang=160)
    assert sel1 == sel2
    assert len(sel1) == 320
    assert sum(1 for x in sel1 if x["lang"] == "en") == 160
    assert sum(1 for x in sel1 if x["lang"] == "it") == 160
    assert len({x["local_speaker_id"] for x in sel1}) == 48
    for x in sel1:
        if x["gender"] == "F":
            assert x["d3_style"] in SUPERTONIC_STYLES_F
        else:
            assert x["d3_style"] in SUPERTONIC_STYLES_M


def test_phase3_rights_enforce_mlaad_noncommercial(tmp_path: Path) -> None:
    """MLAAD v8 must authorize analysis/transformation and prohibit Open CC-BY redistribution."""
    db = ResearchDB(tmp_path / "research.duckdb")
    with db:
        db.init_schema(Path("sql/research_schema.sql"))
        n = seed_permissions(db, default_phase3_permissions())
        assert n > 0
        assert check_permission(db, "cohort:D3:supertonic3", "generation")["status"] == "AUTHORIZED"
        assert check_permission(db, "cohort:D4:mlaad", "analysis")["status"] == "AUTHORIZED"
        row = db.conn.execute(
            "SELECT status FROM permissions WHERE asset_scope = 'cohort:D4:mlaad' AND right_type = 'redistribution'"
        ).fetchone()
        assert row is not None and row[0] == "PROHIBITED"


def test_d4_conditions_never_label_external_clean() -> None:
    """PLAN_V2.md §5: never call external/pre-compressed D4 audio 'clean'."""
    for cond in D4_CONDITIONS:
        assert "clean" not in cond.lower()
    assert set(DETECTOR_OVERLAP_MATRIX.keys()) == {"aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic"}


def test_generalization_matrix_builds_from_cohort_summaries(tmp_path: Path) -> None:
    """Cross-cohort generalization matrix computes rankings, degradation deltas, and calibration drift."""
    paths = ResearchPaths.from_root(tmp_path)
    (paths.v2_root / "p16").mkdir(parents=True, exist_ok=True)
    (paths.v2_root / "p17").mkdir(parents=True, exist_ok=True)
    mock_cells = {
        c: {
            d: {"eer_pct": 10.0 + i * 5.0 + j * 2.0, "min_dcf": 0.2 + j * 0.1, "act_dcf_multichannel_d1": 0.3 + j * 0.15}
            for j, d in enumerate(["aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic"])
        }
        for i, c in enumerate(["C0_clean_wav", "C2_opus_32k", "C3b_bg05_wav", "C4b_wild05_opus32"])
    }
    (paths.v2_root / "p16" / "d2_p16_confirmation.json").write_text(json.dumps({"d2_cell_metrics": mock_cells}), encoding="utf-8")
    (paths.v2_root / "p17" / "d3_p17_summary.json").write_text(json.dumps({"d3_cell_metrics": mock_cells}), encoding="utf-8")
    d4_cells = {
        ("D4_norm_lufs23" if c == "C0_clean_wav" else c): v for c, v in mock_cells.items()
    }
    mat = build_generalization_matrix(paths, {"d4_cell_metrics": d4_cells})
    assert mat["rank_correlations_c4b"]["D2_vs_D3_C4b_spearman"] == 1.0
    assert mat["rank_correlations_c4b"]["D2_vs_D4_C4b_spearman"] == 1.0
    assert mat["degradation_c4b_minus_base_eer"]["D2"]["aasist"] == 15.0
    assert mat["calibration_drift_c4b_act_minus_min_dcf"]["D4"]["rawnet2"] == 0.15
