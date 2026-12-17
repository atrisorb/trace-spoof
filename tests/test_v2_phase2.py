"""Unit & acceptance tests for Phase 2 (P14 selection/SMD/isolation, P15 Scenario B plan/blinding, P16 D1-cal & D2 confirm)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tracespoof.research.db import ResearchDB, ResearchGateError
from tracespoof.research.p14_design_freeze import (
    _assign_d1_d2_cohorts,
    _build_v2_phantom_description,
    _compute_smd_report,
    _slice_bg_segment,
)
from tracespoof.research.p15_production import (
    _build_master_plan,
    _select_duplicate_prompt_ids,
    run_p15_production,
)
from tracespoof.research.p16_confirm import (
    CONDITIONS_ORDER,
    _build_d2_tensor,
    _calibrate_on_d1,
    _hierarchical_bootstrap_indices,
    run_p16_confirm,
)
from tracespoof.research.paths import ResearchPaths


def test_v2_phantom_descriptions_disjoint_from_d0() -> None:
    d0_cfg = yaml.safe_load(Path("configs/voice_design_grid.yaml").read_text(encoding="utf-8"))
    d0_descs = {p["description"].strip().lower() for p in d0_cfg["designed_profiles"]}
    for lang in ("en", "it"):
        for gender in ("female", "male"):
            for idx in range(25):
                desc = _build_v2_phantom_description(lang, gender, idx).strip().lower()
                assert desc not in d0_descs, f"V2 Phantom description collided with D0: {desc}"


def test_d1_d2_assignment_and_smd_balance() -> None:
    speakers = []
    for i in range(20):
        for gender in ("female", "male"):
            speakers.append(
                {
                    "speaker_key": f"spk_{gender}_{i}",
                    "lang": "en",
                    "gender": gender,
                    "mean_duration_s": 11.0 + (i % 10) * 0.2,
                    "mean_rms_dbfs": -22.0 + (i % 5) * 0.5,
                    "mean_speech_rate_wps": 2.5 + (i % 4) * 0.1,
                }
            )
    assigned = _assign_d1_d2_cohorts(speakers, d1_per_gender=4, master_seed=2026)
    d1 = [s for s in assigned if s["cohort_id"] == "D1"]
    d2 = [s for s in assigned if s["cohort_id"] == "D2"]
    assert len(d1) == 8
    assert len(d2) == 32
    assert sum(1 for s in d1 if s["gender"] == "female") == 4
    assert sum(1 for s in d2 if s["gender"] == "female") == 16

    recs = []
    for s in assigned:
        for lang in ("en", "it"):
            recs.append(
                {
                    "cohort_id": s["cohort_id"],
                    "lang": lang,
                    "duration_s": s["mean_duration_s"],
                    "rms_dbfs": s["mean_rms_dbfs"],
                    "word_count": 30,
                    "speech_rate_wps": s["mean_speech_rate_wps"],
                }
            )
    smd = _compute_smd_report(recs)
    assert abs(smd["en_vs_it"]["duration_s"]) < 1e-9
    assert abs(smd["d1_vs_d2"]["duration_s"]) < 0.10


def test_slice_bg_segment_common_offset_and_looping() -> None:
    bg = np.sin(np.linspace(0, 100, 16000 * 5)).astype(np.float64)
    seg_short = _slice_bg_segment(bg, offset_samples=8000, n_samples=16000)
    seg_long = _slice_bg_segment(bg, offset_samples=8000, n_samples=32000)
    assert len(seg_short) == 16000
    assert len(seg_long) == 32000
    # Interior (after 15ms fade-in = 240 samples) must match identically between short and long at same offset
    np.testing.assert_allclose(seg_short[500:15000], seg_long[500:15000], atol=1e-12)

    # Looping when n_samples > len(bg)
    seg_loop = _slice_bg_segment(bg, offset_samples=1000, n_samples=len(bg) + 5000)
    assert len(seg_loop) == len(bg) + 5000


def test_p15_scenario_b_plan_no_clones_and_5pct_duplicates(tmp_path: Path) -> None:
    paths = ResearchPaths.from_root(tmp_path)
    prompts = []
    phantoms = []
    for cid, n_p in (("D1", 20), ("D2", 40)):
        for lang in ("en", "it"):
            pkey = f"V2_DSN_{cid}_{lang.upper()}_F01"
            phantoms.append(
                {
                    "phantom_key": pkey,
                    "description": "female, young adult, moderate pitch",
                    "lang": lang,
                }
            )
            for i in range(n_p):
                pid = f"V2_{cid}_{lang.upper()}_F01_P{i:02d}"
                prompts.append(
                    {
                        "cohort_id": cid,
                        "prompt_id": pid,
                        "master_id": f"BON_{pid}",
                        "participant_id": f"part_{cid}_{lang}",
                        "local_speaker_id": f"spk_{cid}_{lang}",
                        "phantom_participant_id": f"phan_{cid}_{lang}",
                        "phantom_key": pkey,
                        "lang": lang,
                        "gender": "female",
                        "transcript": "hello world sample prompt text",
                        "wav_rel_path": f"data/v2/bonafide/{cid}/BON_{pid}.wav",
                    }
                )
    pool = {"prompts": prompts, "phantoms": phantoms}
    dup_ids = _select_duplicate_prompt_ids(prompts, master_seed=42)
    # 5% of 20 = 1 per lang in D1 (2 total); 5% of 40 = 2 per lang in D2 (4 total) -> 6 total
    assert len(dup_ids) == 6

    masters = _build_master_plan(pool, paths, master_seed=42)
    kinds = {m["source_kind"] for m in masters}
    assert kinds == {"bonafide", "designed"}  # Strictly Scenario B: zero 'cloned'
    n_bon = sum(1 for m in masters if m["source_kind"] == "bonafide")
    n_rep = sum(1 for m in masters if m["realization_idx"] == 1)
    assert n_bon == 120
    assert n_rep == 6 * 3  # 6 duplicate prompts x 3 diffusion steps


def test_p15_and_p16_gate_and_blinding_guards(tmp_path: Path) -> None:
    paths = ResearchPaths.from_root(tmp_path)
    with ResearchDB(paths.v2_db) as db:
        db.init_schema()
        # P15 requires G14 PASSED
        with pytest.raises(ResearchGateError):
            run_p15_production(db=db, paths=paths)
        # P16 requires G14 and G15 PASSED
        with pytest.raises(ResearchGateError):
            run_p16_confirm(db=db, paths=paths)


def test_p16_d1_calibration_and_d2_tensor_bootstrap() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for cid, n_spk in (("D1", 4), ("D2", 8)):
        for lg in ("en", "it"):
            for spk_i in range(n_spk // 2):
                spk_id = f"{cid}_{lg}_S{spk_i}"
                for p_i in range(2):
                    pid = f"{spk_id}_P{p_i}"
                    for cond in CONDITIONS_ORDER:
                        for det in ("aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic"):
                            for sk, st, mu in (("bonafide", 0, 2.0), ("designed", 8, -2.0), ("designed", 16, -1.8), ("designed", 32, -1.5)):
                                rows.append(
                                    {
                                        "cohort_id": cid,
                                        "prompt_id": pid,
                                        "local_speaker_id": spk_id,
                                        "lang": lg,
                                        "source_kind": sk,
                                        "label": "bonafide" if sk == "bonafide" else "spoof",
                                        "steps": st,
                                        "realization_idx": 0,
                                        "condition_id": cond,
                                        "detector_id": det,
                                        "llr_score": float(mu + rng.normal(0.0, 0.5)),
                                    }
                                )
    df = pd.DataFrame(rows)
    cal = _calibrate_on_d1(df[df["cohort_id"] == "D1"])
    assert set(cal["per_detector"].keys()) == {"aasist", "rawnet2", "ssl_aasist_xlsr", "wavlm_forensic"}
    for info in cal["per_detector"].values():
        assert info["polarity_sign"] == 1.0
        assert info["multichannel_platt_a"] > 0.0

    T, prompts, spk_prompts, lang_spks = _build_d2_tensor(df[df["cohort_id"] == "D2"], cal)
    assert T.shape == (len(prompts), 4, 7, 4)
    assert not np.isnan(T).any()
    draws = _hierarchical_bootstrap_indices(spk_prompts, lang_spks, n_boot=25, seed=99)
    assert len(draws) == 25
    assert all(len(d) == len(prompts) for d in draws)
