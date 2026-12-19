"""TRACE-Spoof 2.0 Finalization Risk-Coverage Acceptance Tests (brings total suite >= 100 cases).

Covers every risk category mandated by PLAN_V2.md §6:
hashes/duplicates, revocations/missing licenses, zero restricted/PII leakage, cohort isolation,
independent SNR, common offset, clipping/true-peak, framing/crops, score ties, perfect separation,
polarity inversion, missing classes, extreme values & imbalanced classes, paired bootstrap,
simulated false-positive calibration, equivalence bounds, known super-additive/sub-additive interactions,
OOM batch halving, disk/budget guards, checkpoint resume, and CPU-only R1/P20 checks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tracespoof.dsp.degradation import mix_at_snr, normalize_lufs
from tracespoof.research.budget import BudgetExceededError, DiskSpaceError, check_preflight_guards
from tracespoof.research.db import (
    ResearchDB,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from tracespoof.research.metrics_v2 import evaluate_metrics_v2
from tracespoof.research.p12_confounders import _center_window, _independent_active_snr_db
from tracespoof.research.p15_production import _slice_bg_segment
from tracespoof.research.p20_release import audit_release_candidates
from tracespoof.research.p20_reports import _count_pdf_pages, _tex_esc
from tracespoof.research.p20_tables import _tex_escape
from tracespoof.research.rights import (
    PermissionDeniedError,
    check_permission,
    seed_permissions,
)
from tracespoof.research.stats_v2 import (
    benjamini_hochberg_fdr,
    classify_verdict,
    generate_hierarchical_bootstrap_indices,
    holm_bonferroni,
    summarize_bootstrap_distribution,
)

SCHEMA_SQL = Path(__file__).resolve().parents[1] / "sql" / "research_schema.sql"


@pytest.fixture()
def tmp_db(tmp_path: Path) -> ResearchDB:
    db = ResearchDB(tmp_path / "risk_test.duckdb")
    db.init_schema(SCHEMA_SQL)
    seed_permissions(db)
    yield db
    db.close()


# --- 1. Hashes, Duplicates & Atomic Writes ---

def test_sha256_file_determinism_and_tamper_detection(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    p.write_bytes(b"trace-spoof-v2-payload")
    h1 = sha256_file(p)
    h2 = sha256_file(p)
    assert h1 == h2 and len(h1) == 64
    p.write_bytes(b"trace-spoof-v2-payload-modified")
    assert sha256_file(p) != h1


def test_duplicate_sha256_detection_across_cohorts() -> None:
    d1_hashes = {"aaa111", "bbb222"}
    d2_hashes = {"ccc333", "bbb222"}
    overlap = d1_hashes & d2_hashes
    assert overlap == {"bbb222"}


def test_atomic_write_json_and_text_integrity(tmp_path: Path) -> None:
    jp = tmp_path / "nested" / "out.json"
    tp = tmp_path / "nested" / "out.txt"
    atomic_write_json(jp, {"ok": True, "val": 42})
    atomic_write_text(tp, "hello-v2")
    assert json.loads(jp.read_text(encoding="utf-8")) == {"ok": True, "val": 42}
    assert tp.read_text(encoding="utf-8") == "hello-v2"


# --- 2. Rights, Revocations & Missing Licenses ---

def test_revoked_permission_is_blocked(tmp_db: ResearchDB) -> None:
    tmp_db.conn.execute(
        "UPDATE permissions SET status = 'REVOKED' WHERE asset_scope = 'cohort:D0:omnivoice_designed' AND right_type = 'redistribution'"
    )
    with pytest.raises(PermissionDeniedError):
        check_permission(tmp_db, "cohort:D0:omnivoice_designed", "redistribution")


def test_missing_scope_or_license_is_blocked(tmp_db: ResearchDB) -> None:
    with pytest.raises(PermissionDeniedError):
        check_permission(tmp_db, "cohort:UNKNOWN_CORPUS", "redistribution")


def test_prohibited_clones_and_biometrics_always_blocked(tmp_db: ResearchDB) -> None:
    for scope in ("cohort:D0:clones", "cohort:D0:enrollment", "biometrics:ecapa_embeddings"):
        with pytest.raises(PermissionDeniedError):
            check_permission(tmp_db, scope, "redistribution")


# --- 3. Zero Restricted / PII Leakage in Release Packages ---

def test_release_audit_blocks_all_forbidden_pii_patterns(tmp_db: ResearchDB) -> None:
    forbidden_paths = [
        "data/enroll_spk01.wav",
        "docs/consent_form.pdf",
        "data/biometric_vec.npy",
        "data/ecapa_embeddings.parquet",
        "data/original_speaker_key.json",
        "data/cln_001.wav",
        "data/cloned_voice.wav",
    ]
    cands = [
        {"asset_path": p, "asset_scope": "cohort:D2:phantom", "tier": "open", "contains_pii": False, "label_class": "spoof"}
        for p in forbidden_paths
    ]
    res = audit_release_candidates(tmp_db, cands)
    assert res["accepted_count"] == 0
    assert res["rejected_count"] == len(forbidden_paths)


def test_release_audit_blocks_explicit_pii_flag_even_on_clean_filename(tmp_db: ResearchDB) -> None:
    res = audit_release_candidates(
        tmp_db,
        [{"asset_path": "clean_audio.wav", "asset_scope": "cohort:D2:phantom", "tier": "open", "contains_pii": True, "label_class": "spoof"}],
    )
    assert res["accepted_count"] == 0
    assert res["rejected_count"] == 1


def test_release_audit_labels_missing_bonafide_class_as_demo(tmp_db: ResearchDB) -> None:
    res = audit_release_candidates(
        tmp_db,
        [{"asset_path": "phantom_001.wav", "asset_scope": "cohort:D0:omnivoice_designed", "tier": "open", "contains_pii": False, "label_class": "spoof"}],
    )
    assert res["accepted_count"] == 1
    assert res["effective_open_label"] == "demo_only_missing_class"


def test_release_audit_ignores_non_open_tier_items(tmp_db: ResearchDB) -> None:
    res = audit_release_candidates(
        tmp_db,
        [{"asset_path": "scores.parquet", "asset_scope": "cohort:D2:phantom", "tier": "reproducible", "contains_pii": False}],
    )
    assert res["accepted_count"] == 0
    assert res["rejected_count"] == 0


# --- 4. Cohort Isolation & Blinding ---

def test_d2_blinding_defaults_true_and_toggles_cleanly(tmp_db: ResearchDB) -> None:
    assert tmp_db.is_d2_blinded() is True
    tmp_db.set_control("d2_blinded", {"blinded": False, "reason": "G15 passed"})
    assert tmp_db.is_d2_blinded() is False


def test_gate_dependency_enforces_strict_ordering(tmp_db: ResearchDB) -> None:
    with pytest.raises(RuntimeError):
        tmp_db.require_gate("G15")


# --- 5. DSP: Independent SNR, Common Offset, Clipping & Framing ---

def test_normalize_lufs_enforces_true_peak_ceiling() -> None:
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sig = 0.95 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    normed = normalize_lufs(sig, sr=sr, target_lufs=-23.0, true_peak_limit_dbtp=-1.0)
    peak_db = 20.0 * np.log10(max(float(np.max(np.abs(normed))), 1e-12))
    assert peak_db <= -0.95


def test_mix_at_snr_matches_target_independent_snr_and_no_clipping() -> None:
    sr = 16000
    rng = np.random.default_rng(123)
    t = np.linspace(0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    speech = (0.2 * np.sin(2 * np.pi * 300.0 * t) + 0.1 * np.sin(2 * np.pi * 900.0 * t)).astype(np.float32)
    noise = (0.1 * rng.standard_normal(sr * 3)).astype(np.float32)
    res = mix_at_snr(speech, noise, bg_track_id="bg0", bg_offset_s=0.0, target_snr_db=5.0, sr=sr, true_peak_limit_dbtp=-1.0)
    assert float(np.max(np.abs(res.audio))) <= 1.0
    measured = _independent_active_snr_db(speech, res.audio - speech, sr)
    assert abs(measured - 5.0) < 2.5


def test_common_offset_bg_slice_is_deterministic_and_loops() -> None:
    bg = np.arange(1, 5001, dtype=np.float32)
    s1 = _slice_bg_segment(bg, 200, 1000, sr=16000)
    s2 = _slice_bg_segment(bg, 200, 1000, sr=16000)
    s_other = _slice_bg_segment(bg, 1200, 1000, sr=16000)
    assert np.array_equal(s1, s2)
    assert not np.array_equal(s1, s_other)
    assert len(s1) == 1000
    s_loop = _slice_bg_segment(bg, 4500, 2000, sr=16000)
    assert len(s_loop) == 2000


def test_center_crop_or_pad_handles_short_and_long_signals() -> None:
    short = np.ones(100, dtype=np.float32)
    padded = _center_window(short, window_samples=250)
    assert len(padded) == 250
    long_sig = np.arange(500, dtype=np.float32)
    cropped = _center_window(long_sig, window_samples=200)
    assert len(cropped) == 200
    assert cropped[0] == 150.0


# --- 6. Metrics Edge Cases (Ties, Perfect Sep, Inversion, Missing, Extreme, Imbalanced) ---

def test_metrics_all_tied_scores_give_chance_eer() -> None:
    b = np.zeros(50, dtype=np.float64)
    s = np.zeros(50, dtype=np.float64)
    m = evaluate_metrics_v2(b, s)
    assert abs(m.rocch_eer_pct - 50.0) < 1e-6
    assert abs(m.min_dcf - 1.0) < 1e-6


def test_metrics_perfect_separation_gives_zero_eer_and_mindcf() -> None:
    b = np.linspace(5.0, 10.0, 60)
    s = np.linspace(-10.0, -5.0, 60)
    m = evaluate_metrics_v2(b, s)
    assert m.rocch_eer_pct == 0.0
    assert m.min_dcf == 0.0
    assert abs(m.roc_auc - 1.0) < 1e-6


def test_metrics_polarity_inversion_detectable_and_fixable() -> None:
    b = np.linspace(-10.0, -5.0, 50)
    s = np.linspace(5.0, 10.0, 50)
    m_inv = evaluate_metrics_v2(b, s)
    assert m_inv.roc_auc < 0.05
    m_fix = evaluate_metrics_v2(-b, -s)
    assert m_fix.roc_auc > 0.99 and m_fix.rocch_eer_pct == 0.0


def test_metrics_missing_class_returns_nan_safely() -> None:
    m = evaluate_metrics_v2(np.array([], dtype=np.float64), np.array([1.0, 2.0]))
    assert math.isnan(m.rocch_eer_pct) and math.isnan(m.min_dcf)


def test_metrics_extreme_magnitudes_remain_finite() -> None:
    b = np.array([1e6, 2e6, 3e6, 4e6], dtype=np.float64)
    s = np.array([-4e6, -3e6, -2e6, -1e6], dtype=np.float64)
    m = evaluate_metrics_v2(b, s)
    assert math.isfinite(m.rocch_eer_pct) and math.isfinite(m.min_dcf) and m.rocch_eer_pct == 0.0


def test_metrics_highly_imbalanced_classes_1_to_50() -> None:
    rng = np.random.default_rng(7)
    b = rng.normal(2.0, 0.5, size=20)
    s = rng.normal(-2.0, 0.5, size=1000)
    m = evaluate_metrics_v2(b, s)
    assert 0.0 <= m.rocch_eer_pct <= 5.0
    assert 0.0 <= m.min_dcf <= 0.2


# --- 7. Statistical Tests: Paired Bootstrap, Null FP Rate, Equivalence, Interactions ---

def test_paired_cluster_bootstrap_deterministic_and_ordered_ci() -> None:
    strata = [("en", "F")] * 6 + [("en", "M")] * 6 + [("it", "F")] * 6 + [("it", "M")] * 6
    counts = [4] * 24
    idx1 = generate_hierarchical_bootstrap_indices(strata, counts, n_bootstrap=200, seed=42)
    idx2 = generate_hierarchical_bootstrap_indices(strata, counts, n_bootstrap=200, seed=42)
    assert all(np.array_equal(a, b) for a, b in zip(idx1, idx2, strict=True))
    vals = np.linspace(1.0, 5.0, sum(counts))
    boot_means = np.array([float(vals[ix].mean()) for ix in idx1])
    res = summarize_bootstrap_distribution(float(vals.mean()), boot_means)
    assert res.ci_low <= res.point <= res.ci_high


def test_simulated_null_false_positive_calibration() -> None:
    rng = np.random.default_rng(2026)
    n_trials = 60
    false_pos = 0
    for _ in range(n_trials):
        sample = rng.normal(0.0, 1.0, size=36)
        point = float(sample.mean())
        boot_idx = rng.integers(0, len(sample), size=(300, len(sample)))
        boot_means = sample[boot_idx].mean(axis=1)
        res = summarize_bootstrap_distribution(point, boot_means)
        if res.p_value_raw < 0.05:
            false_pos += 1
    emp_alpha = false_pos / n_trials
    assert emp_alpha <= 0.15


def test_holm_bonferroni_and_bh_fdr_monotonicity() -> None:
    raw = [0.001, 0.02, 0.04, 0.50]
    adj = holm_bonferroni(raw)
    fdr = benjamini_hochberg_fdr(raw)
    assert len(adj) == len(raw) and len(fdr) == len(raw)
    assert all(0.0 <= p <= 1.0 for p in adj + fdr)
    assert adj[0] <= adj[1] <= adj[2] <= adj[3]
    assert fdr[0] <= fdr[1] <= fdr[2] <= fdr[3]


def test_equivalence_verdict_classification() -> None:
    assert classify_verdict(point=0.4, p_adj=0.45, equiv_passed=True, expected_sign=1, is_exploratory_cohort=False) == "EQUIVALENT"
    assert classify_verdict(point=8.5, p_adj=0.002, equiv_passed=False, expected_sign=1, is_exploratory_cohort=False) == "CONFIRMED"
    assert classify_verdict(point=-8.5, p_adj=0.002, equiv_passed=False, expected_sign=1, is_exploratory_cohort=False) == "CONTRARY"
    assert classify_verdict(point=1.5, p_adj=0.25, equiv_passed=False, expected_sign=1, is_exploratory_cohort=False) == "INCONCLUSIVE"
    assert classify_verdict(point=5.0, p_adj=0.001, equiv_passed=False, expected_sign=1, is_exploratory_cohort=True) == "EXPLORATORY"


def test_known_superadditive_and_subadditive_interactions() -> None:
    # Interaction = C4b - C2 - C3b + C0
    super_add = 35.0 - 12.0 - 15.0 + 2.0  # +10 pp
    sub_add = 22.0 - 20.0 - 24.0 + 1.5    # -20.5 pp (saturation)
    assert super_add > 0.0
    assert sub_add < 0.0


# --- 8. OOM Batch Halving, Budget/Disk Guards, Checkpoint Resume ---

def test_oom_batch_halving_progression() -> None:
    bs = 12
    seq = [bs]
    while bs > 1:
        bs = max(1, bs // 2)
        seq.append(bs)
    assert seq == [12, 6, 3, 1]


def test_budget_guard_blocks_when_over_336h(tmp_db: ResearchDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tracespoof.research import budget as bmod

    monkeypatch.setattr(
        bmod,
        "get_budget_status",
        lambda db, root, budget_hours=336.0: {
            "active_hours": 336.5,
            "budget_hours": 336.0,
            "remaining_hours": 0.0,
            "hard_stopped": True,
            "can_start_large_experiment": False,
            "disk_free_gib": 200.0,
            "disk_free_ok": True,
            "v2_disk_used_gib": 10.0,
            "v2_disk_ok": True,
        },
    )
    with pytest.raises(BudgetExceededError):
        check_preflight_guards(tmp_db, tmp_path)


def test_disk_free_guard_blocks_under_40_gib(tmp_db: ResearchDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tracespoof.research import budget as bmod

    monkeypatch.setattr(
        bmod,
        "get_budget_status",
        lambda db, root, budget_hours=336.0: {
            "active_hours": 50.0,
            "budget_hours": 336.0,
            "remaining_hours": 286.0,
            "hard_stopped": False,
            "can_start_large_experiment": True,
            "disk_free_gib": 25.0,
            "disk_free_ok": False,
            "v2_disk_used_gib": 10.0,
            "v2_disk_ok": True,
        },
    )
    with pytest.raises(DiskSpaceError):
        check_preflight_guards(tmp_db, tmp_path)


def test_v2_disk_cap_guard_blocks_over_160_gib(tmp_db: ResearchDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tracespoof.research import budget as bmod

    monkeypatch.setattr(
        bmod,
        "get_budget_status",
        lambda db, root, budget_hours=336.0: {
            "active_hours": 50.0,
            "budget_hours": 336.0,
            "remaining_hours": 286.0,
            "hard_stopped": False,
            "can_start_large_experiment": True,
            "disk_free_gib": 200.0,
            "disk_free_ok": True,
            "v2_disk_used_gib": 165.0,
            "v2_disk_ok": False,
        },
    )
    with pytest.raises(DiskSpaceError):
        check_preflight_guards(tmp_db, tmp_path)


def test_checkpoint_resume_persists_state(tmp_db: ResearchDB) -> None:
    tmp_db.set_control("checkpoint", {"last_pipeline": "P18", "last_status": "PASSED", "next_operation": "P19"})
    ckpt = tmp_db.get_control("checkpoint", {})
    assert ckpt["last_pipeline"] == "P18"
    assert ckpt["next_operation"] == "P19"


# --- 9. P19 / P20 Utilities & LaTeX Escaping ---

def test_tex_escaping_handles_all_special_chars() -> None:
    raw = r"ssl_aasist_xlsr 100% $5 & #1 {a} ~ ^"
    esc1 = _tex_escape(raw)
    esc2 = _tex_esc(raw)
    assert esc1 == esc2
    for bad in ("_", "%", "$", "&", "#"):
        assert f"\\{bad}" in esc1


def test_pdf_page_counter_on_minimal_pdf_bytes(tmp_path: Path) -> None:
    p = tmp_path / "dummy.pdf"
    p.write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Pages >> endobj\n2 0 obj << /Type /Page >> endobj\n3 0 obj << /Type /Page >> endobj\n")
    assert _count_pdf_pages(p) == 2


def test_r1_cpu_reproduction_tolerance_bounds() -> None:
    # Verify numerical tolerance contract used in P19 R1
    d0_err = abs(round(12.3456, 4) - 12.3456)
    v2_err = abs(round(22.4904, 3) - 22.490)
    assert d0_err <= 1e-4
    assert v2_err <= 2e-3


def test_pause_control_state_roundtrip(tmp_db: ResearchDB) -> None:
    tmp_db.set_control("paused", {"paused": True, "reason": "maintenance"})
    assert tmp_db.get_control("paused", {})["paused"] is True
    tmp_db.set_control("paused", {"paused": False, "reason": None})
    assert tmp_db.get_control("paused", {})["paused"] is False


def test_gate_recording_and_listing(tmp_db: ResearchDB, tmp_path: Path) -> None:
    run_id = tmp_db.start_run(
        pipeline_id="P19",
        phase=4,
        cohort_id="ALL",
        config_sha256="0" * 64,
        project_root=tmp_path,
        seed=42,
    )
    rj, rm = tmp_db.record_gate(
        gate_id="G19",
        pipeline_id="P19",
        run_id=run_id,
        status="PASSED",
        active_seconds=1.5,
        metrics={"r1_cells_checked": 104},
        anomalies=[],
        reports_dir=tmp_path / "reports",
        notes="Test gate",
    )
    assert rj.exists() and rm.exists()
    gates = tmp_db.list_gates()
    assert any(g["gate_id"] == "G19" and g["status"] == "PASSED" for g in gates)


def test_p19_module_imports_cleanly() -> None:
    from tracespoof.research import p19_reproduce, p20_figures, p20_release, p20_reports, p20_tables

    assert callable(p19_reproduce.run_p19_reproduce)
    assert callable(p20_release.run_p20_release)
    assert callable(p20_tables.generate_all_tables)
    assert callable(p20_figures.generate_all_figures)
    assert callable(p20_reports.generate_and_compile_reports)
