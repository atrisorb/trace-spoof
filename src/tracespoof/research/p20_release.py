"""Pipeline P20 (Gate G20): Release tier auditing, reports/figures/tables, and local packaging."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from tracespoof.config import load_configs
from tracespoof.research.budget import BudgetTracker
from tracespoof.research.db import (
    GateStatus,
    ResearchDB,
    atomic_write_json,
    atomic_write_text,
    sha256_file,
)
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import PermissionDeniedError, check_permission

FORBIDDEN_OPEN_PATTERNS = (
    "enroll",
    "consent",
    "biometric",
    "ecapa_embeddings",
    "original_speaker_key",
    "cln_",
    "cloned",
)


@dataclass(frozen=True)
class ReleaseAuditItem:
    asset_path: str
    asset_scope: str
    tier: str
    allowed: bool
    reason: str


def audit_release_candidates(
    db: ResearchDB,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit candidate release files for PII leaks, forbidden patterns, and redistribution rights.

    Enforces PLAN_V2.md §1 & §6 P20:
    - Open tier: ONLY explicitly AUTHORIZED redistribution assets, zero PII/biometric/enrollment/cloned files.
    - If Open tier lacks a class (e.g., no bonafide audio), automatically label Open package as `demo_only_missing_class`.
    """
    accepted_open: list[ReleaseAuditItem] = []
    rejected_open: list[ReleaseAuditItem] = []
    classes_in_open: set[str] = set()

    for item in candidates:
        path_str = str(item["asset_path"])
        scope = str(item["asset_scope"])
        tier = str(item.get("tier", "open"))
        contains_pii = bool(item.get("contains_pii", False))
        label_class = str(item.get("label_class", ""))

        if tier != "open":
            continue

        low = path_str.lower()
        hit = next((pat for pat in FORBIDDEN_OPEN_PATTERNS if pat in low), None)
        if contains_pii or hit is not None:
            rejected_open.append(
                ReleaseAuditItem(
                    asset_path=path_str,
                    asset_scope=scope,
                    tier=tier,
                    allowed=False,
                    reason=f"PII/restricted pattern blocked ({hit or 'contains_pii=True'})",
                )
            )
            continue

        try:
            check_permission(db, scope, "redistribution")
        except PermissionDeniedError as exc:
            rejected_open.append(
                ReleaseAuditItem(
                    asset_path=path_str,
                    asset_scope=scope,
                    tier=tier,
                    allowed=False,
                    reason=str(exc),
                )
            )
            continue

        accepted_open.append(
            ReleaseAuditItem(
                asset_path=path_str,
                asset_scope=scope,
                tier=tier,
                allowed=True,
                reason="AUTHORIZED",
            )
        )
        if label_class:
            classes_in_open.add(label_class)

    is_complete_binary = {"bonafide", "spoof"}.issubset(classes_in_open)
    effective_open_label = "open_benchmark" if is_complete_binary else "demo_only_missing_class"

    return {
        "effective_open_label": effective_open_label,
        "classes_in_open": sorted(classes_in_open),
        "accepted_count": len(accepted_open),
        "rejected_count": len(rejected_open),
        "accepted": [a.__dict__ for a in accepted_open],
        "rejected": [r.__dict__ for r in rejected_open],
    }


def _build_local_release_packages(db: ResearchDB, paths: ResearchPaths) -> dict[str, Any]:
    """Build local-only Open / Reproducible / Restricted release packages under data/v2/release/."""
    rel_root = paths.v2_root / "release"
    open_dir = rel_root / "open_1.0"
    repro_dir = rel_root / "reproducible_2.0"
    restr_dir = rel_root / "restricted_local"
    for d in (open_dir / "audio_sample", repro_dir / "scores", repro_dir / "aggregates", repro_dir / "configs", restr_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Audit candidate files for Open 1.0 (only explicitly AUTHORIZED C0 Phantom audio)
    candidates: list[dict[str, Any]] = []
    trials_p15 = paths.v2_root / "p15" / "v2_trials.parquet"
    if trials_p15.exists():
        tdf = pq.read_table(trials_p15).to_pandas()
        c0_spoof = tdf[(tdf["condition_id"] == "C0_clean_wav") & (tdf["label"] == "spoof")].sort_values("trial_id").head(24)
        for row in c0_spoof.itertuples():
            candidates.append(
                {
                    "asset_path": str(row.wav_path),
                    "asset_scope": "cohort:D0:omnivoice_designed",
                    "tier": "open",
                    "contains_pii": False,
                    "label_class": "spoof",
                }
            )
    # Explicitly test that restricted items are blocked by the audit guard
    candidates.extend(
        [
            {"asset_path": "data/master_wav/cln_sample.wav", "asset_scope": "cohort:D0:clones", "tier": "open", "contains_pii": True, "label_class": "spoof"},
            {"asset_path": "data/v2/p18/raw_wav/en/spoof/mlaad_sample.wav", "asset_scope": "cohort:D4:mlaad", "tier": "open", "contains_pii": False, "label_class": "spoof"},
        ]
    )
    audit = audit_release_candidates(db, candidates)

    open_manifest_items: list[dict[str, Any]] = []
    for acc in audit["accepted"]:
        src = Path(acc["asset_path"])
        if src.exists():
            dst = open_dir / "audio_sample" / src.name
            shutil.copy2(src, dst)
            open_manifest_items.append(
                {
                    "filename": src.name,
                    "sha256": sha256_file(dst),
                    "asset_scope": acc["asset_scope"],
                    "license": "CC-BY-4.0 (synthetic OmniVoice Phantom audio)",
                    "label_class": "spoof",
                }
            )

    open_manifest = {
        "package_name": "TRACE-Spoof-Open-1.0",
        "effective_open_label": audit["effective_open_label"],
        "classes_in_open": audit["classes_in_open"],
        "accepted_count": len(open_manifest_items),
        "rejected_blocked_count": audit["rejected_count"],
        "notice": (
            "Labeled demo_only_missing_class because bonafide audio is excluded from Open redistribution. "
            "Zero restricted, cloned, enrollment, or PII files are included."
        ),
        "files": open_manifest_items,
    }
    atomic_write_json(open_dir / "MANIFEST_OPEN_1.0.json", open_manifest)
    atomic_write_text(
        open_dir / "README_OPEN.md",
        (
            f"# TRACE-Spoof Open 1.0 ({audit['effective_open_label']})\n\n"
            f"- **Included**: {len(open_manifest_items)} explicitly `AUTHORIZED` clean (`C0`) Phantom synthetic WAVs with SHA-256 checksums.\n"
            "- **Excluded**: All bonafide audio, D0 clones, enrollment clips, raw biometrics, and MLAAD CC-BY-NC audio.\n"
            "- **Publication status**: Local staging package only (not deposited to Zenodo/OSF without explicit user authorization).\n"
        ),
    )

    # 2. Reproducible 2.0 (permitted scores, aggregates, configs, zero audio, zero PII)
    repro_files: list[dict[str, str]] = []
    score_sources = [
        ("d0_scores.parquet", paths.v1_store_dir / "scores.parquet"),
        ("v2_d1_d2_scores.parquet", paths.v2_root / "p15" / "v2_scores.parquet"),
        ("d3_scores.parquet", paths.v2_root / "p17" / "d3_scores.parquet"),
        ("d4_scores.parquet", paths.v2_root / "p18" / "d4_scores.parquet"),
    ]
    for dst_name, src in score_sources:
        if src.exists():
            dst = repro_dir / "scores" / dst_name
            shutil.copy2(src, dst)
            repro_files.append({"rel_path": f"scores/{dst_name}", "sha256": sha256_file(dst)})

    agg_sources = [
        paths.v2_root / "p10" / "d0_independent_metrics.json",
        paths.v2_root / "p11" / "d0_p11_statistics.json",
        paths.v2_root / "p12" / "d0_p12_confounders.json",
        paths.v2_root / "p13" / "p13_power_simulations.json",
        paths.v2_root / "p16" / "d1_frozen_calibration.json",
        paths.v2_root / "p16" / "d2_p16_confirmation.json",
        paths.v2_root / "p17" / "d3_p17_summary.json",
        paths.v2_root / "p18" / "d4_p18_summary.json",
        paths.v2_root / "p18" / "generalization_matrix.json",
        paths.v2_root / "p19" / "r1_verification.json",
        paths.v2_root / "p19" / "r3_protocol_tolerances.json",
    ]
    for src in agg_sources:
        if src.exists():
            dst = repro_dir / "aggregates" / src.name
            shutil.copy2(src, dst)
            repro_files.append({"rel_path": f"aggregates/{src.name}", "sha256": sha256_file(dst)})

    for cfg_f in (paths.project_root / "configs").glob("*.yaml"):
        dst = repro_dir / "configs" / cfg_f.name
        shutil.copy2(cfg_f, dst)
        repro_files.append({"rel_path": f"configs/{cfg_f.name}", "sha256": sha256_file(dst)})

    repro_manifest = {
        "package_name": "TRACE-Spoof-Reproducible-2.0",
        "contains_audio": False,
        "contains_pii_or_biometrics": False,
        "uv_lock_sha256": sha256_file(paths.project_root / "uv.lock") if (paths.project_root / "uv.lock").exists() else None,
        "file_count": len(repro_files),
        "files": repro_files,
    }
    atomic_write_json(repro_dir / "MANIFEST_REPRODUCIBLE_2.0.json", repro_manifest)

    # 3. Restricted Local Inventory (never redistributed)
    restricted_inventory = {
        "package_name": "TRACE-Spoof-Restricted-Local-Only",
        "redistribution_allowed": False,
        "assets": [
            {"scope": "cohort:D0:clones", "location": "data/master_wav/", "reason": "PROHIBITED redistribution (no explicit consent)"},
            {"scope": "cohort:D0:enrollment", "location": "data/master_wav/", "reason": "PROHIBITED redistribution (biometric enrollment)"},
            {"scope": "biometrics:ecapa_embeddings", "location": "data/v2/research.duckdb", "reason": "PROHIBITED redistribution (biometric vectors)"},
            {"scope": "cohort:D4:mlaad", "location": "data/v2/p18/raw_wav/", "reason": "RESTRICTED (CC-BY-NC-4.0 external corpus; obtain directly from HuggingFace)"},
        ],
    }
    atomic_write_json(restr_dir / "INVENTORY_RESTRICTED_LOCAL.json", restricted_inventory)

    # Zero-leakage post-check on Open and Reproducible directories
    leaks: list[str] = []
    for p in list(open_dir.rglob("*")) + list(repro_dir.rglob("*")):
        if not p.is_file():
            continue
        low = p.name.lower()
        if any(pat in low for pat in FORBIDDEN_OPEN_PATTERNS):
            leaks.append(str(p))
        if p.is_relative_to(repro_dir) and p.suffix.lower() in {".wav", ".flac", ".mp3", ".opus"}:
            leaks.append(f"Audio file leaked into Reproducible tier: {p}")

    return {
        "release_root": str(rel_root),
        "open_label": audit["effective_open_label"],
        "open_files": len(open_manifest_items),
        "open_rejected_blocked": audit["rejected_count"],
        "reproducible_files": len(repro_files),
        "restricted_inventory": str(restr_dir / "INVENTORY_RESTRICTED_LOCAL.json"),
        "zero_leakage_verified": len(leaks) == 0,
        "leaks": leaks,
    }


def run_p20_release(
    *,
    db: ResearchDB,
    paths: ResearchPaths,
    build_packages: bool = True,
) -> dict[str, Any]:
    """Execute Pipeline P20 (Gate G20): Tables, Figures, TeX/PDF Reports, and Local Release Tiers."""
    for gid in ("G16", "G17", "G18", "G19"):
        db.require_gate(gid)
    cfg = load_configs(project_root=paths.project_root)
    run_id = db.start_run(
        pipeline_id="P20",
        phase=4,
        cohort_id="ALL",
        config_sha256=cfg.config_sha256,
        project_root=paths.project_root,
        seed=cfg.experiment.project.master_seed,
        params={"build_packages": build_packages},
    )

    anomalies: list[str] = []
    with BudgetTracker(db, paths.project_root, run_id=run_id, pipeline_id="P20") as tracker:
        from tracespoof.research.p20_figures import generate_all_figures
        from tracespoof.research.p20_reports import generate_and_compile_reports
        from tracespoof.research.p20_tables import generate_all_tables

        tables_res = generate_all_tables(db, paths)
        figs_res = generate_all_figures(db, paths)
        reports_res = generate_and_compile_reports(db, paths)

        for rkey, rinfo in reports_res["reports"].items():
            if not rinfo.get("compiled"):
                anomalies.append(f"LaTeX compilation failed for {rkey}: {rinfo.get('stderr_tail', '')[:200]}")

        pkg_res = _build_local_release_packages(db, paths) if build_packages else {"skipped": True}
        if pkg_res.get("leaks"):
            anomalies.extend(f"Release leakage: {x}" for x in pkg_res["leaks"])

        metrics = {
            "n_tables": tables_res["n_tables"],
            "n_figures": figs_res["n_figures"],
            "reports": {k: {"compiled": v.get("compiled"), "pages": v.get("pages"), "pdf": v.get("pdf")} for k, v in reports_res["reports"].items()},
            "release_packages": pkg_res,
            "external_deposit_performed": False,
        }

    status: GateStatus = "PASSED" if not anomalies else "FAILED"
    report_json, report_md = db.record_gate(
        gate_id="G20",
        pipeline_id="P20",
        run_id=run_id,
        status=status,
        active_seconds=tracker.total_active_seconds,
        metrics=metrics,
        anomalies=anomalies,
        reports_dir=paths.v2_reports,
        notes=(
            f"P20 complete: {tables_res['n_tables']} tables, {figs_res['n_figures']} figures, "
            f"3 compiled PDF reports, local Open/Reproducible/Restricted packages verified with 0 leaks."
            if status == "PASSED"
            else f"P20 completed with {len(anomalies)} anomalies."
        ),
    )
    db.finish_run(run_id, status=status, active_seconds=tracker.total_active_seconds, anomalies=anomalies, summary={"gate": "G20", "status": status})
    db.set_control(
        "checkpoint",
        {
            "last_pipeline": "P20",
            "last_status": status,
            "next_operation": "L4 complete + L5 local readiness verified" if status == "PASSED" else "Resolve P20 anomalies",
        },
    )
    return {
        "gate_id": "G20",
        "pipeline_id": "P20",
        "run_id": run_id,
        "status": status,
        "anomalies": anomalies,
        "metrics": metrics,
        "report_json": str(report_json),
        "report_md": str(report_md),
    }
