"""Cohort isolation, duplicate/leakage detection, covariate balance (SMD), and preregistration freeze."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from tracespoof.research.db import ResearchDB, atomic_write_json, atomic_write_text
from tracespoof.research.p9_quality import normalize_text


class CohortLeakageError(RuntimeError):
    """Raised when speaker, text, or recording leakage is detected across isolated cohorts."""


@dataclass(frozen=True)
class IsolationAuditResult:
    passed: bool
    speaker_overlaps: list[tuple[str, str, str]]
    audio_sha_overlaps: list[tuple[str, str, str]]
    text_overlaps: list[tuple[str, str, str]]
    declared_paired_overlaps: int


def audit_cohort_isolation(
    records: list[dict[str, Any]],
    *,
    allow_text_pairing: set[tuple[str, str]] | None = None,
) -> IsolationAuditResult:
    """Verify strict isolation of speakers, audio hashes, and texts across cohorts.

    `records` items must have keys: `cohort_id`, `speaker_key_hash`, `audio_sha256`, `transcript`, `lang`.
    `allow_text_pairing` permits declared text reuse (e.g. `{('D2', 'D3'), ('D3', 'D2')}` per PLAN_V2.md §2).
    """
    allowed_pairs = allow_text_pairing or {("D2", "D3"), ("D3", "D2")}
    spk_cohorts: dict[str, set[str]] = {}
    sha_cohorts: dict[str, set[str]] = {}
    txt_cohorts: dict[str, set[str]] = {}

    for r in records:
        cid = str(r["cohort_id"])
        spk = str(r.get("speaker_key_hash") or "")
        sha = str(r.get("audio_sha256") or "")
        txt = normalize_text(str(r.get("transcript") or ""), lang=str(r.get("lang") or "en"))
        if spk:
            spk_cohorts.setdefault(spk, set()).add(cid)
        if sha:
            sha_cohorts.setdefault(sha, set()).add(cid)
        if txt:
            txt_cohorts.setdefault(txt, set()).add(cid)

    spk_overlaps: list[tuple[str, str, str]] = []
    for spk, cset in spk_cohorts.items():
        if len(cset) > 1:
            cl = sorted(cset)
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    spk_overlaps.append((cl[i], cl[j], spk[:16]))

    sha_overlaps: list[tuple[str, str, str]] = []
    for sha, cset in sha_cohorts.items():
        if len(cset) > 1:
            cl = sorted(cset)
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    sha_overlaps.append((cl[i], cl[j], sha[:16]))

    txt_overlaps: list[tuple[str, str, str]] = []
    declared_paired = 0
    for txt, cset in txt_cohorts.items():
        if len(cset) > 1:
            cl = sorted(cset)
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    pair = (cl[i], cl[j])
                    if pair in allowed_pairs:
                        declared_paired += 1
                    else:
                        txt_overlaps.append((cl[i], cl[j], hashlib.sha256(txt.encode()).hexdigest()[:16]))

    passed = not (spk_overlaps or sha_overlaps or txt_overlaps)
    return IsolationAuditResult(
        passed=passed,
        speaker_overlaps=spk_overlaps,
        audio_sha_overlaps=sha_overlaps,
        text_overlaps=txt_overlaps,
        declared_paired_overlaps=declared_paired,
    )


def standardized_mean_difference(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Compute Cohen's d / Standardized Mean Difference (target |SMD| < 0.10 for balanced covariates)."""
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return math.nan
    pooled_var = 0.5 * (float(np.var(a, ddof=1)) + float(np.var(b, ddof=1)))
    if pooled_var <= 1e-18:
        return 0.0 if abs(float(np.mean(a) - np.mean(b))) <= 1e-12 else math.inf
    return float((np.mean(a) - np.mean(b)) / math.sqrt(pooled_var))


def write_preregistration_freeze(
    *,
    db: ResearchDB,
    out_dir: Path,
    design_spec: dict[str, Any],
    d0_knowledge_summary: dict[str, Any],
    git_commit: str,
) -> tuple[Path, Path, str]:
    """Emit human- and machine-readable preregistration freeze BEFORE unblinding D2."""
    if not db.is_d2_blinded():
        raise RuntimeError("Cannot create prospective preregistration freeze: D2 has already been unblinded!")

    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "protocol_version": "2.0",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "d2_blinded_at_freeze": True,
        "design_spec": design_spec,
        "d0_prior_knowledge": d0_knowledge_summary,
        "primary_hypotheses": ["H1", "H2", "H3", "H4"],
        "familywise_alpha": 0.05,
        "primary_adjustment": "holm_bonferroni",
        "exploratory_adjustment": "benjamini_hochberg_fdr",
        "equivalence_margins": {
            "eer_pp": 3.0,
            "far_pp": 5.0,
            "frr_pp": 5.0,
            "dcf": 0.05,
            "cllr_bits": 0.05,
            "cosine": 0.03,
            "auc": 0.03,
        },
        "stopping_rules": {
            "hard_budget_hours": 336.0,
            "no_new_large_experiments_hours": 320.0,
            "no_outcome_dependent_sample_adjustment": True,
        },
    }
    json_path = out_dir / "preregistration_protocol_v2.json"
    sha = atomic_write_json(json_path, protocol)

    md_lines = [
        "# TRACE-Spoof 2.0 — Prospective Preregistration Protocol (Internal Freeze)",
        "",
        f"- **Frozen at (UTC)**: `{protocol['frozen_at_utc']}`",
        f"- **Git commit**: `{git_commit}`",
        f"- **Protocol SHA-256**: `{sha}`",
        "- **D2 Blinding Status**: `BLINDED` (no D2 scores observed prior to freeze)",
        "",
        "## Design Specification",
        "",
        "```json",
        json.dumps(design_spec, indent=2, sort_keys=True),
        "```",
        "",
        "## Stopping & Anti-HARKing Rules",
        "",
        "- Sample size N is never adjusted based on observed D2 outcomes.",
        "- Any analysis suggested after unblinding D2 is explicitly labeled `EXPLORATORY`.",
        "- Primary family (`H1`–`H4`) uses family-wise Holm-Bonferroni (`alpha = 0.05`); exploratory uses BH-FDR.",
        "",
    ]
    md_path = out_dir / "preregistration_protocol_v2.md"
    atomic_write_text(md_path, "\n".join(md_lines))

    db.conn.execute(
        """
        UPDATE cohorts
        SET frozen = TRUE, frozen_at = CURRENT_TIMESTAMP, manifest_sha256 = ?
        WHERE cohort_id = 'D2'
        """,
        [sha],
    )
    return json_path, md_path, sha
