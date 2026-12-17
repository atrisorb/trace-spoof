"""Pipeline P20 (Gate G20): Release tier auditing (Open/Reproducible/Restricted) & PII guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tracespoof.research.db import ResearchDB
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
    - If Open tier lacks a class (e.g., no bonafide audio), automatically label Open package as `demo`.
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
