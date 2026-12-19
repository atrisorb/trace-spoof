"""Rights, licensing, and speaker-permission governance for TRACE-Spoof 2.0.

Enforces PLAN_V2.md §1:
- Never automatically declare `speaker_permission = EXPLICIT_CONSENT` from CC BY alone.
- Separate rights: analysis, transformation, generation, redistribution, embedding.
- Track source, evidence, status (AUTHORIZED | RESTRICTED | PROHIBITED | UNVERIFIED | REVOKED),
  and restrictions for both historical D0 materials and new v2 cohorts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from tracespoof.research.db import ResearchDB, derive_id

RightType = Literal["analysis", "transformation", "generation", "redistribution", "embedding"]
RightStatus = Literal["AUTHORIZED", "RESTRICTED", "PROHIBITED", "UNVERIFIED", "REVOKED"]
SpeakerPermission = Literal["EXPLICIT_CONSENT", "NOT_APPLICABLE", "UNVERIFIED", "DENIED"]


class PermissionDeniedError(RuntimeError):
    """Raised when an operation lacks an explicit AUTHORIZED permission or has been REVOKED."""


@dataclass(frozen=True)
class PermissionRecord:
    asset_scope: str
    cohort_id: str | None
    right_type: RightType
    status: RightStatus
    speaker_permission: SpeakerPermission
    license_id: str
    source_url: str
    evidence: str
    restrictions: str = ""

    @property
    def permission_id(self) -> str:
        return derive_id(
            cohort=self.cohort_id or "GLOBAL",
            source_hash=f"{self.asset_scope}|{self.right_type}",
            params={"license": self.license_id},
            version="rights_v2",
            prefix="perm",
        )


def default_d0_permissions() -> list[PermissionRecord]:
    """Conservative, evidence-based rights matrix for historical D0 materials.

    Crucially:
    - Public CC BY 4.0 corpora (LibriSpeech, MLS Italian) authorize analysis, transformation,
      embedding, and attribution-preserving redistribution, but do NOT automatically grant
      individual `speaker_permission` for voice cloning (`UNVERIFIED`).
    - DEMAND is CC BY-SA 3.0 (ShareAlike obligation if redistributed in derivatives).
    - Designed Phantom Speakers have no real human counterpart (`speaker_permission = NOT_APPLICABLE`),
      subject to OmniVoice model weights license verification.
    """
    records: list[PermissionRecord] = []

    # 1. LibriSpeech test.clean (EN bonafide)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "Attribution required (Panayotov et al., 2015, CC BY 4.0)."),
        ("transformation", "AUTHORIZED", "Indicate modifications per CC BY 4.0."),
        ("embedding", "AUTHORIZED", "Internal/research biometric embeddings; do not release raw voiceprints as PII."),
        ("redistribution", "RESTRICTED", "Allowed under CC BY 4.0 with attribution & change notice; evaluate PII/biometric ethics before open audio release."),
        ("generation", "UNVERIFIED", "CC BY 4.0 does NOT automatically grant individual speaker consent for voice cloning; historical D0 clones remain local/restricted."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D0:librispeech_en",
                cohort_id="D0",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="UNVERIFIED",
                license_id="CC-BY-4.0",
                source_url="https://www.openslr.org/12",
                evidence="OpenSLR 12 / LibriSpeech public CC BY 4.0 license; no individual cloning consent documented.",
                restrictions=restr,
            )
        )

    # 2. Multilingual LibriSpeech Italian (IT bonafide)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "Attribution required (Pratap et al., 2020, CC BY 4.0)."),
        ("transformation", "AUTHORIZED", "Indicate modifications per CC BY 4.0."),
        ("embedding", "AUTHORIZED", "Research embeddings only; do not redistribute raw speaker templates."),
        ("redistribution", "RESTRICTED", "Allowed under CC BY 4.0 with attribution; evaluate biometric ethics before open release."),
        ("generation", "UNVERIFIED", "CC BY 4.0 does NOT automatically grant individual speaker consent for voice cloning; historical D0 clones remain local/restricted."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D0:mls_it",
                cohort_id="D0",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="UNVERIFIED",
                license_id="CC-BY-4.0",
                source_url="https://www.openslr.org/94",
                evidence="OpenSLR 94 / MLS public CC BY 4.0 license; no individual cloning consent documented.",
                restrictions=restr,
            )
        )

    # 3. DEMAND background noise (CC BY-SA 3.0)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "CC BY-SA 3.0."),
        ("transformation", "AUTHORIZED", "Mixing into derivative audio triggers ShareAlike if derivative audio is redistributed."),
        ("redistribution", "RESTRICTED", "CC BY-SA 3.0 ShareAlike requires compatible license for redistributed mixed audio; keep mixed trials out of CC BY-NC open bundle unless license-compatible."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D0:bg_demand",
                cohort_id="D0",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="NOT_APPLICABLE",
                license_id="CC-BY-SA-3.0",
                source_url="https://creativecommons.org/licenses/by-sa/3.0/",
                evidence="DEMAND corpus (Thiemann et al., 2013) released under CC BY-SA 3.0.",
                restrictions=restr,
            )
        )

    # 4. Video background stems (CC BY)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "CC BY 4.0 attribution required."),
        ("transformation", "AUTHORIZED", "HTDemucs vocal-removed stems; indicate modifications."),
        ("redistribution", "RESTRICTED", "Verify per-video CC BY attribution before open redistribution."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D0:bg_video_stems",
                cohort_id="D0",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="NOT_APPLICABLE",
                license_id="CC-BY-4.0",
                source_url="https://creativecommons.org/licenses/by/4.0/legalcode",
                evidence="CC-BY video sources documented in P1 background manifest.",
                restrictions=restr,
            )
        )

    # 5. OmniVoice synthetic designed Phantom Speakers (no real human counterpart)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "Synthetic parametric voices; no human speaker counterpart."),
        ("transformation", "AUTHORIZED", "Allowed under OmniVoice model terms (Apache-2.0 on k2-fsa/OmniVoice)."),
        ("generation", "AUTHORIZED", "Parametric voice design (no human cloning); verify model card at release."),
        ("embedding", "AUTHORIZED", "Synthetic voice embeddings; no human PII."),
        ("redistribution", "AUTHORIZED", "Synthetic clean C0 Phantom audio eligible for Open package after license verification."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D0:omnivoice_designed",
                cohort_id="D0",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="NOT_APPLICABLE",
                license_id="Apache-2.0",
                source_url="https://huggingface.co/k2-fsa/OmniVoice",
                evidence="k2-fsa/OmniVoice public model repo; parametric Phantom profiles have no real human speaker.",
                restrictions=restr,
            )
        )

    # 6. Historical D0 zero-shot clones (local evaluation only; NOT authorized for Open redistribution)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "Historical D0 defensive evaluation only."),
        ("transformation", "AUTHORIZED", "Symmetric channel degradation for local evaluation."),
        ("embedding", "AUTHORIZED", "Local ECAPA manifold analysis only; do not redistribute."),
        ("generation", "RESTRICTED", "Historical D0 only; do NOT generate new clones without explicit speaker_permission."),
        ("redistribution", "PROHIBITED", "Cloned audio derived from speakers without explicit cloning consent MUST stay in Restricted local tier."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D0:omnivoice_cloned",
                cohort_id="D0",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="UNVERIFIED",
                license_id="RESTRICTED-LOCAL",
                source_url="https://huggingface.co/k2-fsa/OmniVoice",
                evidence="Historical D0 clones generated from CC BY speakers without individual cloning consent.",
                restrictions=restr,
            )
        )

    return records


def default_phase3_permissions() -> list[PermissionRecord]:
    """Granular rights matrix for Phase 3 external generator (D3) and external corpus (D4)."""
    records: list[PermissionRecord] = []

    # 1. Supertonic 3 ONNX CPU (BigScience Open RAIL-M)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "BigScience Open RAIL-M; non-harmful academic evaluation."),
        ("transformation", "AUTHORIZED", "Symmetric channel degradation for defensive evaluation."),
        ("generation", "AUTHORIZED", "Official built-in voice presets (F1-F5, M1-M5); no real human cloning."),
        ("embedding", "AUTHORIZED", "Synthetic voice embeddings; no human PII."),
        ("redistribution", "RESTRICTED", "Open RAIL-M permits redistribution with license & Attachment A use-based restrictions attached."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D3:supertonic3",
                cohort_id="D3",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="NOT_APPLICABLE",
                license_id="BigScience-OpenRAIL-M",
                source_url="https://huggingface.co/Supertone/supertonic-3",
                evidence="Verified Supertone/supertonic-3 LICENSE (BigScience Open RAIL-M) and 10 official presets.",
                restrictions=restr,
            )
        )

    # 2. MLAAD v8 (CC BY-NC 4.0)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "Non-commercial academic research under CC BY-NC 4.0 (Mueller et al., 2024)."),
        ("transformation", "AUTHORIZED", "Non-commercial DSP evaluation; indicate modifications."),
        ("embedding", "AUTHORIZED", "Non-commercial research analysis only."),
        ("redistribution", "PROHIBITED", "CC BY-NC 4.0 is non-commercial; exclude MLAAD audio from CC BY Open bundle (scores/hashes only in Reproducible tier)."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D4:mlaad",
                cohort_id="D4",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="NOT_APPLICABLE",
                license_id="CC-BY-NC-4.0",
                source_url="https://huggingface.co/datasets/mueller91/MLAAD",
                evidence="Verified mueller91/MLAAD v8 LICENSE (CC BY-NC 4.0, non-commercial research).",
                restrictions=restr,
            )
        )

    # 3. External bonafide for D4 (M-AILABS / held-out MLS disjoint speakers)
    for rt, st, restr in [
        ("analysis", "AUTHORIZED", "Public academic speech corpus; disjoint from D0/D1/D2."),
        ("transformation", "AUTHORIZED", "Symmetric channel degradation for defensive evaluation."),
        ("embedding", "AUTHORIZED", "Research analysis only; no raw biometric release."),
        ("redistribution", "RESTRICTED", "Keep external D4 audio local; publish hashes, provenance, and scores in Reproducible tier."),
    ]:
        records.append(
            PermissionRecord(
                asset_scope="cohort:D4:bonafide_external",
                cohort_id="D4",
                right_type=rt,  # type: ignore[arg-type]
                status=st,  # type: ignore[arg-type]
                speaker_permission="UNVERIFIED",
                license_id="CC-BY-4.0 / M-AILABS-Public",
                source_url="https://huggingface.co/datasets/psiyou/m-ailabs-it_IT",
                evidence="Public external speech corpora used strictly for evaluation (no cloning, no redistribution).",
                restrictions=restr,
            )
        )

    return records


def seed_permissions(db: ResearchDB, records: list[PermissionRecord] | None = None) -> int:
    """Idempotently insert permission records into DuckDB without overwriting revocations."""
    recs = records if records is not None else default_d0_permissions()
    inserted = 0
    for rec in recs:
        existing = db.conn.execute(
            "SELECT status FROM permissions WHERE permission_id = ?",
            [rec.permission_id],
        ).fetchone()
        if existing is not None:
            continue
        db.conn.execute(
            """
            INSERT INTO permissions (
                permission_id, asset_scope, cohort_id, right_type, status,
                speaker_permission, license_id, source_url, evidence, restrictions
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                rec.permission_id,
                rec.asset_scope,
                rec.cohort_id,
                rec.right_type,
                rec.status,
                rec.speaker_permission,
                rec.license_id,
                rec.source_url,
                rec.evidence,
                rec.restrictions,
            ],
        )
        inserted += 1
    return inserted


def revoke_permission(db: ResearchDB, asset_scope: str, right_type: RightType | None = None, reason: str = "") -> int:
    """Revoke one or all rights for an `asset_scope`."""
    if right_type is not None:
        rows = db.conn.execute(
            "SELECT permission_id FROM permissions WHERE asset_scope = ? AND right_type = ?",
            [asset_scope, right_type],
        ).fetchall()
        db.conn.execute(
            """
            UPDATE permissions
            SET status = 'REVOKED', revoked_at = CURRENT_TIMESTAMP,
                restrictions = CASE WHEN restrictions = '' THEN ? ELSE restrictions || ' | REVOKED: ' || ? END
            WHERE asset_scope = ? AND right_type = ?
            """,
            [reason, reason, asset_scope, right_type],
        )
    else:
        rows = db.conn.execute(
            "SELECT permission_id FROM permissions WHERE asset_scope = ?",
            [asset_scope],
        ).fetchall()
        db.conn.execute(
            """
            UPDATE permissions
            SET status = 'REVOKED', revoked_at = CURRENT_TIMESTAMP,
                restrictions = CASE WHEN restrictions = '' THEN ? ELSE restrictions || ' | REVOKED: ' || ? END
            WHERE asset_scope = ?
            """,
            [reason, reason, asset_scope],
        )
    return len(rows)


def check_permission(
    db: ResearchDB,
    asset_scope: str,
    right_type: RightType,
    *,
    require_speaker_consent: bool = False,
) -> dict[str, Any]:
    """Verify that an operation is explicitly AUTHORIZED and not REVOKED."""
    row = db.conn.execute(
        """
        SELECT permission_id, status, speaker_permission, license_id, restrictions
        FROM permissions
        WHERE asset_scope = ? AND right_type = ?
        """,
        [asset_scope, right_type],
    ).fetchone()
    if row is None:
        raise PermissionDeniedError(
            f"No permission record for scope='{asset_scope}', right='{right_type}'."
        )
    perm_id, status, spk_perm, lic, restr = row
    if status != "AUTHORIZED":
        raise PermissionDeniedError(
            f"Right '{right_type}' for '{asset_scope}' is {status} (license={lic}). Restrictions: {restr}"
        )
    if require_speaker_consent and spk_perm != "EXPLICIT_CONSENT":
        raise PermissionDeniedError(
            f"Operation requires EXPLICIT_CONSENT speaker_permission for '{asset_scope}', "
            f"but current value is '{spk_perm}'."
        )
    return {
        "permission_id": perm_id,
        "status": status,
        "speaker_permission": spk_perm,
        "license_id": lic,
        "restrictions": restr,
    }


def summarize_permissions(db: ResearchDB) -> list[dict[str, Any]]:
    """Return full rights summary table for dashboards and release checks."""
    rows = db.conn.execute(
        """
        SELECT asset_scope, cohort_id, right_type, status, speaker_permission, license_id, restrictions
        FROM permissions
        ORDER BY cohort_id, asset_scope, right_type
        """
    ).fetchall()
    return [
        {
            "asset_scope": r[0],
            "cohort_id": r[1],
            "right_type": r[2],
            "status": r[3],
            "speaker_permission": r[4],
            "license_id": r[5],
            "restrictions": r[6],
        }
        for r in rows
    ]
