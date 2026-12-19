# Ethics, Dual-Use, and Biometric Governance (`ETHICS.md`)

## 1. Consent and Scenario B Enforcement
Voice cloning of identifiable human speakers creates biometric and impersonation risks. Because explicit written biometric consent (`EXPLICIT_CONSENT`) was not obtained for external speakers in `D1`/`D2`, TRACE-Spoof 2.0 enforced **Scenario B**:
- **Zero new voice clones** were generated in Phase 2 (`P14`–`P16`) or Phase 3 (`P17`–`P18`).
- Hypothesis `H2` (designed vs. cloned voice origin) is strictly delimited to historical `D0` (`Restricted` local tier).

## 2. Speaker Privacy & Pseudonymization
- All speakers in `D1` and `D2` are drawn from public CC-BY-4.0 Multilingual LibriSpeech (OpenSLR 94) and mapped to pseudonymous IDs in `data/v2/research.duckdb`.
- Raw biometric embeddings (`ecapa_embeddings`), enrollment clips, and original speaker lookup keys are explicitly blocked from `Open` and `Reproducible` release tiers by `FORBIDDEN_OPEN_PATTERNS` in `src/tracespoof/research/p20_release.py`.

## 3. Dual-Use & Non-Commercial External Data
- External spoof corpus `mueller91/MLAAD-tiny` is licensed `CC-BY-NC-4.0` (non-commercial research only). It is never redistributed in TRACE-Spoof packages; users replicating `D4` must fetch it directly from HuggingFace under its upstream license.
- No audio deepfake generation weights are redistributed by this repository.

## 4. Honest Scientific Claims
- This work achieves Completion Level **L4** (cross-generator and external-corpus validation) with **L5** local packaging readiness.
- External data validation (`D4`) is explicitly distinguished from independent third-party code replication (`NOT_YET_PERFORMED_BY_EXTERNAL_REVIEWER`) and peer review.
- No Zenodo/OSF deposit or DOI minting is performed without explicit user authorization.
