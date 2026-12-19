# Security, Privacy, and Takedown Policy

## Scope & Dual-Use Safeguards
TRACE-Spoof 2.0 is a **defensive audio anti-spoofing research benchmark**. To minimize dual-use and privacy risks:
- **Zero unauthorized voice cloning**: Prospective cohorts (`D1`, `D2`) execute Scenario B using synthetic designed ("Phantom") voices only.
- **Strict Release Tier Separation**:
  - `Open 1.0`: Explicitly `AUTHORIZED` clean (`C0`) Phantom synthetic audio only (zero bonafide, cloned, enrollment, or PII files).
  - `Reproducible 2.0`: Permitted Parquet detector scores, aggregate JSONs, configs, and code manifests (zero audio, zero biometrics).
  - `Restricted`: Local-only inventory (`D0` clones, enrollment clips, raw ECAPA biometric vectors, external `MLAAD-tiny` `CC-BY-NC-4.0` audio).

## Reporting Security Issues or Removal Requests
If you identify:
- Accidental leakage of PII, biometric embeddings, or restricted audio;
- A licensing or attribution discrepancy; or
- A vulnerability in the evaluation toolkit;

please open a private security advisory on the repository or contact the maintainer directly with the affected asset identifier, SHA-256 hash, and requested action. Verified removal/revocation requests are enforced immediately via the DuckDB `permissions` table (`status = 'REVOKED'`), which automatically blocks downstream analysis and packaging.
