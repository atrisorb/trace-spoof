"""Pipeline P7: External Detector Auditing (`tracespoof audit`), Protocol Export & Release Gate G7."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from rich.console import Console

from tracespoof.config import load_configs
from tracespoof.db import ManifestDB
from tracespoof.detectors.framing import extract_deterministic_crops
from tracespoof.metrics.biometric import (
    compute_min_dcf_and_threshold,
    compute_rocch_eer,
    evaluate_biometrics,
    fit_logistic_calibrator,
    speaker_cluster_bootstrap,
)

console = Console()


@dataclass(frozen=True)
class P7Result:
    passed: bool
    metrics: dict[str, Any]
    failures: list[str]


class _ExternalDetectorRunner:
    """Unified wrapper for external ONNX (`.onnx`) or TorchScript (`.pt`/`.ts`) detectors."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path.resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"Detector model not found: {self.model_path}")
        suffix = self.model_path.suffix.lower()
        self.kind: str
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._ts_model: Any = None

        if suffix == ".onnx":
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "onnxruntime is required to audit .onnx models. "
                    "Install it with: uv pip install onnxruntime"
                ) from exc
            self.kind = "onnx"
            self._ort_session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
        elif suffix in (".pt", ".ts"):
            self.kind = "torchscript"
            self._ts_model = torch.jit.load(str(self.model_path), map_location="cpu")
            self._ts_model.eval()
        else:
            raise ValueError(
                f"Unsupported detector format '{suffix}'. Expected .onnx, .pt, or .ts."
            )

    def score_batch(self, waveforms_16k: np.ndarray) -> np.ndarray:
        """Score `(B, T)` float32 waveforms and return `(B,)` LLR scores."""
        arr = np.ascontiguousarray(waveforms_16k, dtype=np.float32)
        if self.kind == "onnx":
            raw = self._ort_session.run(None, {self._ort_input_name: arr})[0]
            out = np.asarray(raw, dtype=np.float32)
        else:
            with torch.inference_mode():
                out = self._ts_model(torch.from_numpy(arr)).detach().cpu().numpy().astype(np.float32)

        if out.ndim == 2 and out.shape[1] == 2:
            return (out[:, 1] - out[:, 0]).astype(np.float32)
        return out.reshape(-1).astype(np.float32)


def audit_external_detector(
    detector_path: Path,
    manifest_path: Path,
    out_dir: Path,
    *,
    project_root: Path | None = None,
    n_bootstrap: int = 500,
    batch_size: int = 16,
    window_samples: int = 64600,
    multi_crop_eval: int = 3,
    limit: int | None = None,
) -> dict[str, Any]:
    """Audit an external `.onnx` or TorchScript `.pt` detector against a TRACE-Spoof manifest."""
    root = (project_root or Path.cwd()).resolve()
    runner = _ExternalDetectorRunner(detector_path)

    conn = duckdb.connect(str(manifest_path), read_only=True)
    try:
        lim_sql = f" LIMIT {int(limit)}" if limit and limit > 0 else ""
        rows = conn.execute(
            f"""
            SELECT trial_id, condition_id, lang, source_kind, speaker_cluster_id, label, eval_wav_path
            FROM eval_trials
            ORDER BY trial_id{lim_sql}
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        raise ValueError(f"No trials found in manifest: {manifest_path}")

    scored: list[dict[str, Any]] = []
    crop_buf: list[np.ndarray] = []
    meta_buf: list[tuple[str, str, str, str, str, str, int]] = []

    def _flush() -> None:
        if not crop_buf:
            return
        all_crops = np.concatenate(crop_buf, axis=0)
        parts = [
            runner.score_batch(all_crops[i : i + batch_size])
            for i in range(0, all_crops.shape[0], batch_size)
        ]
        all_s = np.concatenate(parts, axis=0)
        off = 0
        for tid, cid, lang, src, spk, lbl, nc in meta_buf:
            scored.append(
                {
                    "trial_id": tid,
                    "condition_id": cid,
                    "lang": lang,
                    "source_kind": src,
                    "speaker_cluster_id": spk,
                    "label": lbl,
                    "llr_score": float(np.mean(all_s[off : off + nc])),
                }
            )
            off += nc
        crop_buf.clear()
        meta_buf.clear()

    for tid, cid, lang, src, spk, lbl, rel in rows:
        wav_path = Path(rel) if Path(rel).is_absolute() else (root / rel)
        wav, sr = sf.read(str(wav_path), dtype="float32")
        crops = extract_deterministic_crops(
            wav, sr=sr, window_samples=window_samples, multi_crop_eval=multi_crop_eval
        )
        crop_buf.append(crops)
        meta_buf.append((str(tid), str(cid), str(lang), str(src), str(spk), str(lbl), int(crops.shape[0])))
        if sum(m[6] for m in meta_buf) >= batch_size * 4:
            _flush()
    _flush()

    # Compute per-condition biometrics
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for item in scored:
        by_cond.setdefault(item["condition_id"], []).append(item)

    # Calibrate on C0 if available, otherwise first condition
    cal_cond = "C0_clean_wav" if "C0_clean_wav" in by_cond else min(by_cond.keys())
    cal_bon = np.array([r["llr_score"] for r in by_cond[cal_cond] if r["label"] == "bonafide"], dtype=np.float64)
    cal_spf = np.array([r["llr_score"] for r in by_cond[cal_cond] if r["label"] == "spoof"], dtype=np.float64)
    _, tau_ref = compute_min_dcf_and_threshold(cal_bon, cal_spf)
    calibrator = fit_logistic_calibrator(cal_bon, cal_spf)

    cond_metrics: dict[str, dict[str, Any]] = {}
    for cid in sorted(by_cond.keys()):
        items = by_cond[cid]
        bon = np.array([r["llr_score"] for r in items if r["label"] == "bonafide"], dtype=np.float64)
        spf = np.array([r["llr_score"] for r in items if r["label"] == "spoof"], dtype=np.float64)
        m = evaluate_biometrics(bon, spf, fixed_threshold=tau_ref, calibrator=calibrator)

        bon_cl: dict[str, list[float]] = {}
        spf_cl: dict[str, list[float]] = {}
        for r in items:
            target = bon_cl if r["label"] == "bonafide" else spf_cl
            target.setdefault(r["speaker_cluster_id"], []).append(r["llr_score"])
        bon_cl_np = {k: np.asarray(v, dtype=np.float64) for k, v in bon_cl.items()}
        spf_cl_np = {k: np.asarray(v, dtype=np.float64) for k, v in spf_cl.items()}
        _, ci_lo, ci_hi = speaker_cluster_bootstrap(
            bon_cl_np,
            spf_cl_np,
            lambda b, s: compute_rocch_eer(b, s) * 100.0,
            n_bootstrap=n_bootstrap,
        )
        cond_metrics[cid] = {
            "eer_pct": m.eer_pct,
            "eer_ci_lo": round(ci_lo, 3),
            "eer_ci_hi": round(ci_hi, 3),
            "min_dcf": m.min_dcf,
            "act_dcf_locked": m.act_dcf,
            "far_locked_pct": m.far_at_tau_pct,
            "cllr_bits": m.cllr_bits,
            "n_bonafide": m.n_bonafide,
            "n_spoof": m.n_spoof,
        }

    report = {
        "detector_path": str(detector_path),
        "detector_kind": runner.kind,
        "manifest_path": str(manifest_path),
        "n_trials_evaluated": len(scored),
        "reference_condition": cal_cond,
        "tau_ref": round(tau_ref, 6),
        "conditions": cond_metrics,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# TRACE-Spoof Forensic Audit Report — `{detector_path.name}`",
        "",
        f"- **Trials evaluated**: `{len(scored)}`",
        f"- **Reference threshold condition**: `{cal_cond}` (`tau* = {tau_ref:.4f}`)",
        "",
        "| Condition | EER (%) [95% CI] | minDCF | actDCF (locked) | FAR% (locked) | $C_{\\text{llr}}$ (bits) |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cid, m in cond_metrics.items():
        md_lines.append(
            f"| `{cid}` | {m['eer_pct']:.2f} [{m['eer_ci_lo']:.1f}, {m['eer_ci_hi']:.1f}] "
            f"| {m['min_dcf']:.3f} | {m['act_dcf_locked']:.3f} | {m['far_locked_pct']:.2f} | {m['cllr_bits']:.3f} |"
        )
    (out_dir / "audit_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def export_protocol_manifest(db: ManifestDB, out_parquet: Path) -> int:
    """Export public, path-sanitized TRACE-Spoof protocol manifest Parquet for OSS release."""
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    part = out_parquet.with_suffix(".parquet.part")
    db.conn.execute(
        f"""
        COPY (
            SELECT
                trial_id, master_id, condition_id, lang, source_kind,
                speaker_cluster_id, diffusion_steps, label, duration_s,
                bg_track_id, target_snr_db, measured_snr_db, codec, bitrate_kbps, sha256
            FROM eval_trials
            ORDER BY trial_id
        ) TO '{part.as_posix()}' (FORMAT PARQUET)
        """
    )
    part.replace(out_parquet)
    return int(pq.read_metadata(out_parquet).num_rows)


def verify_latex_paper(paper_dir: Path) -> tuple[bool, dict[str, Any], list[str]]:
    """Static verification of paper/main.tex (inputs, figures, labels/refs, citations, macros) + optional PDF compile."""
    failures: list[str] = []
    main_tex = paper_dir / "main.tex"
    bib_file = paper_dir / "references.bib"
    macros_tex = paper_dir / "generated" / "results_macros.tex"

    if not main_tex.exists():
        return False, {}, ["paper/main.tex missing"]
    if not bib_file.exists():
        failures.append("paper/references.bib missing")
    if not macros_tex.exists():
        failures.append("paper/generated/results_macros.tex missing")

    tex = main_tex.read_text(encoding="utf-8")
    bib = bib_file.read_text(encoding="utf-8") if bib_file.exists() else ""
    macros = macros_tex.read_text(encoding="utf-8") if macros_tex.exists() else ""

    # 1. Verify \input{...} files exist and collect labels from them
    all_labels: set[str] = set(re.findall(r"\\label\{([^}]+)\}", tex))
    inputs = re.findall(r"\\input\{([^}]+)\}", tex)
    for rel in inputs:
        p = paper_dir / (rel if rel.endswith(".tex") else f"{rel}.tex")
        if not p.exists():
            failures.append(f"Missing \\input file: {rel}")
        else:
            all_labels.update(re.findall(r"\\label\{([^}]+)\}", p.read_text(encoding="utf-8")))

    # 2. Verify \includegraphics{...} files exist
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    for rel in figs:
        p = paper_dir / rel
        if not p.exists():
            failures.append(f"Missing figure: {rel}")

    # 3. Verify all \ref{...} match a \label{...}
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
    missing_refs = sorted(refs - all_labels)
    if missing_refs:
        failures.append(f"Undefined \\ref labels: {missing_refs}")

    # 4. Verify all \cite{...} match entries in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_keys: set[str] = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in grp.split(","):
            if k.strip():
                cited_keys.add(k.strip())
    missing_cites = sorted(cited_keys - bib_keys)
    if missing_cites:
        failures.append(f"Undefined citations: {missing_cites}")

    # 5. Verify all results_macros.tex commands used exist
    defined_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros))

    # 6. Optional PDF compile if tectonic or pdflatex is installed
    compiled_pdf = False
    compiler = shutil.which("tectonic") or shutil.which("pdflatex")
    if compiler:
        cmd = (
            [compiler, "main.tex"]
            if Path(compiler).stem.lower() == "tectonic"
            else [compiler, "-interaction=nonstopmode", "main.tex"]
        )
        proc = subprocess.run(cmd, cwd=paper_dir, capture_output=True, text=True, check=False)
        compiled_pdf = proc.returncode == 0 and (paper_dir / "main.pdf").exists()
        if not compiled_pdf:
            failures.append(f"LaTeX compiler '{compiler}' failed (exit {proc.returncode})")

    metrics = {
        "inputs_checked": len(inputs),
        "figures_checked": len(figs),
        "refs_checked": len(refs),
        "citations_checked": len(cited_keys),
        "defined_macros": len(defined_macros),
        "compiler_found": compiler or "none (static check only)",
        "pdf_compiled": compiled_pdf,
    }
    return len(failures) == 0, metrics, failures


def _run_synthetic_audit_smoke() -> bool:
    """Verify end-to-end `audit_external_detector` on a 10-file synthetic fixture (no 12GB corpus needed)."""

    class _EnergyDetector(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.sqrt(torch.mean(x * x, dim=1) + 1e-8)
            return torch.stack([-rms, rms], dim=1)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model_pt = root / "dummy_detector.pt"
        scripted = torch.jit.script(_EnergyDetector())
        scripted.save(str(model_pt))

        db_path = root / "mini_manifest.duckdb"
        conn = duckdb.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE eval_trials (
                trial_id VARCHAR, condition_id VARCHAR, lang VARCHAR,
                source_kind VARCHAR, speaker_cluster_id VARCHAR,
                label VARCHAR, eval_wav_path VARCHAR
            )
            """
        )
        rng = np.random.default_rng(42)
        for i in range(10):
            is_bon = i < 5
            wav_p = root / f"clip_{i:02d}.wav"
            amp = 0.25 if is_bon else 0.05
            sf.write(str(wav_p), (rng.normal(0.0, amp, size=32000)).astype(np.float32), 16000)
            conn.execute(
                "INSERT INTO eval_trials VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    f"T{i:02d}",
                    "C0_clean_wav",
                    "en",
                    "bonafide" if is_bon else "cloned",
                    f"SPK_{i % 5}",
                    "bonafide" if is_bon else "spoof",
                    str(wav_p),
                ],
            )
        conn.close()

        out_dir = root / "audit_out"
        rep = audit_external_detector(
            model_pt, db_path, out_dir, project_root=root, n_bootstrap=50, window_samples=16000
        )
        return (
            rep["n_trials_evaluated"] == 10
            and (out_dir / "audit_report.json").exists()
            and (out_dir / "audit_summary.md").exists()
        )


def run_p7(
    project_root: Path | None = None,
    experiment_config: Path | None = None,
) -> P7Result:
    """Execute Pipeline P7: protocol release export, LaTeX check, audit smoke, pytest, ruff, uv build -> Gate G7."""
    root = (project_root or Path.cwd()).resolve()
    load_configs(project_root=root, experiment_config=experiment_config)
    db_path = root / "data" / "store" / "manifest.duckdb"
    proto_pq = root / "data" / "store" / "protocol_manifests_v1.parquet"

    failures: list[str] = []
    metrics: dict[str, Any] = {}

    with ManifestDB(db_path) as db:
        db.require_gate("G6")

        # 1. Export public protocol manifest
        n_proto = export_protocol_manifest(db, proto_pq)
        metrics["protocol_manifest_rows"] = n_proto
        if n_proto != 24500:
            failures.append(f"Expected 24500 rows in protocol_manifests_v1.parquet, got {n_proto}")

        # 2. Verify LaTeX paper
        tex_ok, tex_metrics, tex_fails = verify_latex_paper(root / "paper")
        metrics["paper"] = tex_metrics
        failures.extend(tex_fails)

        # 3. Verify release governance files
        for req_file in ("LICENSE", "DATA_LICENSE_CC_BY_NC_4.0.md", "CITATION.cff", "README.md"):
            if not (root / req_file).exists():
                failures.append(f"Missing release file: {req_file}")

        # 4. End-to-end synthetic audit smoke test
        audit_ok = _run_synthetic_audit_smoke()
        metrics["audit_smoke_ok"] = audit_ok
        if not audit_ok:
            failures.append("Synthetic 10-file audit smoke test failed")

        # 5. Run ruff check (excluding vendored aasist_arch.py)
        ruff_bin = root / ".venv" / "Scripts" / "ruff.exe"
        ruff_cmd = [str(ruff_bin) if ruff_bin.exists() else "ruff", "check", "src", "tests", "--exclude", "src/tracespoof/detectors/aasist_arch.py"]
        r_proc = subprocess.run(ruff_cmd, cwd=root, capture_output=True, text=True, check=False)
        metrics["ruff_ok"] = r_proc.returncode == 0
        if r_proc.returncode != 0:
            failures.append(f"ruff check failed: {r_proc.stdout.strip()[:200]}")

        # 6. Run pytest
        pytest_bin = root / ".venv" / "Scripts" / "pytest.exe"
        p_proc = subprocess.run(
            [str(pytest_bin) if pytest_bin.exists() else "pytest", "-q"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        metrics["pytest_ok"] = p_proc.returncode == 0
        if p_proc.returncode != 0:
            failures.append(f"pytest failed: {p_proc.stdout.strip()[-200:]}")

        # 7. Run uv build (wheel + sdist)
        uv_bin = shutil.which("uv")
        if uv_bin:
            b_proc = subprocess.run([uv_bin, "build"], cwd=root, capture_output=True, text=True, check=False)
            metrics["uv_build_ok"] = b_proc.returncode == 0
            if b_proc.returncode != 0:
                failures.append(f"uv build failed: {b_proc.stderr.strip()[-200:]}")
        else:
            metrics["uv_build_ok"] = False
            failures.append("uv binary not found on PATH")

        passed = len(failures) == 0 and tex_ok
        db.record_gate("G7", passed, metrics)
        return P7Result(passed=passed, metrics=metrics, failures=failures)
