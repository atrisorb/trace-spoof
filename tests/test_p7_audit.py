"""Unit tests for Pipeline P7 (external detector auditing & static LaTeX verification)."""

from __future__ import annotations

from pathlib import Path

from tracespoof.pipelines.p7_release import _run_synthetic_audit_smoke, verify_latex_paper


def test_synthetic_audit_smoke() -> None:
    assert _run_synthetic_audit_smoke() is True


def test_verify_latex_paper_structure() -> None:
    paper_dir = Path("paper")
    ok, metrics, failures = verify_latex_paper(paper_dir)
    assert ok, f"LaTeX verification failed: {failures}"
    assert metrics["inputs_checked"] >= 5
    assert metrics["figures_checked"] == 5
    assert metrics["citations_checked"] >= 10
