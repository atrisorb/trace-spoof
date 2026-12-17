"""Public CLI entrypoint for TRACE-Spoof (`tracespoof`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from tracespoof import __version__
from tracespoof.pipelines.p0_bootstrap import run_p0
from tracespoof.pipelines.p1_curation import run_p1
from tracespoof.pipelines.p2_synthesis import run_p2
from tracespoof.pipelines.p3_degradation import degrade_directory, run_p3
from tracespoof.pipelines.p4_inference import run_p4
from tracespoof.pipelines.p5_forensics import run_p5
from tracespoof.pipelines.p6_report import run_p6
from tracespoof.pipelines.p7_release import audit_external_detector, run_p7
from tracespoof.research.cli import research_app

app = typer.Typer(
    name="tracespoof",
    help="TRACE-Spoof: Speech Anti-Spoofing Benchmark & Auditing Toolkit.",
    no_args_is_help=True,
)
app.add_typer(research_app, name="research")
console = Console()


def _render_p0_summary(result) -> None:  # type: ignore[no-untyped-def]
    table = Table(title=f"Pipeline P0 / Gate G0 ({result.run_id})")
    table.add_column("Check", style="bold")
    table.add_column("Value")
    table.add_column("Status")

    gpu = result.metrics["gpu"]
    ff = result.metrics["ffmpeg"]
    disk = result.metrics["disk"]
    vs = result.metrics["voicestudio"]

    table.add_row(
        "PyTorch CUDA",
        f"{gpu['gpu_name']} (driver {gpu['driver_version']}, free {gpu['free_vram_mib']} MiB)",
        "[green]PASS[/green]" if gpu["cuda_available"] else "[red]FAIL[/red]",
    )
    table.add_row(
        "FFmpeg libopus + soxr",
        ff["ffmpeg_version"],
        "[green]PASS[/green]" if (ff["has_libopus"] and ff["has_soxr"]) else "[red]FAIL[/red]",
    )
    table.add_row(
        "Free Disk Space",
        f"{disk['free_disk_gb']} GB (min {disk['min_required_gb']} GB)",
        "[green]PASS[/green]"
        if disk["free_disk_gb"] >= disk["min_required_gb"]
        else "[red]FAIL[/red]",
    )
    table.add_row(
        "VoiceStudio MCP",
        f"status={vs['status']}, engine={vs['engine']}, version={vs['version']}",
        "[green]PASS[/green]"
        if vs["status"] in ("ok", "skipped")
        else "[red]FAIL[/red]",
    )
    console.print(table)

    if result.passed:
        console.print("[bold green]Gate G0 PASSED.[/bold green]")
    else:
        console.print("[bold red]Gate G0 FAILED:[/bold red]")
        for f in result.failures:
            console.print(f"  - {f}")


@app.command()
def version() -> None:
    """Print the installed tracespoof version."""
    console.print(f"tracespoof {__version__}")


@app.command()
def init(
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Path to experiment_matrix.yaml (defaults to configs/experiment_matrix.yaml).",
        ),
    ] = None,
    skip_voicestudio: Annotated[
        bool,
        typer.Option(
            "--skip-voicestudio",
            help="Skip VoiceStudio MCP check (for offline/CI diagnostics only).",
        ),
    ] = False,
) -> None:
    """Run Pipeline P0: validate configs, initialize manifest.duckdb, and verify Gate G0."""
    result = run_p0(experiment_config=config, skip_voicestudio=skip_voicestudio)
    _render_p0_summary(result)
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def run(
    pipeline: Annotated[
        str,
        typer.Option(
            "--pipeline",
            "-p",
            help="Pipeline to execute: P0, P1, P2, P3, P4, P5, P6, P7, or ALL.",
        ),
    ],
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Optional path to experiment_matrix.yaml.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            help="Optional max items to process in this run (for resumable block execution).",
        ),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers",
            help="P3 only: number of parallel CPU worker processes (default: min(cpu_count, 8)).",
        ),
    ] = None,
    detector: Annotated[
        str | None,
        typer.Option(
            "--detector",
            help="P4 only: run a single detector_id (aasist | rawnet2 | ssl_aasist_xlsr | wavlm_forensic).",
        ),
    ] = None,
    skip_asr_qc: Annotated[
        bool,
        typer.Option(
            "--skip-asr-qc",
            help="P2 only: skip the 10% ASR WER check after all masters are validated.",
        ),
    ] = False,
    skip_voicestudio: Annotated[
        bool,
        typer.Option(
            "--skip-voicestudio",
            help="P0 only: skip VoiceStudio MCP check (offline/CI diagnostics).",
        ),
    ] = False,
) -> None:
    """Execute one or more TRACE-Spoof benchmark pipelines with gate enforcement."""
    target = pipeline.upper()
    if target == "P0":
        result = run_p0(experiment_config=config, skip_voicestudio=skip_voicestudio)
        _render_p0_summary(result)
        if not result.passed:
            raise typer.Exit(code=1)
        return

    if target == "P1":
        res = run_p1(experiment_config=config)
        table = Table(title="Pipeline P1 / Gate G1")
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        for key in (
            "speakers_total",
            "speakers_breakdown",
            "prompts_total",
            "bonafide_masters_total",
            "demand_tracks",
            "video_stem_tracks",
            "cloned_profiles",
            "designed_profiles",
            "unmatched_tokens",
        ):
            table.add_row(key, str(res.metrics.get(key)))
        console.print(table)
        if res.passed:
            console.print("[bold green]Gate G1 PASSED.[/bold green]")
        else:
            console.print("[bold red]Gate G1 FAILED:[/bold red]")
            for f in res.failures:
                console.print(f"  - {f}")
            raise typer.Exit(code=1)
        return

    if target == "P2":
        res_p2 = run_p2(experiment_config=config, limit=limit, skip_asr_qc=skip_asr_qc)
        table = Table(title="Pipeline P2 / Gate G2")
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        for key in (
            "validated_total",
            "counts_by_source",
            "succeeded_this_run",
            "failed_qc_this_run",
            "transport_errors_this_run",
            "aborted_reason",
            "missing_files",
            "sha_mismatches",
            "asr_qc",
        ):
            table.add_row(key, str(res_p2.metrics.get(key)))
        console.print(table)
        if res_p2.passed:
            console.print("[bold green]Gate G2 PASSED.[/bold green]")
        else:
            console.print("[bold yellow]Gate G2 NOT YET PASSED:[/bold yellow]")
            for f in res_p2.failures:
                console.print(f"  - {f}")
            raise typer.Exit(code=1)
        return

    if target == "P3":
        res_p3 = run_p3(experiment_config=config, workers=workers, limit=limit)
        table = Table(title="Pipeline P3 / Gate G3")
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        for key in (
            "eval_trials_total",
            "expected_total",
            "processed_trials_this_run",
            "snr_trials",
            "max_abs_snr_error_db",
            "snr_violations",
            "missing_files",
            "workers",
        ):
            table.add_row(key, str(res_p3.metrics.get(key)))
        console.print(table)
        if res_p3.passed:
            console.print("[bold green]Gate G3 PASSED.[/bold green]")
        else:
            console.print("[bold yellow]Gate G3 NOT YET PASSED:[/bold yellow]")
            for f in res_p3.failures:
                console.print(f"  - {f}")
            raise typer.Exit(code=1)
        return

    if target == "P4":
        res_p4 = run_p4(experiment_config=config, only_detector=detector)
        table = Table(title="Pipeline P4 / Gate G4")
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        for key in (
            "total_scores",
            "expected_total",
            "nan_or_inf_count",
            "free_vram_mib_at_start",
            "c0_en_sanity",
        ):
            table.add_row(key, str(res_p4.metrics.get(key)))
        console.print(table)
        if res_p4.passed:
            console.print("[bold green]Gate G4 PASSED.[/bold green]")
        else:
            console.print("[bold yellow]Gate G4 NOT YET PASSED:[/bold yellow]")
            for f in res_p4.failures:
                console.print(f"  - {f}")
            raise typer.Exit(code=1)
        return

    if target == "P5":
        res_p5 = run_p5(experiment_config=config, workers=workers)
        table = Table(title="Pipeline P5 / Gate G5")
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        for key in (
            "acoustics_rows",
            "subband_attribution_rows",
            "manifold",
            "free_vram_mib_at_start",
        ):
            table.add_row(key, str(res_p5.metrics.get(key)))
        console.print(table)
        if res_p5.passed:
            console.print("[bold green]Gate G5 PASSED.[/bold green]")
        else:
            console.print("[bold yellow]Gate G5 NOT YET PASSED:[/bold yellow]")
            for f in res_p5.failures:
                console.print(f"  - {f}")
            raise typer.Exit(code=1)
        return

    if target == "P6":
        res_p6 = run_p6(experiment_config=config)
        table = Table(title="Pipeline P6 / Gate G6")
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        for key in (
            "macros_count",
            "tables_generated",
            "figures_generated",
            "hypotheses_tested",
            "results_json",
        ):
            table.add_row(key, str(res_p6.metrics.get(key)))
        console.print(table)
        if res_p6.passed:
            console.print("[bold green]Gate G6 PASSED.[/bold green]")
        else:
            console.print("[bold yellow]Gate G6 NOT YET PASSED:[/bold yellow]")
            for f in res_p6.failures:
                console.print(f"  - {f}")
            raise typer.Exit(code=1)
        return

    if target == "P7":
        res_p7 = run_p7(experiment_config=config)
        table = Table(title="Pipeline P7 / Gate G7")
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        for key in (
            "protocol_manifest_rows",
            "paper",
            "audit_smoke_ok",
            "ruff_ok",
            "pytest_ok",
            "uv_build_ok",
        ):
            table.add_row(key, str(res_p7.metrics.get(key)))
        console.print(table)
        if res_p7.passed:
            console.print("[bold green]Gate G7 PASSED.[/bold green]")
        else:
            console.print("[bold red]Gate G7 FAILED:[/bold red]")
            for f in res_p7.failures:
                console.print(f"  - {f}")
            raise typer.Exit(code=1)
        return

    console.print(
        f"[yellow]Pipeline '{target}' is not yet implemented (currently available: P0–P7).[/yellow]"
    )
    raise typer.Exit(code=2)


@app.command()
def degrade(
    input_dir: Annotated[Path, typer.Argument(help="Directory of input WAV files.")],
    output_dir: Annotated[Path, typer.Argument(help="Output directory for degraded files.")],
    preset: Annotated[
        str,
        typer.Option(
            "--preset",
            help="Degradation preset: clean-lufs23 | whatsapp-opus32 | voip-opus16 | dubbing-bg05.",
        ),
    ] = "whatsapp-opus32",
    backgrounds_dir: Annotated[
        Path | None,
        typer.Option(
            "--backgrounds-dir",
            help="Background pool root (demand/ + video_stems/) for dubbing-bg05.",
        ),
    ] = None,
) -> None:
    """Apply standalone ITU-R BS.1770-4 + ITU-T P.56 SNR + libopus degradation chain."""
    count = degrade_directory(
        input_dir,
        output_dir,
        preset=preset,
        backgrounds_dir=backgrounds_dir,
    )
    console.print(
        f"[bold green]Degraded {count} WAV file(s) with preset '{preset}' -> {output_dir}[/bold green]"
    )


@app.command()
def audit(
    detector_onnx: Annotated[
        Path,
        typer.Option(
            "--detector-onnx",
            help="Path to external detector model (.onnx or TorchScript .pt/.ts).",
        ),
    ],
    manifest: Annotated[
        Path,
        typer.Option("--manifest", help="Path to manifest.duckdb."),
    ] = Path("data/store/manifest.duckdb"),
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for audit report."),
    ] = Path("report"),
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="Optional trial limit for quick smoke audits."),
    ] = None,
) -> None:
    """Audit an external ONNX or TorchScript spoof detector against the TRACE-Spoof matrix."""
    rep = audit_external_detector(detector_onnx, manifest, out, limit=limit)
    console.print(
        f"[bold green]Audit complete ({rep['n_trials_evaluated']} trials) -> "
        f"{out / 'audit_summary.md'}[/bold green]"
    )


@app.command()
def report(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to experiment_matrix.yaml."),
    ] = None,
) -> None:
    """Regenerate LaTeX tables, result macros, and vector figures from Parquet stores."""
    res_p6 = run_p6(experiment_config=config)
    if res_p6.passed:
        console.print(
            f"[bold green]Report generated (Gate G6 PASSED): "
            f"{res_p6.metrics['macros_count']} macros, "
            f"{res_p6.metrics['tables_generated']} tables, "
            f"{res_p6.metrics['figures_generated']} figures.[/bold green]"
        )
    else:
        console.print("[bold red]Report generation failed:[/bold red]")
        for f in res_p6.failures:
            console.print(f"  - {f}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
