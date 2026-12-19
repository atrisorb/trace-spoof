"""CLI sub-application `tracespoof research` for TRACE-Spoof 2.0 (P8–P20)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tracespoof.research import MAX_BUDGET_HOURS, RESEARCH_VERSION
from tracespoof.research.budget import get_budget_status, measure_resources
from tracespoof.research.db import ResearchDB
from tracespoof.research.paths import ResearchPaths
from tracespoof.research.rights import seed_permissions, summarize_permissions

research_app = typer.Typer(
    name="research",
    help="TRACE-Spoof 2.0 research pipelines (P8–P20), audit, budget, stats, and release.",
    no_args_is_help=True,
)
console = Console()


def _open_db(project_root: Path | None = None) -> tuple[ResearchPaths, ResearchDB]:
    paths = ResearchPaths.from_root(project_root)
    paths.ensure_dirs()
    db = ResearchDB(paths.v2_db)
    db.init_schema(paths.schema_sql)
    seed_permissions(db)
    return paths, db


@research_app.command()
def inspect(
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Inspect v1 baseline, v2 research database, hardware resources, and rights matrix."""
    paths, db = _open_db(project_root)
    with db:
        snap = measure_resources(paths.project_root)
        budget = get_budget_status(db, paths.project_root)
        gates = db.list_gates()
        perms = summarize_permissions(db)

        table = Table(title=f"TRACE-Spoof 2.0 Environment Inspection ({RESEARCH_VERSION})")
        table.add_column("Component", style="bold")
        table.add_column("Details")
        table.add_row("Project Root", str(paths.project_root))
        table.add_row("v1 Manifest (RO)", f"{paths.v1_manifest_db} (exists={paths.v1_manifest_db.exists()})")
        table.add_row("v2 Research DB", f"{paths.v2_db} (tables={len(db.list_tables())})")
        table.add_row("GPU / VRAM", f"{snap.gpu_name} | used {snap.vram_used_mib} / {snap.vram_total_mib} MiB (free {snap.vram_free_mib} MiB)")
        table.add_row("Disk (F:)", f"free {snap.disk_free_gib} GiB (min 40 GiB) | v2 used {snap.v2_disk_used_gib} / 160 GiB")
        table.add_row("Active Budget", f"{budget['active_hours']:.3f} / {budget['budget_hours']:.1f} h (remaining {budget['remaining_hours']:.3f} h)")
        table.add_row("D2 Blinding", "BLINDED (comparisons hidden)" if db.is_d2_blinded() else "UNLOCKED")
        table.add_row("Rights Records", f"{len(perms)} scoped permission entries")
        table.add_row("v2 Gates Recorded", f"{len(gates)} ({', '.join(f'{g['gate_id']}:{g['status']}' for g in gates) or 'none'})")
        console.print(table)


@research_app.command()
def status(
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Local research dashboard: budget, reserve, gates, anomalies, rights, VRAM, disk, checkpoint."""
    paths, db = _open_db(project_root)
    with db:
        budget = get_budget_status(db, paths.project_root)
        gates = db.list_gates()
        perms = summarize_permissions(db)
        paused = db.get_control("paused", {"paused": False})
        ckpt = db.get_control("checkpoint", {})
        blinded = db.is_d2_blinded()

        header = (
            f"[bold]Active Time:[/bold] {budget['active_hours']:.3f} h / {budget['budget_hours']:.1f} h  "
            f"| [bold]Remaining:[/bold] {budget['remaining_hours']:.3f} h (Reserve: {budget['reserve_hours']:.0f} h)\n"
            f"[bold]GPU:[/bold] {budget['gpu_name']} (free {budget['vram_free_mib']} / {budget['vram_total_mib']} MiB)  "
            f"| [bold]Disk:[/bold] free {budget['disk_free_gib']} GiB, v2 {budget['v2_disk_used_gib']}/160 GiB\n"
            f"[bold]State:[/bold] {'[yellow]PAUSED[/yellow]' if paused.get('paused') else '[green]ACTIVE[/green]'}  "
            f"| [bold]D2 Blinding:[/bold] {'[cyan]BLINDED (D2 comparisons hidden)[/cyan]' if blinded else '[green]UNLOCKED[/green]'}\n"
            f"[bold]Checkpoint:[/bold] last={ckpt.get('last_pipeline') or 'none'}  "
            f"| [bold]Next:[/bold] {ckpt.get('next_operation') or 'tracespoof research audit --cohort D0'}"
        )
        console.print(Panel(header, title="TRACE-Spoof 2.0 Research Dashboard", border_style="blue"))

        gate_table = Table(title="Research Gates (G8–G20)")
        gate_table.add_column("Gate", style="bold")
        gate_table.add_column("Pipeline")
        gate_table.add_column("Status")
        gate_table.add_column("Active (s)", justify="right")
        gate_table.add_column("Anomalies", justify="right")
        gate_table.add_column("Run ID")

        by_gate = {g["gate_id"]: g for g in gates}
        for num in range(8, 21):
            gid = f"G{num}"
            pid = f"P{num}"
            g = by_gate.get(gid)
            if g is None:
                gate_table.add_row(gid, pid, "[dim]PENDING[/dim]", "-", "-", "-")
            else:
                st = g["status"]
                color = {"PASSED": "green", "FAILED": "red", "PARTIAL": "yellow", "BLOCKED": "magenta"}.get(st, "white")
                gate_table.add_row(
                    gid,
                    pid,
                    f"[{color}]{st}[/{color}]",
                    f"{g['active_seconds']:.1f}",
                    str(g["anomalies_count"]),
                    g["run_id"],
                )
        console.print(gate_table)

        # Compact rights summary
        counts: dict[str, int] = {}
        for p in perms:
            counts[p["status"]] = counts.get(p["status"], 0) + 1
        console.print(
            "[bold]Rights Matrix:[/bold] "
            + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        )


@research_app.command()
def estimate(
    budget_hours: Annotated[float, typer.Option("--budget-hours", help="Total active budget in hours.")] = MAX_BUDGET_HOURS,
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Display phase-by-phase active compute budget allocation and remaining headroom."""
    paths, db = _open_db(project_root)
    with db:
        budget = get_budget_status(db, paths.project_root, budget_hours=budget_hours)
        table = Table(title=f"TRACE-Spoof 2.0 Budget Plan ({budget_hours:.1f} h total)")
        table.add_column("Phase / Block", style="bold")
        table.add_column("Allocation (h)", justify="right")
        table.add_column("Cumulative Checkpoint (h)", justify="right")
        table.add_column("Scope")

        rows = [
            ("Phase 1 (P8–P13)", "52.0", "52.0", "D0 audit (3), ASR/QC (8), metrics (5), stats (6), confounders (22), power (8)"),
            ("Phase 2 (P14–P16)", "174.0", "226.0", "Selection/pilot/freeze (10), synthesis (106), DSP (8), inference (32), forensics (10), confirm (8)"),
            ("Phase 3 (P17–P18 + Gen)", "52.0", "278.0", "D3 2nd engine (22), D4 MLAAD/M-AILABS (22), generalization (8)"),
            ("Finalization (P19–P20)", "16.0", "294.0", "Reproduction (6), report/figs/tables (4), packaging/release (6)"),
            ("Reserve", "42.0", "336.0", "Hard stop new large experiments at 320 h; absolute stop at 336 h"),
        ]
        for r in rows:
            table.add_row(*r)
        console.print(table)
        console.print(
            f"Current active usage: [bold]{budget['active_hours']:.4f} h[/bold] | "
            f"Remaining: [bold]{budget['remaining_hours']:.4f} h[/bold] | "
            f"Disk free: [bold]{budget['disk_free_gib']} GiB[/bold]"
        )


@research_app.command()
def pause(
    reason: Annotated[str, typer.Option("--reason", help="Reason for pausing execution.")] = "User requested pause",
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Pause research pipeline execution (excludes paused time from active budget)."""
    _, db = _open_db(project_root)
    with db:
        db.set_control("paused", {"paused": True, "reason": reason, "updated_at": datetime.now(UTC).isoformat()})
    console.print(f"[yellow]Research execution PAUSED:[/yellow] {reason}")


@research_app.command()
def resume(
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Resume research pipeline execution."""
    _, db = _open_db(project_root)
    with db:
        db.set_control("paused", {"paused": False, "reason": None, "updated_at": datetime.now(UTC).isoformat()})
    console.print("[green]Research execution RESUMED.[/green]")


@research_app.command()
def audit(
    cohort: Annotated[str, typer.Option("--cohort", help="Cohort to audit (e.g. D0).")] = "D0",
    verify_all_hashes: Annotated[
        bool,
        typer.Option("--verify-all-hashes/--sample-hashes", help="Verify SHA-256 of all files on disk."),
    ] = True,
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Run P8: immutable snapshot, integrity/SHA-256/join/rights audit for a cohort (default D0)."""
    from tracespoof.research.p8_audit import run_p8_audit

    paths, db = _open_db(project_root)
    with db:
        res = run_p8_audit(
            db=db,
            paths=paths,
            cohort_id=cohort,
            verify_all_hashes=verify_all_hashes,
        )
    console.print(f"[bold]Gate {res['gate_id']} ({res['pipeline_id']}):[/bold] {res['status']} (anomalies={len(res['anomalies'])})")
    console.print(f"Report JSON: {res['report_json']}")
    console.print(f"Report MD:   {res['report_md']}")
    if res["status"] != "PASSED":
        for a in res["anomalies"][:15]:
            console.print(f"  - [red]{a}[/red]")
        raise typer.Exit(code=1)


@research_app.command()
def power(
    n_sims: Annotated[int, typer.Option("--n-sims", help="Simulations per candidate design.")] = 1000,
    n_sims_finalists: Annotated[int, typer.Option("--n-sims-finalists", help="Simulations for top finalists.")] = 5000,
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Run P13: hierarchical power & cost-precision simulations for D2 sample sizing."""
    try:
        from tracespoof.research.p13_power import run_p13_power
    except ImportError:
        console.print("[yellow]P13 (power) is not yet implemented.[/yellow]")
        raise typer.Exit(code=2) from None

    paths, db = _open_db(project_root)
    with db:
        res = run_p13_power(db=db, paths=paths, n_sims=n_sims, n_sims_finalists=n_sims_finalists)
    console.print(f"[bold]Gate {res['gate_id']}:[/bold] {res['status']}")
    if res["status"] != "PASSED":
        raise typer.Exit(code=1)


@research_app.command()
def run(
    phase: Annotated[int | None, typer.Option("--phase", help="Run a research phase: 1 (P8–P13), 2 (P14–P16), 3 (P17–P18).")] = None,
    pipeline: Annotated[str | None, typer.Option("--pipeline", "-p", help="Run a single pipeline P8..P20.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Simulate execution plan without mutating artifacts.")] = False,
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Execute a research phase or individual pipeline P8–P20 with gate & budget enforcement."""
    if phase is None and pipeline is None:
        console.print("[red]Specify either --phase 1|2|3 or --pipeline P8..P20.[/red]")
        raise typer.Exit(code=2)

    phase_map = {
        1: ["P8", "P9", "P10", "P11", "P12", "P13"],
        2: ["P14", "P15", "P16"],
        3: ["P17", "P18"],
        4: ["P19", "P20"],
    }
    targets = [pipeline.upper()] if pipeline else phase_map.get(phase or 0, [])
    if not targets:
        console.print(f"[red]Invalid phase '{phase}'. Valid values: 1, 2, 3.[/red]")
        raise typer.Exit(code=2)

    if dry_run:
        console.print(f"[cyan]DRY RUN:[/cyan] would execute pipelines in order: {', '.join(targets)}")
        return

    paths, db = _open_db(project_root)
    with db:
        for pid in targets:
            res = _dispatch_pipeline(pid, db=db, paths=paths)
            console.print(f"[bold]{pid} -> Gate {res['gate_id']}: {res['status']}[/bold] ({res['report_md']})")
            if res["status"] != "PASSED":
                raise typer.Exit(code=1)


def _dispatch_pipeline(pid: str, *, db: ResearchDB, paths: ResearchPaths) -> dict:
    if pid == "P8":
        from tracespoof.research.p8_audit import run_p8_audit
        return run_p8_audit(db=db, paths=paths, cohort_id="D0")
    if pid == "P9":
        from tracespoof.research.p9_quality import run_p9_quality
        return run_p9_quality(db=db, paths=paths)
    if pid == "P10":
        from tracespoof.research.p10_metrics import run_p10_metrics
        return run_p10_metrics(db=db, paths=paths)
    if pid == "P11":
        from tracespoof.research.p11_stats import run_p11_stats
        return run_p11_stats(db=db, paths=paths)
    if pid == "P12":
        from tracespoof.research.p12_confounders import run_p12_confounders
        return run_p12_confounders(db=db, paths=paths)
    if pid == "P13":
        from tracespoof.research.p13_power import run_p13_power
        return run_p13_power(db=db, paths=paths)
    if pid == "P14":
        from tracespoof.research.p14_design_freeze import run_p14_design_freeze
        return run_p14_design_freeze(db=db, paths=paths)
    if pid == "P15":
        from tracespoof.research.p15_production import run_p15_production
        return run_p15_production(db=db, paths=paths)
    if pid == "P16":
        from tracespoof.research.p16_confirm import run_p16_confirm
        return run_p16_confirm(db=db, paths=paths)
    if pid == "P17":
        from tracespoof.research.p17_d3_engine import run_p17_d3_engine
        return run_p17_d3_engine(db=db, paths=paths)
    if pid == "P18":
        from tracespoof.research.p18_d4_external import run_p18_d4_external
        return run_p18_d4_external(db=db, paths=paths)
    if pid == "P19":
        from tracespoof.research.p19_reproduce import run_p19_reproduce
        return run_p19_reproduce(db=db, paths=paths, from_scores=True, with_inference=False)
    if pid == "P20":
        from tracespoof.research.p20_release import run_p20_release
        return run_p20_release(db=db, paths=paths, build_packages=True)
    console.print(f"[yellow]Pipeline {pid} is not yet implemented.[/yellow]")
    raise typer.Exit(code=2)


@research_app.command()
def verify(
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Verify integrity of v2 gates, JSON/MD reports, and D0 immutability."""
    paths, db = _open_db(project_root)
    issues: list[str] = []
    with db:
        gates = db.list_gates()
        for g in gates:
            full = db.get_gate(g["gate_id"])
            if full is None:
                continue
            for key in ("report_json_path", "report_md_path"):
                rp = full.get(key)
                if not rp or not Path(rp).exists():
                    issues.append(f"{g['gate_id']}: missing {key} ({rp})")
        snap_path = paths.v2_snapshots / "d0_baseline_snapshot.json"
        if snap_path.exists():
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            from tracespoof.research.db import sha256_file
            repo_evolving = {"uv.lock", "pyproject.toml"}
            notes: list[str] = []
            for rel, expected in snap.get("key_file_hashes", {}).items():
                fp = paths.project_root / rel
                if not fp.exists():
                    issues.append(f"D0 baseline file missing: {rel}")
                elif sha256_file(fp) != expected:
                    if rel in repo_evolving:
                        notes.append(f"Repo dependency file updated since D0 snapshot (expected in v2): {rel}")
                    else:
                        issues.append(f"D0 baseline file modified: {rel}")
            for n in notes:
                console.print(f"[dim]Info: {n}[/dim]")
    if issues:
        console.print("[red]Verification FAILED:[/red]")
        for i in issues:
            console.print(f"  - {i}")
        raise typer.Exit(code=1)
    console.print("[green]Verification PASSED: all recorded gates, reports, and D0 baseline hashes are intact.[/green]")


@research_app.command()
def report(
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Generate TRACE-Spoof 2.0 reports, figures, and tables (P20)."""
    from tracespoof.research.p20_release import run_p20_release

    paths, db = _open_db(project_root)
    with db:
        res = run_p20_release(db=db, paths=paths, build_packages=False)
    console.print(f"[bold]Gate {res['gate_id']} ({res['pipeline_id']}):[/bold] {res['status']}")
    if res["status"] != "PASSED":
        raise typer.Exit(code=1)


@research_app.command()
def reproduce(
    from_scores: Annotated[bool, typer.Option("--from-scores", help="Reproduce metrics & stats from authorized scores on CPU.")] = True,
    with_inference: Annotated[bool, typer.Option("--with-inference", help="Also run R2 CPU inference check on authorized C0 Phantom audio.")] = False,
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Run P19 reproducibility check (R1 CPU-only from scores + optional R2 + R3/R4 docs)."""
    from tracespoof.research.p19_reproduce import run_p19_reproduce

    paths, db = _open_db(project_root)
    with db:
        res = run_p19_reproduce(db=db, paths=paths, from_scores=from_scores, with_inference=with_inference)
    console.print(f"[bold]Gate {res['gate_id']} ({res['pipeline_id']}):[/bold] {res['status']}")
    if res["status"] != "PASSED":
        raise typer.Exit(code=1)


@research_app.command()
def release(
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Audit release tiers without writing packages.")] = True,
    package: Annotated[bool, typer.Option("--package", help="Build local release packages (Open/Reproducible/Restricted).")] = False,
    project_root: Annotated[Path | None, typer.Option("--root", help="Repository root.")] = None,
) -> None:
    """Audit or build local release packages (never pushes or deposits without explicit user authorization)."""
    paths, db = _open_db(project_root)
    with db:
        perms = summarize_permissions(db)
        prohibited = [p for p in perms if p["right_type"] == "redistribution" and p["status"] in ("PROHIBITED", "REVOKED")]
        restricted = [p for p in perms if p["right_type"] == "redistribution" and p["status"] == "RESTRICTED"]
        authorized = [p for p in perms if p["right_type"] == "redistribution" and p["status"] == "AUTHORIZED"]
        console.print(
            f"Release pre-check (dry_run={dry_run}, package={package}): "
            f"redistribution AUTHORIZED={len(authorized)}, RESTRICTED={len(restricted)}, PROHIBITED/REVOKED={len(prohibited)}"
        )
        if package and not dry_run:
            from tracespoof.research.p20_release import run_p20_release

            res = run_p20_release(db=db, paths=paths, build_packages=True)
            console.print(f"[bold]Gate {res['gate_id']} ({res['pipeline_id']}):[/bold] {res['status']}")
            if res["status"] != "PASSED":
                raise typer.Exit(code=1)
