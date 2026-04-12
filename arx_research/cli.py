"""CLI interface for arx-research.

All commands are Click commands with proper types and help text.
All terminal output uses Rich Console.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from arx_research import __version__
from arx_research.config import load_config
from arx_research.db.store import ResearchStore

console = Console()

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _get_config(ctx: click.Context):
    config_path = ctx.obj.get("config") if ctx.obj else None
    return load_config(config_path)


def _get_research_dir(config) -> Path:
    return Path(config.output.report_dir)


def _get_db_path(config) -> Path:
    return _get_research_dir(config) / "findings.db"


def _get_store(config) -> ResearchStore | None:
    db_path = _get_db_path(config)
    if not db_path.exists():
        console.print("[yellow]No research database found. Run 'arx-research init' first.[/yellow]")
        return None
    return ResearchStore(db_path)


def _create_backends(config):
    from arx_research.llm.anthropic import AnthropicBackend
    from arx_research.llm.openai_compat import OpenAICompatBackend

    if config.llm.provider == "anthropic":
        agent_backend = AnthropicBackend(model=config.llm.model, api_key_env=config.llm.api_key_env)
    else:
        agent_backend = OpenAICompatBackend(model=config.llm.model)

    if config.judge.provider == "anthropic":
        judge_backend = AnthropicBackend(model=config.judge.model, api_key_env=config.llm.api_key_env)
    else:
        judge_backend = OpenAICompatBackend(model=config.judge.model)

    return agent_backend, judge_backend


# --------------------------------------------------------------------------
# CLI group
# --------------------------------------------------------------------------

@click.group()
@click.option("--config", "-c", type=click.Path(exists=False), default=None, help="Path to arx-research.toml.")
@click.version_option(version=__version__, prog_name="arx-research")
@click.pass_context
def cli(ctx: click.Context, config: str | None) -> None:
    """ARX-RESEARCH — Autonomous Research Exploration and Invention Tool."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = config


@cli.command()
@click.pass_context
def init(ctx: click.Context) -> None:
    """Validate config, create research directory, and initialize database."""
    config = _get_config(ctx)
    research_dir = _get_research_dir(config)
    db_path = _get_db_path(config)
    research_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = Path(config.project.corpus_dir)
    if not corpus_dir.exists():
        console.print(f"[yellow]Warning:[/yellow] Corpus directory '{corpus_dir}' does not exist.")
    store = ResearchStore(db_path)
    store.close()
    console.print(f"[green]✓[/green] Project [bold]{config.project.name}[/bold] initialized")
    console.print(f"  Research dir: {research_dir}")
    console.print(f"  Database: {db_path}")
    console.print(f"  Mode: {config.research.mode}")


@cli.command()
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
@click.pass_context
def reset(ctx: click.Context, yes: bool) -> None:
    """Delete research state (findings, database, reports)."""
    config = _get_config(ctx)
    research_dir = _get_research_dir(config)
    if not research_dir.exists():
        console.print("[yellow]Nothing to reset.[/yellow]")
        return
    if not yes:
        click.confirm(f"Delete all research state in '{research_dir}'?", abort=True)
    shutil.rmtree(research_dir)
    console.print(f"[green]✓[/green] Deleted {research_dir}")


@cli.command()
@click.option("--max-cycles", type=int, default=None, help="Stop after N cycles.")
@click.option("--single", is_flag=True, help="Run one cycle then stop.")
@click.option("--focus", type=str, default=None, help="Constrain exploration to a topic.")
@click.option("--mode", type=click.Choice(["analyze", "invent"]), default=None)
@click.pass_context
def run(ctx: click.Context, max_cycles: int | None, single: bool, focus: str | None, mode: str | None) -> None:
    """Start the research loop."""
    config = _get_config(ctx)
    research_dir = _get_research_dir(config)
    db_path = _get_db_path(config)
    if not db_path.exists():
        research_dir.mkdir(parents=True, exist_ok=True)
        s = ResearchStore(db_path)
        s.close()
    agent_backend, judge_backend = _create_backends(config)
    from arx_research.oracle import Oracle
    oracle = Oracle(config, agent_backend, judge_backend)
    asyncio.run(oracle.run(max_cycles=max_cycles, single=single, focus=focus))


@cli.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Print cycle count, best findings, and score distribution."""
    config = _get_config(ctx)
    store = _get_store(config)
    if store is None:
        return
    counts = store.count_by_status()
    total = sum(counts.values())
    best = store.get_best_findings(limit=3)
    console.print(f"\n[bold]{config.project.name}[/bold] — {config.research.mode} mode")
    console.print(f"  Total findings: {total} (kept={counts.get('keep', 0)} parked={counts.get('park', 0)} discarded={counts.get('discard', 0)})")
    if best:
        console.print("\n  [bold]Top findings:[/bold]")
        for f in best:
            console.print(f"    [{f.finding_id}] {f.composite_score:.2f} | {f.claim_text[:70]}")
    store.close()


@cli.command()
@click.option("--all", "show_all", is_flag=True, help="Show all findings.")
@click.pass_context
def findings(ctx: click.Context, show_all: bool) -> None:
    """Print top findings by composite score."""
    config = _get_config(ctx)
    store = _get_store(config)
    if store is None:
        return
    limit = 1000 if show_all else 20
    results = store.get_best_findings(limit=limit)
    if not results:
        console.print("[yellow]No confirmed findings yet.[/yellow]")
        store.close()
        return
    table = Table(title="Research Findings (KEEP)")
    table.add_column("ID", style="cyan", width=8)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Agent", width=12)
    table.add_column("Category", width=12)
    table.add_column("Claim", max_width=60)
    for f in results:
        table.add_row(f.finding_id, f"{f.composite_score:.2f}" if f.composite_score else "—", f.agent_role, f.category, f.claim_text[:60])
    console.print(table)
    store.close()


@cli.command()
@click.argument("finding_id")
@click.pass_context
def show(ctx: click.Context, finding_id: str) -> None:
    """Show full details of one finding with provenance."""
    config = _get_config(ctx)
    store = _get_store(config)
    if store is None:
        return
    f = store.get_finding(finding_id)
    if f is None:
        console.print(f"[red]Finding '{finding_id}' not found.[/red]")
        store.close()
        return
    console.print(f"\n[bold cyan]{f.finding_id}[/bold cyan] — {f.status.upper()}")
    console.print(f"  Agent: {f.agent_role} | Category: {f.category} | Cycle: {f.cycle_id}")
    console.print(f"\n  [bold]Claim:[/bold] {f.claim_text}")
    console.print(f"\n  [bold]Reasoning:[/bold] {f.reasoning}")
    console.print(f"\n  [bold]Evidence nodes:[/bold] {f.evidence_chain}")
    if f.composite_score is not None:
        console.print(f"\n  [bold]Scores:[/bold] composite={f.composite_score:.2f}")
    console.print(f"  Provenance: {f.provenance_check} | Hallucination: {f.hallucination_flag}")
    if f.judge_reasoning:
        console.print(f"\n  [bold]Judge:[/bold] {f.judge_reasoning}")
    console.print(f"  Created: {f.created_at}")
    store.close()


@cli.command(name="dead-ends")
@click.pass_context
def dead_ends(ctx: click.Context) -> None:
    """Print discarded findings."""
    config = _get_config(ctx)
    store = _get_store(config)
    if store is None:
        return
    results = store.get_dead_ends(limit=20)
    if not results:
        console.print("[yellow]No dead ends recorded.[/yellow]")
        store.close()
        return
    table = Table(title="Dead Ends")
    table.add_column("Finding", style="cyan", width=8)
    table.add_column("Agent", width=12)
    table.add_column("Reason", max_width=40)
    table.add_column("Claim", max_width=50)
    for d in results:
        table.add_row(d["finding_id"], d["agent_role"], d["reason"][:40], d.get("claim_text", "")[:50])
    console.print(table)
    store.close()


@cli.command()
@click.pass_context
def lessons(ctx: click.Context) -> None:
    """Print learned lessons from failed cycles."""
    config = _get_config(ctx)
    store = _get_store(config)
    if store is None:
        return
    results = store.get_lessons(limit=20)
    if not results:
        console.print("[yellow]No lessons recorded yet.[/yellow]")
        store.close()
        return
    console.print("\n[bold]Lessons Learned[/bold]\n")
    for le in results:
        console.print(f"  [{le.agent_role or 'general'}] {le.lesson_text}")
        if le.trigger_pattern:
            console.print(f"    Trigger: {le.trigger_pattern}")
    store.close()


@cli.command()
@click.option("--format", "fmt", type=click.Choice(["md", "html"]), default="md")
@click.option("--diff", "show_diff", is_flag=True)
@click.pass_context
def report(ctx: click.Context, fmt: str, show_diff: bool) -> None:
    """Generate research report."""
    config = _get_config(ctx)
    store = _get_store(config)
    if store is None:
        return
    research_dir = _get_research_dir(config)
    graph = None
    graph_path = research_dir / "graph.json"
    if graph_path.exists():
        from arx_research.graph.builder import load_graph
        graph = load_graph(graph_path)

    if show_diff:
        from arx_research.output.diff_report import generate_diff_report
        prev_path = research_dir / "findings.json"
        content = generate_diff_report(store, config, previous_report_path=prev_path)
        out = research_dir / "diff_report.md"
        out.write_text(content)
        console.print(f"[green]✓[/green] Diff report written to {out}")
    elif fmt == "html":
        from arx_research.output.html_report import generate_html_report
        content = generate_html_report(store, config, graph=graph)
        out = research_dir / "report.html"
        out.write_text(content)
        console.print(f"[green]✓[/green] HTML report written to {out}")
    else:
        if config.research.mode == "invent":
            from arx_research.output.paper_scaffold import generate_paper_scaffold
            content = generate_paper_scaffold(store, config, graph=graph)
            out = research_dir / "PAPER_SCAFFOLD.md"
        else:
            from arx_research.output.report import generate_analyze_report
            content = generate_analyze_report(store, config, graph=graph)
            out = research_dir / "RESEARCH_REPORT.md"
        out.write_text(content)
        console.print(f"[green]✓[/green] Report written to {out}")

    # Save snapshot for future diffs
    from arx_research.output.diff_report import save_findings_snapshot
    save_findings_snapshot(store, research_dir / "findings.json")
    store.close()


@cli.command()
@click.argument("source")
@click.option("--author", type=str, default=None)
@click.pass_context
def add(ctx: click.Context, source: str, author: str | None) -> None:
    """Add a paper/doc/video to the corpus."""
    console.print("[yellow]Not yet implemented.[/yellow]")


@cli.command()
@click.pass_context
def corpus(ctx: click.Context) -> None:
    """List all files in the corpus."""
    console.print("[yellow]Not yet implemented.[/yellow]")


@cli.command()
@click.pass_context
def communities(ctx: click.Context) -> None:
    """Print Leiden communities with member counts."""
    console.print("[yellow]Not yet implemented.[/yellow]")


@cli.command()
@click.option("--format", "fmt", type=click.Choice(["json"]), default="json")
@click.pass_context
def export(ctx: click.Context, fmt: str) -> None:
    """Export findings in machine-readable format."""
    config = _get_config(ctx)
    store = _get_store(config)
    if store is None:
        return
    research_dir = _get_research_dir(config)
    from arx_research.output.diff_report import save_findings_snapshot
    out = research_dir / "findings.json"
    save_findings_snapshot(store, out)
    console.print(f"[green]✓[/green] Exported to {out}")
    store.close()
