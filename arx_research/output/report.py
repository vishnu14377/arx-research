"""Analyze-mode report generator for arx-research.

Produces RESEARCH_REPORT.md with the structure from the V1 PRD:
executive summary, high-confidence findings, confirmed, speculative,
gaps, contradictions, dead ends, topology, next steps, provenance index.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from arx_research.db.store import ResearchStore

logger = logging.getLogger(__name__)


def generate_analyze_report(
    store: ResearchStore,
    config: Any,
    graph: Any = None,
) -> str:
    """Generate RESEARCH_REPORT.md content.

    Parameters
    ----------
    store : Research store with findings.
    config : AppConfig.
    graph : Optional knowledge graph for topology section.

    Returns
    -------
    Markdown string of the full report.
    """
    counts = store.count_by_status()
    kept = counts.get("keep", 0)
    parked = counts.get("park", 0)
    discarded = counts.get("discard", 0)
    total = sum(counts.values())

    best_findings = store.get_best_findings(limit=100)
    all_parked = store.get_recent(limit=50, status="park")
    dead_ends = store.get_dead_ends(limit=50)
    lessons = store.get_lessons(limit=20)

    # Tier findings
    high_conf = [f for f in best_findings if f.composite_score and f.composite_score >= 0.85]
    confirmed = [f for f in best_findings if f.composite_score and 0.70 <= f.composite_score < 0.85]
    speculative = [f for f in all_parked if f.composite_score and f.composite_score >= 0.55]

    # Categorize
    gaps = [f for f in best_findings if f.category == "gap"]
    contradictions = [f for f in best_findings if f.category == "contradiction"]

    best_score = max((f.composite_score for f in best_findings if f.composite_score), default=0)
    best_id = next((f.finding_id for f in best_findings if f.composite_score == best_score), "—")

    # Graph topology
    node_count = graph.number_of_nodes() if graph else 0
    edge_count = graph.number_of_edges() if graph else 0

    lines = []
    lines.append(f"# Research Report: {config.project.name}\n")
    lines.append(f"**Corpus:** {config.project.corpus_dir}")
    lines.append(f"**Cycles:** {total} (kept: {kept}, parked: {parked}, discarded: {discarded})")
    lines.append(f"**Top composite score:** {best_score:.2f} [{best_id}]")
    lines.append(f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("")

    # Executive summary
    lines.append("## Executive Summary\n")
    if high_conf:
        lines.append(
            f"This analysis produced {len(high_conf)} high-confidence finding(s) "
            f"and {len(confirmed)} confirmed finding(s) across {total} research cycles. "
        )
        lines.append(
            f"The strongest finding [{high_conf[0].finding_id}] scored {high_conf[0].composite_score:.2f}: "
            f"\"{high_conf[0].claim_text[:150]}...\"\n"
        )
    elif confirmed:
        lines.append(
            f"This analysis produced {len(confirmed)} confirmed finding(s) but no "
            f"high-confidence results. The best score was {best_score:.2f}.\n"
        )
    else:
        lines.append("No confirmed findings were produced in this run.\n")

    # High-confidence
    lines.append("## High-Confidence Findings (score ≥ 0.85)\n")
    if high_conf:
        for f in high_conf:
            lines.append(_format_finding_entry(f))
    else:
        lines.append("_None in this run._\n")

    # Confirmed
    lines.append("## Confirmed Findings (score 0.70–0.84)\n")
    if confirmed:
        for f in confirmed:
            lines.append(_format_finding_entry(f))
    else:
        lines.append("_None in this run._\n")

    # Speculative
    lines.append("## Speculative but Promising (parked, score ≥ 0.55)\n")
    if speculative:
        for f in speculative:
            lines.append(_format_finding_entry(f, parked=True))
    else:
        lines.append("_None in this run._\n")

    # Gaps
    lines.append("## Gaps Identified\n")
    if gaps:
        for f in gaps:
            lines.append(f"- **[{f.finding_id}]** {f.claim_text[:200]}")
        lines.append("")
    else:
        lines.append("_No gaps identified._\n")

    # Contradictions
    lines.append("## Contradictions Found\n")
    if contradictions:
        for f in contradictions:
            related = f", related to {f.related_findings}" if f.related_findings else ""
            lines.append(f"- **[{f.finding_id}]** {f.claim_text[:200]}{related}")
        lines.append("")
    else:
        lines.append("_No contradictions found._\n")

    # Dead ends
    lines.append("## Dead Ends (do not revisit)\n")
    if dead_ends:
        for d in dead_ends:
            lines.append(f"- **[{d['finding_id']}]** ({d['agent_role']}) {d.get('claim_text', d.get('claim_summary', ''))[:150]}")
            lines.append(f"  _Reason: {d['reason']}_")
        lines.append("")
    else:
        lines.append("_No dead ends._\n")

    # Topology
    lines.append("## Research Topology\n")
    lines.append(f"- Knowledge graph: {node_count} nodes, {edge_count} edges")
    if graph:
        communities = set()
        for _, attrs in graph.nodes(data=True):
            communities.add(attrs.get("community", 0))
        lines.append(f"- Communities detected: {len(communities)}")
        finding_nodes = [n for n, a in graph.nodes(data=True) if a.get("type") == "finding"]
        lines.append(f"- Finding nodes added to graph: {len(finding_nodes)}")
    lines.append("")

    # Next steps
    lines.append("## Suggested Next Steps\n")
    lines.append("1. Review high-confidence findings and validate against domain expertise.")
    lines.append("2. Investigate identified gaps for potential new research directions.")
    if contradictions:
        lines.append("3. Resolve contradictions by gathering additional evidence.")
    if speculative:
        lines.append(f"4. Re-evaluate {len(speculative)} parked finding(s) with additional context.")
    lines.append(f"5. Run additional cycles to improve coverage (current: {total} cycles).")
    lines.append("")

    # Provenance index
    lines.append("## Provenance Index\n")
    if best_findings:
        lines.append("| Finding | Score | Evidence Nodes | Category |")
        lines.append("|---------|-------|----------------|----------|")
        for f in best_findings:
            nodes = ", ".join(f.evidence_chain[:5])
            if len(f.evidence_chain) > 5:
                nodes += f" (+{len(f.evidence_chain) - 5} more)"
            lines.append(
                f"| {f.finding_id} | {f.composite_score:.2f} | {nodes} | {f.category} |"
            )
        lines.append("")
    else:
        lines.append("_No findings to index._\n")

    return "\n".join(lines)


def _format_finding_entry(f, parked: bool = False) -> str:
    """Format a single finding for the report."""
    flag = " ⚠️ _Lower confidence — parked_" if parked else ""
    lines = []
    lines.append(f"### [{f.finding_id}] (score: {f.composite_score:.2f}){flag}\n")
    lines.append(f"**Claim:** {f.claim_text}\n")
    if f.reasoning:
        lines.append(f"**Reasoning:** {f.reasoning}\n")
    lines.append(f"**Agent:** {f.agent_role} | **Category:** {f.category}")
    lines.append(f"**Evidence:** {', '.join(f.evidence_chain)}")
    if f.related_findings:
        lines.append(f"**Related:** {', '.join(f.related_findings)}")
    lines.append("")
    return "\n".join(lines)
