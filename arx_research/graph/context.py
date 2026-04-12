"""Subgraph extraction for agent context injection.

Extracts focused context from the knowledge graph for each agent role.
Context must stay under ~3000 tokens. Functions estimate token count
as ~4 chars per token and truncate accordingly.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import networkx as nx

# Approximate token budget (3000 tokens ≈ 12000 chars)
_TOKEN_BUDGET = 3000
_CHARS_PER_TOKEN = 4
_CHAR_BUDGET = _TOKEN_BUDGET * _CHARS_PER_TOKEN


# ---------------------------------------------------------------------------
# God nodes
# ---------------------------------------------------------------------------

def extract_god_nodes(graph: nx.DiGraph, top_n: int = 5) -> list[dict[str, Any]]:
    """Return the top-N highest-degree nodes in the graph.

    These are the most connected concepts — structural hubs of the knowledge graph.
    """
    if graph.number_of_nodes() == 0:
        return []

    nodes_by_degree = sorted(
        graph.nodes(data=True),
        key=lambda x: graph.degree(x[0]),
        reverse=True,
    )

    result = []
    for nid, attrs in nodes_by_degree[:top_n]:
        result.append({
            "id": nid,
            "label": attrs.get("label", nid),
            "type": attrs.get("type", "concept"),
            "degree": graph.degree(nid),
            "community": attrs.get("community", 0),
        })

    return result


# ---------------------------------------------------------------------------
# Community summaries
# ---------------------------------------------------------------------------

def get_community_ids(graph: nx.DiGraph) -> list[int]:
    """Return sorted list of unique community IDs in the graph."""
    comms = set()
    for _, attrs in graph.nodes(data=True):
        comms.add(attrs.get("community", 0))
    return sorted(comms)


def extract_community_summary(
    graph: nx.DiGraph, community_id: int
) -> dict[str, Any]:
    """Summarize a single community: top nodes, member count, key edges."""
    members = [
        (nid, attrs)
        for nid, attrs in graph.nodes(data=True)
        if attrs.get("community") == community_id
    ]

    if not members:
        return {
            "community_id": community_id,
            "member_count": 0,
            "top_nodes": [],
            "summary": f"Community {community_id}: empty",
        }

    # Sort by degree within community
    members_sorted = sorted(
        members,
        key=lambda x: graph.degree(x[0]),
        reverse=True,
    )

    top_nodes = []
    for nid, attrs in members_sorted[:5]:
        top_nodes.append({
            "id": nid,
            "label": attrs.get("label", nid),
            "type": attrs.get("type", "concept"),
            "degree": graph.degree(nid),
        })

    # Build summary text
    labels = [attrs.get("label", nid) for nid, attrs in members_sorted[:5]]
    summary = (
        f"Community {community_id}: {len(members)} members. "
        f"Key concepts: {', '.join(labels)}"
    )

    return {
        "community_id": community_id,
        "member_count": len(members),
        "top_nodes": top_nodes,
        "summary": summary,
    }


def _get_nonadjacent_communities(
    graph: nx.DiGraph,
    community_ids: list[int],
    count: int = 2,
) -> list[int]:
    """Pick communities that don't share many inter-community edges.

    Heuristic: pick randomly from the full set. True non-adjacency check
    would require building a community-level graph; for now we use random
    selection which is sufficient for diverse exploration.
    """
    if len(community_ids) <= count:
        return community_ids

    return random.sample(community_ids, count)


# ---------------------------------------------------------------------------
# Per-agent context extraction
# ---------------------------------------------------------------------------

def extract_subgraph_for_agent(
    graph: nx.DiGraph,
    agent_role: str,
    exploration_history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the context dict for a specific agent role.

    Parameters
    ----------
    graph : The full knowledge graph.
    agent_role : One of explorer, critic, synthesizer, contrarian, scoper.
    exploration_history : Optional dict with keys like ``best_finding``,
        ``keep_findings``, ``dead_ends``, ``lessons``, ``target_finding``.

    Returns
    -------
    Context dict ready for BaseResearchAgent._build_prompt().
    """
    history = exploration_history or {}

    match agent_role:
        case "explorer":
            return _context_explorer(graph, history)
        case "critic":
            return _context_critic(graph, history)
        case "synthesizer":
            return _context_synthesizer(graph, history)
        case "contrarian":
            return _context_contrarian(graph, history)
        case "scoper":
            return _context_scoper(graph, history)
        case _:
            # Default: explorer-style context
            return _context_explorer(graph, history)


def _context_explorer(
    graph: nx.DiGraph, history: dict[str, Any]
) -> dict[str, Any]:
    """Explorer: god nodes + 2 random non-adjacent communities."""
    god_nodes = extract_god_nodes(graph, top_n=5)
    comm_ids = get_community_ids(graph)
    target_comms = _get_nonadjacent_communities(graph, comm_ids, count=2)

    comm_summaries = [extract_community_summary(graph, c) for c in target_comms]

    ctx: dict[str, Any] = {
        "god_nodes": god_nodes,
        "community_a_summary": comm_summaries[0]["summary"] if len(comm_summaries) > 0 else "N/A",
        "community_b_summary": comm_summaries[1]["summary"] if len(comm_summaries) > 1 else "N/A",
        "recent_findings": history.get("keep_findings", []),
        "dead_ends": history.get("dead_ends", []),
        "lessons": history.get("lessons", []),
    }
    return _truncate_context(ctx)


def _context_critic(
    graph: nx.DiGraph, history: dict[str, Any]
) -> dict[str, Any]:
    """Critic: target finding's evidence nodes + contradicting edges."""
    target = history.get("target_finding", {})
    evidence_nodes = target.get("evidence_chain", target.get("evidence_nodes", []))

    # Gather evidence content from graph
    evidence_content = []
    for nid in evidence_nodes:
        if graph.has_node(nid):
            attrs = graph.nodes[nid]
            evidence_content.append(
                f"[{nid}] ({attrs.get('type', '?')}) {attrs.get('content', attrs.get('label', ''))}"
            )

    # Find contradicting edges
    contradictions = []
    for nid in evidence_nodes:
        if not graph.has_node(nid):
            continue
        for _, target_node, edata in graph.edges(nid, data=True):
            if edata.get("type") == "contradicts":
                tattrs = graph.nodes.get(target_node, {})
                contradictions.append(
                    f"[{target_node}] contradicts [{nid}]: {tattrs.get('label', '')}"
                )

    # Build finding block
    finding_block = _format_finding_for_prompt(target)

    ctx: dict[str, Any] = {
        "finding_block": finding_block,
        "evidence_content_block": "\n".join(evidence_content) if evidence_content else "No evidence content available.",
        "provenance_block": "\n".join(contradictions) if contradictions else "No contradictions found in graph.",
        "lessons": history.get("lessons", []),
    }
    return _truncate_context(ctx)


def _context_synthesizer(
    graph: nx.DiGraph, history: dict[str, Any]
) -> dict[str, Any]:
    """Synthesizer: all KEEP findings + their evidence."""
    keep_findings = history.get("keep_findings", [])
    god_nodes = extract_god_nodes(graph, top_n=5)

    ctx: dict[str, Any] = {
        "god_nodes": god_nodes,
        "recent_findings": keep_findings,
        "dead_ends": history.get("dead_ends", []),
        "lessons": history.get("lessons", []),
    }
    return _truncate_context(ctx)


def _context_contrarian(
    graph: nx.DiGraph, history: dict[str, Any]
) -> dict[str, Any]:
    """Contrarian: strongest finding + full provenance chain."""
    best = history.get("best_finding", history.get("target_finding", {}))
    evidence_nodes = best.get("evidence_chain", best.get("evidence_nodes", []))

    evidence_content = []
    for nid in evidence_nodes:
        if graph.has_node(nid):
            attrs = graph.nodes[nid]
            evidence_content.append(
                f"[{nid}] ({attrs.get('type', '?')}) {attrs.get('content', attrs.get('label', ''))}"
            )

    ctx: dict[str, Any] = {
        "strongest_finding_block": _format_finding_for_prompt(best),
        "evidence_content_block": "\n".join(evidence_content) if evidence_content else "No evidence content.",
        "lessons": history.get("lessons", []),
    }
    return _truncate_context(ctx)


def _context_scoper(
    graph: nx.DiGraph, history: dict[str, Any]
) -> dict[str, Any]:
    """Scoper: all findings + community summary."""
    god_nodes = extract_god_nodes(graph, top_n=5)
    comm_ids = get_community_ids(graph)
    comm_summaries = [extract_community_summary(graph, c) for c in comm_ids]
    comm_text = "\n".join(s["summary"] for s in comm_summaries)

    all_findings = history.get("keep_findings", []) + history.get("park_findings", [])

    ctx: dict[str, Any] = {
        "god_nodes": god_nodes,
        "findings_history_block": _format_findings_list(all_findings),
        "community_summary_block": comm_text if comm_text else "No communities detected.",
        "dead_ends": history.get("dead_ends", []),
        "lessons": history.get("lessons", []),
    }
    return _truncate_context(ctx)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_finding_for_prompt(finding: dict[str, Any]) -> str:
    """Format a single finding dict for prompt injection."""
    fid = finding.get("finding_id", "?")
    claim = finding.get("claim_text", finding.get("claim", ""))
    score = finding.get("composite_score", "?")
    category = finding.get("category", "")
    evidence = finding.get("evidence_chain", finding.get("evidence_nodes", []))
    reasoning = finding.get("reasoning", "")

    return (
        f"Finding [{fid}] (score={score}, category={category})\n"
        f"Claim: {claim}\n"
        f"Evidence nodes: {evidence}\n"
        f"Reasoning: {reasoning}"
    )


def _format_findings_list(findings: list[dict[str, Any]]) -> str:
    """Format a list of findings for prompt injection."""
    if not findings:
        return "No findings yet."
    lines = []
    for f in findings:
        fid = f.get("finding_id", "?")
        claim = f.get("claim_text", f.get("claim", ""))
        score = f.get("composite_score", "?")
        lines.append(f"- [{fid}] (score={score}) {claim[:120]}")
    return "\n".join(lines)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return len(text) // _CHARS_PER_TOKEN


def _truncate_context(ctx: dict[str, Any]) -> dict[str, Any]:
    """Ensure total context stays under the token budget.

    Truncates string values from the end if total exceeds budget.
    Lists are truncated by removing tail items.
    """
    total_chars = 0
    for v in ctx.values():
        if isinstance(v, str):
            total_chars += len(v)
        elif isinstance(v, list):
            total_chars += sum(len(str(item)) for item in v)

    if total_chars <= _CHAR_BUDGET:
        return ctx

    # Truncate: prioritize keeping god_nodes and finding_block,
    # trim lessons and dead_ends first
    for trim_key in ("lessons", "dead_ends", "recent_findings"):
        if trim_key in ctx and isinstance(ctx[trim_key], list) and len(ctx[trim_key]) > 3:
            ctx[trim_key] = ctx[trim_key][:3]

    # If still over, truncate long string values
    for key, val in ctx.items():
        if isinstance(val, str) and len(val) > 2000:
            ctx[key] = val[:2000] + "\n... [truncated for token budget]"

    return ctx
