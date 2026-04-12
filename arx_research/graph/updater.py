"""Graph updater for arx-research.

Adds finding nodes to the knowledge graph after they are marked KEEP.
Recomputes communities and god nodes after each addition.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import networkx as nx

from arx_research.graph.builder import save_graph, _detect_communities
from arx_research.graph.context import extract_god_nodes

logger = logging.getLogger(__name__)


def add_finding_to_graph(
    graph: nx.DiGraph,
    finding_id: str,
    claim_text: str,
    evidence_nodes: list[str],
    category: str = "",
    composite_score: float | None = None,
    agent_role: str = "",
    save_path: str | Path | None = None,
) -> nx.DiGraph:
    """Add a research finding as a new node in the knowledge graph.

    Parameters
    ----------
    graph : The knowledge graph to update.
    finding_id : Unique finding ID (e.g. ``f-0012``).
    claim_text : The finding's claim text.
    evidence_nodes : List of graph node IDs that support this finding.
    category : Finding category (connection, gap, etc.).
    composite_score : Judge's composite score.
    agent_role : Which agent produced this finding.
    save_path : If provided, save updated graph to this path.

    Returns
    -------
    The updated graph (same object, mutated in place).
    """
    # Add the finding as a new node
    graph.add_node(
        finding_id,
        label=claim_text[:80],
        type="finding",
        content=claim_text,
        category=category,
        composite_score=composite_score,
        agent_role=agent_role,
        source_file="arx-research:generated",
        degree=0,
    )

    # Add edges from finding to its evidence nodes
    valid_edges = 0
    for node_id in evidence_nodes:
        if graph.has_node(node_id):
            graph.add_edge(
                finding_id, node_id,
                type="supports",
                tag="INFERRED",
            )
            valid_edges += 1
        else:
            logger.warning(
                "Finding %s references non-existent node %s — skipping edge",
                finding_id, node_id,
            )

    # Recompute communities
    _detect_communities(graph)

    # Update degree attribute for all nodes
    for nid in graph.nodes:
        graph.nodes[nid]["degree"] = graph.degree(nid)

    logger.info(
        "Added finding %s to graph: %d valid evidence edges",
        finding_id, valid_edges,
    )

    # Save if path provided
    if save_path:
        save_graph(graph, save_path)

    return graph


def get_god_node_shift(
    old_god_nodes: list[dict[str, Any]],
    new_graph: nx.DiGraph,
    top_n: int = 5,
) -> dict[str, Any]:
    """Detect whether god nodes have shifted after a graph update.

    Returns a dict with old vs new god nodes and whether a shift occurred.
    """
    new_god_nodes = extract_god_nodes(new_graph, top_n=top_n)

    old_ids = {n["id"] for n in old_god_nodes}
    new_ids = {n["id"] for n in new_god_nodes}

    entered = new_ids - old_ids
    exited = old_ids - new_ids

    return {
        "shifted": bool(entered or exited),
        "entered": list(entered),
        "exited": list(exited),
        "old_god_nodes": old_god_nodes,
        "new_god_nodes": new_god_nodes,
    }
