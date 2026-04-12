"""Deterministic provenance checker for arx-research.

This is NOT an LLM call. It is a dictionary lookup:
for each node_id in a finding's evidence_nodes, check whether
that node exists in graph.json. If it does, record its source_file
and content. If it doesn't, mark it invalid.

If zero valid nodes → provenance_pass = False.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx


@dataclass
class ProvenanceRecord:
    """A single provenance link: finding → graph node → source file."""
    node_id: str
    valid: bool
    source_file: str = ""
    content: str = ""
    node_type: str = ""


@dataclass
class ProvenanceResult:
    """Result of a provenance check on a finding's evidence chain."""
    valid_nodes: list[ProvenanceRecord] = field(default_factory=list)
    invalid_nodes: list[ProvenanceRecord] = field(default_factory=list)
    provenance_pass: bool = False

    @property
    def valid_count(self) -> int:
        return len(self.valid_nodes)

    @property
    def invalid_count(self) -> int:
        return len(self.invalid_nodes)

    @property
    def total_count(self) -> int:
        return self.valid_count + self.invalid_count


def check_provenance(
    evidence_nodes: list[str],
    graph: nx.DiGraph,
) -> ProvenanceResult:
    """Check provenance for a list of evidence node IDs.

    Parameters
    ----------
    evidence_nodes : List of graph node IDs claimed by the finding.
    graph : The knowledge graph to validate against.

    Returns
    -------
    ProvenanceResult with valid/invalid nodes and overall pass/fail.

    This is DETERMINISTIC. No LLM call. Just a dictionary lookup.
    """
    result = ProvenanceResult()

    if not evidence_nodes:
        # No evidence cited → automatic fail
        result.provenance_pass = False
        return result

    for node_id in evidence_nodes:
        if graph.has_node(node_id):
            attrs = graph.nodes[node_id]
            record = ProvenanceRecord(
                node_id=node_id,
                valid=True,
                source_file=attrs.get("source_file", ""),
                content=attrs.get("content", attrs.get("label", "")),
                node_type=attrs.get("type", ""),
            )
            result.valid_nodes.append(record)
        else:
            record = ProvenanceRecord(
                node_id=node_id,
                valid=False,
            )
            result.invalid_nodes.append(record)

    # Pass only if at least one valid node exists
    result.provenance_pass = len(result.valid_nodes) > 0

    return result
