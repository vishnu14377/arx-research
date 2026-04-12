"""Tests for arx_research.judge.provenance — deterministic provenance checker."""

from __future__ import annotations

import networkx as nx
import pytest

from arx_research.judge.provenance import check_provenance, ProvenanceResult


@pytest.fixture
def graph() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_node("n1", label="Attention", type="concept", source_file="paper1.md", content="Attention mechanism")
    g.add_node("n2", label="Transformer", type="method", source_file="paper1.md", content="Transformer arch")
    g.add_node("n3", label="Graph", type="concept", source_file="paper2.md", content="Knowledge graph")
    return g


class TestProvenancePass:
    def test_all_valid_nodes(self, graph: nx.DiGraph) -> None:
        result = check_provenance(["n1", "n2"], graph)
        assert result.provenance_pass is True
        assert result.valid_count == 2
        assert result.invalid_count == 0

    def test_valid_node_has_source_file(self, graph: nx.DiGraph) -> None:
        result = check_provenance(["n1"], graph)
        assert result.valid_nodes[0].source_file == "paper1.md"
        assert result.valid_nodes[0].content == "Attention mechanism"
        assert result.valid_nodes[0].node_type == "concept"

    def test_single_valid_node(self, graph: nx.DiGraph) -> None:
        result = check_provenance(["n3"], graph)
        assert result.provenance_pass is True
        assert result.valid_count == 1

    def test_mixed_valid_invalid_still_passes(self, graph: nx.DiGraph) -> None:
        """At least one valid node → pass."""
        result = check_provenance(["n1", "n999"], graph)
        assert result.provenance_pass is True
        assert result.valid_count == 1
        assert result.invalid_count == 1


class TestProvenanceFail:
    def test_all_invalid_nodes(self, graph: nx.DiGraph) -> None:
        result = check_provenance(["n999", "n888"], graph)
        assert result.provenance_pass is False
        assert result.valid_count == 0
        assert result.invalid_count == 2

    def test_single_invalid_node(self, graph: nx.DiGraph) -> None:
        result = check_provenance(["nonexistent"], graph)
        assert result.provenance_pass is False
        assert result.invalid_nodes[0].node_id == "nonexistent"
        assert result.invalid_nodes[0].valid is False

    def test_empty_evidence_auto_fails(self, graph: nx.DiGraph) -> None:
        """No evidence cited → automatic fail."""
        result = check_provenance([], graph)
        assert result.provenance_pass is False
        assert result.valid_count == 0
        assert result.invalid_count == 0
        assert result.total_count == 0


class TestProvenanceResult:
    def test_total_count(self, graph: nx.DiGraph) -> None:
        result = check_provenance(["n1", "n2", "n999"], graph)
        assert result.total_count == 3
        assert result.valid_count == 2
        assert result.invalid_count == 1

    def test_empty_graph(self) -> None:
        g = nx.DiGraph()
        result = check_provenance(["n1"], g)
        assert result.provenance_pass is False
        assert result.invalid_count == 1
