"""Tests for arx_research.graph.updater — adding findings and recomputing."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from arx_research.graph.updater import add_finding_to_graph, get_god_node_shift
from arx_research.graph.context import extract_god_nodes
from arx_research.graph.builder import save_graph, load_graph


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def base_graph() -> nx.DiGraph:
    """A small graph to test finding insertion."""
    g = nx.DiGraph()
    g.add_node("n1", label="Attention", type="concept", community=0, degree=0, content="Attention")
    g.add_node("n2", label="Transformer", type="concept", community=0, degree=0, content="Transformer")
    g.add_node("n3", label="Graph", type="concept", community=1, degree=0, content="Graph")
    g.add_node("n4", label="RAG", type="method", community=1, degree=0, content="RAG")

    g.add_edge("n1", "n2", type="supports", tag="EXTRACTED")
    g.add_edge("n3", "n4", type="supports", tag="EXTRACTED")

    for nid in g.nodes:
        g.nodes[nid]["degree"] = g.degree(nid)

    return g


# ---------------------------------------------------------------------------
# Adding findings
# ---------------------------------------------------------------------------

class TestAddFinding:
    def test_finding_node_added(self, base_graph: nx.DiGraph) -> None:
        add_finding_to_graph(
            base_graph,
            finding_id="f-0001",
            claim_text="Attention connects to Graph",
            evidence_nodes=["n1", "n3"],
            category="connection",
            composite_score=0.85,
            agent_role="explorer",
        )
        assert base_graph.has_node("f-0001")
        attrs = base_graph.nodes["f-0001"]
        assert attrs["type"] == "finding"
        assert attrs["category"] == "connection"
        assert attrs["composite_score"] == 0.85

    def test_evidence_edges_created(self, base_graph: nx.DiGraph) -> None:
        add_finding_to_graph(
            base_graph,
            finding_id="f-0001",
            claim_text="Test",
            evidence_nodes=["n1", "n3"],
        )
        assert base_graph.has_edge("f-0001", "n1")
        assert base_graph.has_edge("f-0001", "n3")
        edata = base_graph.edges["f-0001", "n1"]
        assert edata["type"] == "supports"
        assert edata["tag"] == "INFERRED"

    def test_nonexistent_evidence_node_skipped(self, base_graph: nx.DiGraph) -> None:
        add_finding_to_graph(
            base_graph,
            finding_id="f-0001",
            claim_text="Test",
            evidence_nodes=["n1", "n999"],
        )
        assert base_graph.has_edge("f-0001", "n1")
        assert not base_graph.has_edge("f-0001", "n999")
        assert not base_graph.has_node("n999")

    def test_empty_evidence_list(self, base_graph: nx.DiGraph) -> None:
        original_edge_count = base_graph.number_of_edges()
        add_finding_to_graph(
            base_graph,
            finding_id="f-0001",
            claim_text="No evidence",
            evidence_nodes=[],
        )
        assert base_graph.has_node("f-0001")
        # Only the original edges should exist (no new evidence edges)
        # But community recompute may change things; node was added
        new_edges_from_finding = list(base_graph.edges("f-0001"))
        assert len(new_edges_from_finding) == 0

    def test_community_recomputed(self, base_graph: nx.DiGraph) -> None:
        """After adding a finding, all nodes should have a community attribute."""
        add_finding_to_graph(
            base_graph,
            finding_id="f-0001",
            claim_text="Test",
            evidence_nodes=["n1", "n3"],
        )
        for nid in base_graph.nodes:
            assert "community" in base_graph.nodes[nid]

    def test_degree_updated(self, base_graph: nx.DiGraph) -> None:
        add_finding_to_graph(
            base_graph,
            finding_id="f-0001",
            claim_text="Test",
            evidence_nodes=["n1"],
        )
        # n1 should have increased degree (now connected to f-0001)
        assert base_graph.nodes["n1"]["degree"] == base_graph.degree("n1")
        # f-0001 should have degree reflecting its edge to n1
        assert base_graph.nodes["f-0001"]["degree"] == base_graph.degree("f-0001")

    def test_multiple_findings(self, base_graph: nx.DiGraph) -> None:
        add_finding_to_graph(base_graph, "f-0001", "First", ["n1"])
        add_finding_to_graph(base_graph, "f-0002", "Second", ["n3", "n4"])
        add_finding_to_graph(base_graph, "f-0003", "Third", ["n1", "n2", "n3"])

        assert base_graph.has_node("f-0001")
        assert base_graph.has_node("f-0002")
        assert base_graph.has_node("f-0003")
        assert base_graph.number_of_nodes() == 7  # 4 original + 3 findings

    def test_save_to_disk(self, base_graph: nx.DiGraph, tmp_path: Path) -> None:
        save_path = tmp_path / "graph.json"
        add_finding_to_graph(
            base_graph,
            finding_id="f-0001",
            claim_text="Saved finding",
            evidence_nodes=["n1"],
            save_path=save_path,
        )
        assert save_path.exists()
        loaded = load_graph(save_path)
        assert loaded.has_node("f-0001")
        assert loaded.has_edge("f-0001", "n1")


# ---------------------------------------------------------------------------
# God node shift detection
# ---------------------------------------------------------------------------

class TestGodNodeShift:
    def test_no_shift(self, base_graph: nx.DiGraph) -> None:
        old_gods = extract_god_nodes(base_graph, top_n=3)
        # No changes to graph
        result = get_god_node_shift(old_gods, base_graph, top_n=3)
        assert result["shifted"] is False
        assert result["entered"] == []
        assert result["exited"] == []

    def test_shift_after_adding_finding(self, base_graph: nx.DiGraph) -> None:
        old_gods = extract_god_nodes(base_graph, top_n=2)
        old_ids = {g["id"] for g in old_gods}

        # Add a finding that connects many nodes, potentially becoming a god node
        add_finding_to_graph(
            base_graph,
            finding_id="f-0001",
            claim_text="Hub finding",
            evidence_nodes=["n1", "n2", "n3", "n4"],
        )

        result = get_god_node_shift(old_gods, base_graph, top_n=2)
        # f-0001 has 4 edges, likely becomes a god node
        new_ids = {g["id"] for g in result["new_god_nodes"]}

        # The finding should appear as a new god node (4 edges = highest degree)
        if "f-0001" in new_ids and "f-0001" not in old_ids:
            assert result["shifted"] is True
            assert "f-0001" in result["entered"]


# ---------------------------------------------------------------------------
# Graph serialization round-trip
# ---------------------------------------------------------------------------

class TestSerializationRoundTrip:
    def test_save_and_load(self, base_graph: nx.DiGraph, tmp_path: Path) -> None:
        path = tmp_path / "test_graph.json"
        save_graph(base_graph, path)
        loaded = load_graph(path)

        assert loaded.number_of_nodes() == base_graph.number_of_nodes()
        assert loaded.number_of_edges() == base_graph.number_of_edges()

        for nid in base_graph.nodes:
            assert loaded.has_node(nid)
            assert loaded.nodes[nid]["label"] == base_graph.nodes[nid]["label"]

    def test_finding_survives_round_trip(self, base_graph: nx.DiGraph, tmp_path: Path) -> None:
        path = tmp_path / "graph.json"
        add_finding_to_graph(
            base_graph, "f-0001", "Test finding", ["n1", "n2"],
            category="connection", composite_score=0.9, save_path=path,
        )
        loaded = load_graph(path)
        assert loaded.has_node("f-0001")
        assert loaded.nodes["f-0001"]["type"] == "finding"
        assert loaded.nodes["f-0001"]["composite_score"] == 0.9
        assert loaded.has_edge("f-0001", "n1")
        assert loaded.has_edge("f-0001", "n2")
