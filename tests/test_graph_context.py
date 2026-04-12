"""Tests for arx_research.graph.context — subgraph extraction for agents."""

from __future__ import annotations

import networkx as nx
import pytest

from arx_research.graph.context import (
    extract_god_nodes,
    extract_community_summary,
    extract_subgraph_for_agent,
    get_community_ids,
    _estimate_tokens,
    _CHAR_BUDGET,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_graph() -> nx.DiGraph:
    """Build a small graph with known structure for testing."""
    g = nx.DiGraph()

    # Community 0: attention concepts
    g.add_node("n1", label="Attention", type="concept", community=0, degree=0, content="Attention mechanism", source_file="paper1.md")
    g.add_node("n2", label="Self-attention", type="method", community=0, degree=0, content="Self-attention layer", source_file="paper1.md")
    g.add_node("n3", label="Multi-head", type="method", community=0, degree=0, content="Multi-head attention", source_file="paper1.md")

    # Community 1: graph concepts
    g.add_node("n4", label="Knowledge Graph", type="concept", community=1, degree=0, content="Knowledge graph construction", source_file="paper2.md")
    g.add_node("n5", label="Leiden", type="method", community=1, degree=0, content="Leiden community detection", source_file="paper2.md")
    g.add_node("n6", label="Community Detection", type="concept", community=1, degree=0, content="Community detection algorithms", source_file="paper2.md")

    # Community 2: isolated node
    g.add_node("n7", label="Embedding", type="concept", community=2, degree=0, content="Vector embeddings", source_file="paper3.md")

    # Edges
    g.add_edge("n1", "n2", type="contains", tag="EXTRACTED")
    g.add_edge("n1", "n3", type="contains", tag="EXTRACTED")
    g.add_edge("n2", "n3", type="extends", tag="EXTRACTED")
    g.add_edge("n4", "n5", type="contains", tag="EXTRACTED")
    g.add_edge("n4", "n6", type="contains", tag="EXTRACTED")
    g.add_edge("n5", "n6", type="supports", tag="EXTRACTED")
    g.add_edge("n1", "n4", type="supports", tag="INFERRED")  # cross-community

    # Contradicting edge for critic test
    g.add_edge("n3", "n5", type="contradicts", tag="INFERRED")

    # Update degrees
    for nid in g.nodes:
        g.nodes[nid]["degree"] = g.degree(nid)

    return g


# ---------------------------------------------------------------------------
# God Nodes
# ---------------------------------------------------------------------------

class TestGodNodes:
    def test_extract_top_5(self, sample_graph: nx.DiGraph) -> None:
        gods = extract_god_nodes(sample_graph, top_n=5)
        assert len(gods) <= 5
        assert all("id" in g for g in gods)
        assert all("degree" in g for g in gods)
        # Should be sorted by degree descending
        degrees = [g["degree"] for g in gods]
        assert degrees == sorted(degrees, reverse=True)

    def test_highest_degree_node_is_first(self, sample_graph: nx.DiGraph) -> None:
        gods = extract_god_nodes(sample_graph, top_n=3)
        # n1 (Attention) has the most edges: n2, n3, n4
        assert gods[0]["id"] in ("n1", "n4")  # both have high degree

    def test_empty_graph(self) -> None:
        g = nx.DiGraph()
        gods = extract_god_nodes(g, top_n=5)
        assert gods == []

    def test_top_n_larger_than_graph(self, sample_graph: nx.DiGraph) -> None:
        gods = extract_god_nodes(sample_graph, top_n=100)
        assert len(gods) == sample_graph.number_of_nodes()

    def test_god_node_fields(self, sample_graph: nx.DiGraph) -> None:
        gods = extract_god_nodes(sample_graph, top_n=1)
        g = gods[0]
        assert "id" in g
        assert "label" in g
        assert "type" in g
        assert "degree" in g
        assert "community" in g


# ---------------------------------------------------------------------------
# Community Summaries
# ---------------------------------------------------------------------------

class TestCommunitySummary:
    def test_existing_community(self, sample_graph: nx.DiGraph) -> None:
        summary = extract_community_summary(sample_graph, 0)
        assert summary["community_id"] == 0
        assert summary["member_count"] == 3  # n1, n2, n3
        assert len(summary["top_nodes"]) <= 5

    def test_empty_community(self, sample_graph: nx.DiGraph) -> None:
        summary = extract_community_summary(sample_graph, 999)
        assert summary["member_count"] == 0
        assert "empty" in summary["summary"]

    def test_community_ids(self, sample_graph: nx.DiGraph) -> None:
        ids = get_community_ids(sample_graph)
        assert 0 in ids
        assert 1 in ids
        assert 2 in ids

    def test_summary_text_includes_labels(self, sample_graph: nx.DiGraph) -> None:
        summary = extract_community_summary(sample_graph, 0)
        # Should mention key concepts
        assert "Attention" in summary["summary"] or "Self-attention" in summary["summary"]


# ---------------------------------------------------------------------------
# Per-Agent Context Extraction
# ---------------------------------------------------------------------------

class TestAgentContext:
    def test_explorer_context(self, sample_graph: nx.DiGraph) -> None:
        ctx = extract_subgraph_for_agent(sample_graph, "explorer")
        assert "god_nodes" in ctx
        assert "community_a_summary" in ctx
        assert "community_b_summary" in ctx
        assert "recent_findings" in ctx
        assert "dead_ends" in ctx
        assert "lessons" in ctx

    def test_critic_context(self, sample_graph: nx.DiGraph) -> None:
        history = {
            "target_finding": {
                "finding_id": "f-0001",
                "claim_text": "Test claim",
                "evidence_chain": ["n1", "n2"],
                "composite_score": 0.85,
                "category": "connection",
                "reasoning": "Test reasoning",
            },
        }
        ctx = extract_subgraph_for_agent(sample_graph, "critic", history)
        assert "finding_block" in ctx
        assert "evidence_content_block" in ctx
        assert "f-0001" in ctx["finding_block"]
        # Evidence content should include actual node content
        assert "Attention" in ctx["evidence_content_block"]

    def test_critic_with_contradicting_edges(self, sample_graph: nx.DiGraph) -> None:
        """Critic should see contradicting edges from evidence nodes."""
        history = {
            "target_finding": {
                "finding_id": "f-0001",
                "claim_text": "Multi-head attention is related to Leiden",
                "evidence_chain": ["n3"],  # n3 has contradicts edge to n5
                "composite_score": 0.7,
                "category": "connection",
                "reasoning": "...",
            },
        }
        ctx = extract_subgraph_for_agent(sample_graph, "critic", history)
        assert "contradicts" in ctx["provenance_block"]

    def test_synthesizer_context(self, sample_graph: nx.DiGraph) -> None:
        history = {
            "keep_findings": [
                {"finding_id": "f-0001", "claim_text": "Finding A", "composite_score": 0.85, "category": "connection"},
                {"finding_id": "f-0002", "claim_text": "Finding B", "composite_score": 0.75, "category": "gap"},
            ],
        }
        ctx = extract_subgraph_for_agent(sample_graph, "synthesizer", history)
        assert "god_nodes" in ctx
        assert "recent_findings" in ctx
        assert len(ctx["recent_findings"]) == 2

    def test_contrarian_context(self, sample_graph: nx.DiGraph) -> None:
        history = {
            "best_finding": {
                "finding_id": "f-0001",
                "claim_text": "Strongest claim",
                "evidence_chain": ["n1"],
                "composite_score": 0.92,
                "category": "connection",
                "reasoning": "Strong evidence",
            },
        }
        ctx = extract_subgraph_for_agent(sample_graph, "contrarian", history)
        assert "strongest_finding_block" in ctx
        assert "f-0001" in ctx["strongest_finding_block"]
        assert "evidence_content_block" in ctx

    def test_scoper_context(self, sample_graph: nx.DiGraph) -> None:
        history = {
            "keep_findings": [
                {"finding_id": "f-0001", "claim_text": "A", "composite_score": 0.8},
            ],
            "park_findings": [
                {"finding_id": "f-0002", "claim_text": "B", "composite_score": 0.5},
            ],
        }
        ctx = extract_subgraph_for_agent(sample_graph, "scoper", history)
        assert "findings_history_block" in ctx
        assert "community_summary_block" in ctx
        assert "Community" in ctx["community_summary_block"]

    def test_unknown_role_defaults_to_explorer(self, sample_graph: nx.DiGraph) -> None:
        ctx = extract_subgraph_for_agent(sample_graph, "unknown_role")
        assert "god_nodes" in ctx
        assert "community_a_summary" in ctx


# ---------------------------------------------------------------------------
# Token Budget
# ---------------------------------------------------------------------------

class TestTokenBudget:
    def test_small_context_not_truncated(self, sample_graph: nx.DiGraph) -> None:
        ctx = extract_subgraph_for_agent(sample_graph, "explorer")
        total_chars = sum(
            len(str(v)) for v in ctx.values()
        )
        assert total_chars < _CHAR_BUDGET

    def test_large_context_truncated(self) -> None:
        """Ensure context with many findings gets truncated."""
        g = nx.DiGraph()
        g.add_node("n1", label="Test", type="concept", community=0, degree=1, content="A" * 100)

        # Create a huge history that would exceed budget
        big_findings = [
            {"finding_id": f"f-{i:04d}", "claim_text": f"Claim {i} " * 50, "composite_score": 0.8}
            for i in range(100)
        ]
        history = {
            "keep_findings": big_findings,
            "dead_ends": [{"finding_id": f"d-{i}", "reason": "bad " * 50, "claim_summary": "x" * 200} for i in range(50)],
            "lessons": [{"lesson_text": "lesson " * 100} for _ in range(50)],
        }

        ctx = extract_subgraph_for_agent(g, "explorer", history)
        # After truncation, lists should be trimmed
        assert len(ctx.get("lessons", [])) <= 3
        assert len(ctx.get("dead_ends", [])) <= 3

    def test_estimate_tokens(self) -> None:
        assert _estimate_tokens("abcd") == 1
        assert _estimate_tokens("a" * 400) == 100
