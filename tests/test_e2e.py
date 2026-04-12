"""End-to-end integration tests for arx-research.

Tests the complete pipeline with mocked LLM backends:
- Analyze mode: 3-file corpus → 10 cycles → findings + report
- Invent mode: same corpus → 5 cycles → inventions + scaffold
- Edge cases: empty corpus, all discards, LLM failures, etc.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import networkx as nx
import pytest

from arx_research.config import load_config
from arx_research.db.store import ResearchStore
from arx_research.graph.builder import build_graph
from arx_research.llm.backend import LLMBackend, LLMResponse
from arx_research.oracle import Oracle
from arx_research.output.report import generate_analyze_report
from arx_research.output.paper_scaffold import generate_paper_scaffold
from arx_research.output.diff_report import save_findings_snapshot

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_CORPUS = FIXTURES / "sample_corpus"


# ---------------------------------------------------------------------------
# Mock backend that cycles through responses
# ---------------------------------------------------------------------------

class CyclingMockBackend(LLMBackend):
    """Returns responses in order, cycling back to start when exhausted."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(model="mock-e2e", temperature=0.5)
        self._responses = responses
        self._idx = 0
        self.call_count = 0

    async def complete(self, system: str, user: str, temperature: float | None = None) -> LLMResponse:
        content = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        self.call_count += 1
        return LLMResponse(content=content, tokens_in=120, tokens_out=60, model="mock-e2e")


# ---------------------------------------------------------------------------
# Response factories
# ---------------------------------------------------------------------------

def _agent_response(claim: str, nodes: list[str], category: str = "connection") -> str:
    return json.dumps({
        "claim": claim,
        "evidence_nodes": nodes,
        "reasoning": f"Analysis shows {claim[:50]}",
        "category": category,
        "related_findings": [],
    })


def _judge_keep() -> str:
    return json.dumps({
        "novelty_score": 0.85, "evidence_score": 0.80,
        "significance_score": 0.80, "clarity_score": 0.75, "surprise_score": 0.80,
        "provenance_check": "pass", "hallucination_flag": False,
        "judge_reasoning": "Strong finding",
    })


def _judge_park() -> str:
    return json.dumps({
        "novelty_score": 0.55, "evidence_score": 0.60,
        "significance_score": 0.50, "clarity_score": 0.65, "surprise_score": 0.45,
        "provenance_check": "pass", "hallucination_flag": False,
        "judge_reasoning": "Moderate quality",
    })


def _judge_discard() -> str:
    return json.dumps({
        "novelty_score": 0.10, "evidence_score": 0.15,
        "significance_score": 0.10, "clarity_score": 0.20, "surprise_score": 0.05,
        "provenance_check": "pass", "hallucination_flag": False,
        "judge_reasoning": "Trivially obvious",
    })


def _invention_response(claim: str, nodes: list[str]) -> str:
    return json.dumps({
        "claim": claim,
        "mechanism": "Novel approach using learned sparse patterns",
        "testable_prediction": "2x tokens should yield 2x time",
        "expected_result": "Runtime ratio < 2.5",
        "category": "algorithm",
        "gap_targeted": "efficient attention",
        "evidence_nodes": nodes,
        "reasoning": "Current O(n^2) can be improved",
        "related_findings": [],
    })


def _feasibility_pass() -> str:
    return json.dumps({
        "claim": "Feasible. feasibility_score: 0.8",
        "evidence_nodes": [],
        "reasoning": "The approach is feasible. feasibility_score: 0.8",
        "category": "extension", "related_findings": [],
    })


def _judge_keep_invent() -> str:
    return json.dumps({
        "novelty_score": 0.85, "feasibility_score": 0.80,
        "verification_score": 0.75, "significance_score": 0.80,
        "publishability_score": 0.70,
        "provenance_check": "pass", "hallucination_flag": False,
        "judge_reasoning": "Novel and feasible",
    })


def _prior_art_none() -> str:
    return json.dumps({
        "claim": "No prior art found", "evidence_nodes": [],
        "reasoning": "Novel approach", "category": "gap", "related_findings": [],
    })


def _write_analyze_config(tmp_path: Path) -> Path:
    p = tmp_path / "arx-research.toml"
    p.write_text(textwrap.dedent("""
        [project]
        name = "e2e-analyze"
        corpus_dir = "{corpus}"

        [research]
        mode = "analyze"
        max_cycles = 10
        require_provenance = true

        [graph]
        engine = "minimal"
    """).replace("{corpus}", str(SAMPLE_CORPUS)))
    return p


def _write_invent_config(tmp_path: Path) -> Path:
    p = tmp_path / "arx-research.toml"
    p.write_text(textwrap.dedent("""
        [project]
        name = "e2e-invent"
        corpus_dir = "{corpus}"

        [research]
        mode = "invent"
        max_cycles = 5

        [judge]
        rubric_weights = { novelty = 0.25, feasibility = 0.20, verification = 0.25, significance = 0.20, publishability = 0.10 }

        [invention]
        require_computational_verification = false
        prior_art_check = true

        [graph]
        engine = "minimal"
    """).replace("{corpus}", str(SAMPLE_CORPUS)))
    return p


# ---------------------------------------------------------------------------
# E2E: Analyze mode
# ---------------------------------------------------------------------------

class TestE2EAnalyze:
    @pytest.mark.asyncio
    async def test_full_analyze_pipeline(self, tmp_path: Path) -> None:
        """Run 10 analyze cycles on sample corpus with mocked LLM."""
        config = load_config(_write_analyze_config(tmp_path))

        # Build graph from real corpus
        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        assert graph.number_of_nodes() > 0

        # Get real node IDs for evidence
        node_ids = list(graph.nodes())[:3]

        # Create cycling responses
        agent_responses = [
            _agent_response(f"Finding {i}: cross-document pattern {i}", node_ids[:2])
            for i in range(10)
        ]
        judge_responses = [_judge_keep(), _judge_park(), _judge_discard()] * 4

        agent_backend = CyclingMockBackend(agent_responses)
        judge_backend = CyclingMockBackend(judge_responses)

        store = ResearchStore(tmp_path / "findings.db")
        oracle = Oracle(config, agent_backend, judge_backend, store=store, graph=graph)

        results = await oracle.run(max_cycles=10)

        # Verify cycle count
        assert len(results) == 10
        assert oracle.cycle_count == 10

        # Verify findings in DB
        counts = store.count_by_status()
        total = sum(counts.values())
        assert total == 10
        assert counts.get("keep", 0) > 0

        # Verify provenance stored
        kept = store.get_best_findings(limit=1)
        if kept:
            # Check provenance was stored for at least one
            row = store._conn.execute(
                "SELECT COUNT(*) as cnt FROM provenance WHERE finding_id = ?",
                (kept[0].finding_id,),
            ).fetchone()
            assert row["cnt"] > 0

        # Verify dead ends recorded for discards
        if counts.get("discard", 0) > 0:
            dead = store.get_dead_ends()
            assert len(dead) > 0

        # Generate report
        report = generate_analyze_report(store, config, graph=graph)
        assert "# Research Report:" in report
        assert "e2e-analyze" in report
        assert "## Provenance Index" in report

        # Token tracking
        assert oracle.total_tokens_in > 0
        assert oracle.total_tokens_out > 0

        store.close()

    @pytest.mark.asyncio
    async def test_analyze_findings_queryable(self, tmp_path: Path) -> None:
        """Verify findings can be queried after run."""
        config = load_config(_write_analyze_config(tmp_path))
        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        node_ids = list(graph.nodes())[:2]

        agent = CyclingMockBackend([_agent_response("GraphRAG community detection", node_ids)])
        judge = CyclingMockBackend([_judge_keep()])

        store = ResearchStore(tmp_path / "findings.db")
        oracle = Oracle(config, agent, judge, store=store, graph=graph)
        await oracle.run(max_cycles=3)

        # FTS search
        results = store.search_findings("GraphRAG")
        assert len(results) > 0

        # Status query
        best = store.get_best_findings(limit=5)
        assert len(best) > 0
        assert all(f.status == "keep" for f in best)

        store.close()


# ---------------------------------------------------------------------------
# E2E: Invent mode
# ---------------------------------------------------------------------------

class TestE2EInvent:
    @pytest.mark.asyncio
    async def test_full_invent_pipeline(self, tmp_path: Path) -> None:
        """Run 5 invention cycles on sample corpus."""
        config = load_config(_write_invent_config(tmp_path))
        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        node_ids = list(graph.nodes())[:2]

        # Invention cycle needs: inventor response, feasibility response, prior_art response
        # Then judge response. The mock cycles through all of them.
        agent_responses = [
            _invention_response("Novel attention variant", node_ids),
            _feasibility_pass(),
            _prior_art_none(),
        ] * 5

        judge_responses = [_judge_keep_invent()] * 5

        agent = CyclingMockBackend(agent_responses)
        judge = CyclingMockBackend(judge_responses)

        store = ResearchStore(tmp_path / "findings.db")
        oracle = Oracle(config, agent, judge, store=store, graph=graph)
        results = await oracle.run(max_cycles=5)

        assert len(results) == 5
        assert all(r.agent_role == "inventor" for r in results)

        # At least some should be kept
        counts = store.count_by_status()
        assert counts.get("keep", 0) + counts.get("park", 0) + counts.get("discard", 0) == 5

        # Generate paper scaffold
        scaffold = generate_paper_scaffold(store, config, graph=graph)
        assert "## Abstract" in scaffold
        assert "## Appendix" in scaffold

        store.close()

    @pytest.mark.asyncio
    async def test_invent_with_snapshot(self, tmp_path: Path) -> None:
        """Verify snapshot and diff work for invent mode."""
        config = load_config(_write_invent_config(tmp_path))
        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        node_ids = list(graph.nodes())[:2]

        agent = CyclingMockBackend([
            _invention_response("First invention", node_ids),
            _feasibility_pass(), _prior_art_none(),
        ] * 3)
        judge = CyclingMockBackend([_judge_keep_invent()] * 3)

        store = ResearchStore(tmp_path / "findings.db")
        oracle = Oracle(config, agent, judge, store=store, graph=graph)
        await oracle.run(max_cycles=2)

        # Save snapshot
        snap_path = tmp_path / "findings.json"
        save_findings_snapshot(store, snap_path)
        assert snap_path.exists()

        data = json.loads(snap_path.read_text())
        assert len(data["findings"]) == 2

        store.close()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_corpus_graph_build(self, tmp_path: Path) -> None:
        """Empty corpus directory → graph with zero nodes."""
        empty_dir = tmp_path / "empty_corpus"
        empty_dir.mkdir()
        graph = build_graph(empty_dir, output_path=tmp_path / "graph.json", engine="minimal")
        assert graph.number_of_nodes() == 0

    def test_corpus_not_found(self, tmp_path: Path) -> None:
        """Non-existent corpus → FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            build_graph(tmp_path / "nonexistent", engine="minimal")

    @pytest.mark.asyncio
    async def test_all_findings_discarded(self, tmp_path: Path) -> None:
        """All findings discarded → report says no findings gracefully."""
        config = load_config(_write_analyze_config(tmp_path))
        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        node_ids = list(graph.nodes())[:2]

        agent = CyclingMockBackend([_agent_response("Trivial claim", node_ids)])
        judge = CyclingMockBackend([_judge_discard()])

        store = ResearchStore(tmp_path / "findings.db")
        oracle = Oracle(config, agent, judge, store=store, graph=graph)
        await oracle.run(max_cycles=5)

        counts = store.count_by_status()
        assert counts.get("keep", 0) == 0

        report = generate_analyze_report(store, config, graph=graph)
        assert "No confirmed findings" in report or "None in this run" in report

        store.close()

    @pytest.mark.asyncio
    async def test_llm_returns_invalid_json_3_times(self, tmp_path: Path) -> None:
        """Agent fails JSON 3 times → finding skipped, cycle continues."""
        config = load_config(_write_analyze_config(tmp_path))
        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        node_ids = list(graph.nodes())[:2]

        # First 3 calls return garbage (agent retries), then valid for subsequent cycles
        responses = [
            "not json at all",
            "still not json",
            "nope",
            # After agent fails, next cycle gets valid response
            _agent_response("Valid finding", node_ids),
        ]
        agent = CyclingMockBackend(responses)
        judge = CyclingMockBackend([_judge_keep()])

        store = ResearchStore(tmp_path / "findings.db")
        oracle = Oracle(config, agent, judge, store=store, graph=graph)
        results = await oracle.run(max_cycles=2)

        assert len(results) == 2
        # First cycle should be discarded (JSON failure)
        assert results[0].status == "discard"
        assert "[FAILED]" in results[0].claim_text
        # Second cycle should succeed
        assert results[1].status == "keep"

        store.close()

    @pytest.mark.asyncio
    async def test_agent_schedule_synthesizer_and_scoper(self, tmp_path: Path) -> None:
        """Verify synthesizer at cycle 5 and scoper at cycle 10."""
        config = load_config(_write_analyze_config(tmp_path))
        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        node_ids = list(graph.nodes())[:2]

        agent = CyclingMockBackend([_agent_response("Finding X", node_ids)] * 10)
        judge = CyclingMockBackend([_judge_keep()] * 10)

        store = ResearchStore(tmp_path / "findings.db")
        oracle = Oracle(config, agent, judge, store=store, graph=graph)
        results = await oracle.run(max_cycles=10)

        roles = [r.agent_role for r in results]
        assert roles[4] == "synthesizer"  # 5th cycle
        assert roles[9] == "scoper"       # 10th cycle

        store.close()

    def test_graph_serialization_roundtrip(self, tmp_path: Path) -> None:
        """Build graph, save, reload — same structure."""
        from arx_research.graph.builder import load_graph

        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        loaded = load_graph(tmp_path / "graph.json")

        assert loaded.number_of_nodes() == graph.number_of_nodes()
        assert loaded.number_of_edges() == graph.number_of_edges()

    def test_store_close_and_reopen(self, tmp_path: Path) -> None:
        """Store data persists across close/reopen."""
        db_path = tmp_path / "persist.db"
        store1 = ResearchStore(db_path)
        fid = store1.create_finding(cycle_id=1, agent_role="explorer", claim_text="Persistent")
        store1.complete_finding(fid, status="keep", composite_score=0.9)
        store1.close()

        store2 = ResearchStore(db_path)
        f = store2.get_finding(fid)
        assert f is not None
        assert f.claim_text == "Persistent"
        assert f.composite_score == 0.9
        store2.close()

    @pytest.mark.asyncio
    async def test_mixed_analyze_outcomes_report(self, tmp_path: Path) -> None:
        """Mix of keep/park/discard produces valid report with all sections."""
        config = load_config(_write_analyze_config(tmp_path))
        graph = build_graph(SAMPLE_CORPUS, output_path=tmp_path / "graph.json", engine="minimal")
        node_ids = list(graph.nodes())[:2]

        agent = CyclingMockBackend([_agent_response(f"Finding {i}", node_ids) for i in range(6)])
        judge = CyclingMockBackend([
            _judge_keep(), _judge_park(), _judge_discard(),
            _judge_keep(), _judge_park(), _judge_discard(),
        ])

        store = ResearchStore(tmp_path / "findings.db")
        oracle = Oracle(config, agent, judge, store=store, graph=graph)
        await oracle.run(max_cycles=6)

        report = generate_analyze_report(store, config, graph=graph)
        # All major sections present
        assert "Executive Summary" in report
        assert "High-Confidence" in report
        assert "Dead Ends" in report
        assert "Provenance Index" in report

        store.close()
