"""Integration tests for arx_research.oracle — the core orchestrator.

Mocks only the LLM backends. Tests real agent scheduling, provenance
checking, judge evaluation, decision logic, and state persistence.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from arx_research.config import load_config
from arx_research.db.store import ResearchStore
from arx_research.llm.backend import LLMBackend, LLMResponse
from arx_research.oracle import Oracle

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Mock backends
# ---------------------------------------------------------------------------

class MockAgentBackend(LLMBackend):
    """Returns pre-configured agent responses."""

    def __init__(self, responses: list[dict] | None = None) -> None:
        super().__init__(model="mock-agent", temperature=0.7)
        self._responses = responses or []
        self._call_count = 0

    async def complete(self, system: str, user: str, temperature: float | None = None) -> LLMResponse:
        idx = min(self._call_count, len(self._responses) - 1)
        content = json.dumps(self._responses[idx]) if self._responses else "{}"
        self._call_count += 1
        return LLMResponse(content=content, tokens_in=150, tokens_out=80, model="mock-agent")


class MockJudgeBackend(LLMBackend):
    """Returns pre-configured judge responses."""

    def __init__(self, responses: list[dict] | None = None) -> None:
        super().__init__(model="mock-judge", temperature=0.0)
        self._responses = responses or []
        self._call_count = 0

    async def complete(self, system: str, user: str, temperature: float | None = None) -> LLMResponse:
        idx = min(self._call_count, len(self._responses) - 1)
        content = json.dumps(self._responses[idx]) if self._responses else "{}"
        self._call_count += 1
        return LLMResponse(content=content, tokens_in=200, tokens_out=100, model="mock-judge")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_graph() -> nx.DiGraph:
    """Small graph for testing."""
    g = nx.DiGraph()
    g.add_node("n1", label="Attention", type="concept", community=0, degree=2, content="Attention mechanism", source_file="paper1.md")
    g.add_node("n2", label="Transformer", type="method", community=0, degree=1, content="Transformer architecture", source_file="paper1.md")
    g.add_node("n3", label="Graph", type="concept", community=1, degree=1, content="Knowledge graph", source_file="paper2.md")
    g.add_edge("n1", "n2", type="supports", tag="EXTRACTED")
    g.add_edge("n1", "n3", type="supports", tag="INFERRED")
    return g


def _good_agent_response(evidence=None) -> dict:
    return {
        "claim": "Attention mechanisms can enhance graph-based retrieval",
        "evidence_nodes": evidence or ["n1", "n2"],
        "reasoning": "Cross-community connection between attention and graph communities",
        "category": "connection",
        "related_findings": [],
    }


def _good_judge_response(score=0.85) -> dict:
    return {
        "novelty_score": 0.90,
        "evidence_score": 0.85,
        "significance_score": 0.80,
        "clarity_score": 0.75,
        "surprise_score": 0.85,
        "composite_score": score,
        "provenance_check": "pass",
        "hallucination_flag": False,
        "judge_reasoning": "Solid cross-community finding",
    }


def _low_judge_response() -> dict:
    return {
        "novelty_score": 0.10,
        "evidence_score": 0.20,
        "significance_score": 0.15,
        "clarity_score": 0.30,
        "surprise_score": 0.05,
        "composite_score": 0.15,
        "provenance_check": "pass",
        "hallucination_flag": False,
        "judge_reasoning": "Trivially obvious",
    }


def _hallucination_judge_response() -> dict:
    return {
        "novelty_score": 0.70,
        "evidence_score": 0.20,
        "significance_score": 0.60,
        "clarity_score": 0.50,
        "surprise_score": 0.40,
        "composite_score": 0.48,
        "provenance_check": "fail",
        "hallucination_flag": True,
        "judge_reasoning": "Evidence does not support claim",
    }


@pytest.fixture
def config():
    return load_config(FIXTURES / "sample_config.toml")


@pytest.fixture
def oracle_keep(config, tmp_path) -> Oracle:
    """Oracle wired for a KEEP cycle."""
    agent = MockAgentBackend([_good_agent_response()])
    judge = MockJudgeBackend([_good_judge_response()])
    store = ResearchStore(tmp_path / "findings.db")
    graph = _make_graph()
    return Oracle(config, agent, judge, store=store, graph=graph)


@pytest.fixture
def oracle_discard(config, tmp_path) -> Oracle:
    """Oracle wired for a DISCARD cycle."""
    agent = MockAgentBackend([_good_agent_response()])
    judge = MockJudgeBackend([_low_judge_response()])
    store = ResearchStore(tmp_path / "findings.db")
    graph = _make_graph()
    return Oracle(config, agent, judge, store=store, graph=graph)


@pytest.fixture
def oracle_hallucination(config, tmp_path) -> Oracle:
    """Oracle wired for hallucination detection."""
    agent = MockAgentBackend([_good_agent_response()])
    judge = MockJudgeBackend([_hallucination_judge_response()])
    store = ResearchStore(tmp_path / "findings.db")
    graph = _make_graph()
    return Oracle(config, agent, judge, store=store, graph=graph)


@pytest.fixture
def oracle_provenance_fail(config, tmp_path) -> Oracle:
    """Oracle where agent cites non-existent nodes."""
    agent = MockAgentBackend([_good_agent_response(evidence=["n999", "n888"])])
    judge = MockJudgeBackend([_good_judge_response()])
    store = ResearchStore(tmp_path / "findings.db")
    graph = _make_graph()
    return Oracle(config, agent, judge, store=store, graph=graph)


# ---------------------------------------------------------------------------
# Single cycle tests
# ---------------------------------------------------------------------------

class TestRunOneCycle:
    @pytest.mark.asyncio
    async def test_keep_cycle(self, oracle_keep: Oracle) -> None:
        result = await oracle_keep.run_one_cycle()
        assert result.status == "keep"
        assert result.composite_score > 0.7
        assert result.provenance_pass is True
        assert result.hallucination_flag is False
        assert result.finding_id == "f-0001"

    @pytest.mark.asyncio
    async def test_keep_stored_in_db(self, oracle_keep: Oracle) -> None:
        result = await oracle_keep.run_one_cycle()
        f = oracle_keep.store.get_finding(result.finding_id)
        assert f is not None
        assert f.status == "keep"
        assert f.composite_score is not None
        assert f.composite_score > 0.7

    @pytest.mark.asyncio
    async def test_keep_added_to_graph(self, oracle_keep: Oracle) -> None:
        result = await oracle_keep.run_one_cycle()
        assert oracle_keep._graph.has_node(result.finding_id)

    @pytest.mark.asyncio
    async def test_discard_cycle(self, oracle_discard: Oracle) -> None:
        result = await oracle_discard.run_one_cycle()
        assert result.status == "discard"
        assert result.composite_score < 0.4

    @pytest.mark.asyncio
    async def test_discard_in_dead_ends(self, oracle_discard: Oracle) -> None:
        result = await oracle_discard.run_one_cycle()
        dead = oracle_discard.store.get_dead_ends()
        assert len(dead) == 1
        assert dead[0]["finding_id"] == result.finding_id

    @pytest.mark.asyncio
    async def test_provenance_fail_auto_discard(self, oracle_provenance_fail: Oracle) -> None:
        result = await oracle_provenance_fail.run_one_cycle()
        assert result.status == "discard"
        assert result.provenance_pass is False

    @pytest.mark.asyncio
    async def test_hallucination_auto_discard(self, oracle_hallucination: Oracle) -> None:
        result = await oracle_hallucination.run_one_cycle()
        assert result.status == "discard"
        assert result.hallucination_flag is True


# ---------------------------------------------------------------------------
# Token tracking
# ---------------------------------------------------------------------------

class TestTokenTracking:
    @pytest.mark.asyncio
    async def test_tokens_accumulated(self, oracle_keep: Oracle) -> None:
        result = await oracle_keep.run_one_cycle()
        assert result.tokens_in > 0
        assert result.tokens_out > 0
        assert oracle_keep.total_tokens_in > 0
        assert oracle_keep.total_tokens_out > 0

    @pytest.mark.asyncio
    async def test_tokens_across_cycles(self, oracle_keep: Oracle) -> None:
        # Run with a fresh backend that has many responses
        oracle_keep._agent_backend = MockAgentBackend(
            [_good_agent_response() for _ in range(5)]
        )
        oracle_keep._judge_backend = MockJudgeBackend(
            [_good_judge_response() for _ in range(5)]
        )

        r1 = await oracle_keep.run_one_cycle()
        t1 = oracle_keep.total_tokens_in

        r2 = await oracle_keep.run_one_cycle()
        t2 = oracle_keep.total_tokens_in

        assert t2 > t1


# ---------------------------------------------------------------------------
# Agent scheduling
# ---------------------------------------------------------------------------

class TestAgentSchedule:
    @pytest.mark.asyncio
    async def test_schedule_rotation(self, config, tmp_path) -> None:
        """Verify agent roles rotate and synthesizer fires on 5th cycle."""
        responses = [_good_agent_response() for _ in range(10)]
        judge_responses = [_good_judge_response() for _ in range(10)]

        agent = MockAgentBackend(responses)
        judge = MockJudgeBackend(judge_responses)
        store = ResearchStore(tmp_path / "findings.db")
        graph = _make_graph()
        oracle = Oracle(config, agent, judge, store=store, graph=graph)

        roles = []
        for _ in range(10):
            result = await oracle.run_one_cycle()
            roles.append(result.agent_role)

        # Synthesizer should fire at cycle 5
        assert roles[4] == "synthesizer"
        # Scoper should fire at cycle 10
        assert roles[9] == "scoper"
        # Other cycles should rotate through base roles
        assert "explorer" in roles[:4]


# ---------------------------------------------------------------------------
# Multi-cycle run
# ---------------------------------------------------------------------------

class TestMultiCycleRun:
    @pytest.mark.asyncio
    async def test_run_3_cycles(self, config, tmp_path) -> None:
        responses = [_good_agent_response() for _ in range(3)]
        judge_responses = [_good_judge_response() for _ in range(3)]

        agent = MockAgentBackend(responses)
        judge = MockJudgeBackend(judge_responses)
        store = ResearchStore(tmp_path / "findings.db")
        graph = _make_graph()
        oracle = Oracle(config, agent, judge, store=store, graph=graph)

        results = await oracle.run(max_cycles=3)

        assert len(results) == 3
        assert oracle.cycle_count == 3

        # All should be in DB
        counts = store.count_by_status()
        assert sum(counts.values()) == 3

    @pytest.mark.asyncio
    async def test_single_mode(self, config, tmp_path) -> None:
        agent = MockAgentBackend([_good_agent_response()])
        judge = MockJudgeBackend([_good_judge_response()])
        store = ResearchStore(tmp_path / "findings.db")
        graph = _make_graph()
        oracle = Oracle(config, agent, judge, store=store, graph=graph)

        results = await oracle.run(single=True)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_mixed_outcomes(self, config, tmp_path) -> None:
        """Mix of keep, park, and discard outcomes."""
        agent_responses = [
            _good_agent_response(),
            _good_agent_response(),
            _good_agent_response(),
        ]
        judge_responses = [
            _good_judge_response(0.85),  # keep
            _good_judge_response(0.55),  # park (composite ~0.55 with our rubric)
            _low_judge_response(),       # discard
        ]
        # Need to fix: the judge response composite is recalculated, so let's
        # set scores that produce the desired composites via the rubric
        judge_responses[1] = {
            "novelty_score": 0.55,
            "evidence_score": 0.60,
            "significance_score": 0.50,
            "clarity_score": 0.65,
            "surprise_score": 0.45,
            "provenance_check": "pass",
            "hallucination_flag": False,
            "judge_reasoning": "Moderate quality",
        }

        agent = MockAgentBackend(agent_responses)
        judge = MockJudgeBackend(judge_responses)
        store = ResearchStore(tmp_path / "findings.db")
        graph = _make_graph()
        oracle = Oracle(config, agent, judge, store=store, graph=graph)

        results = await oracle.run(max_cycles=3)

        statuses = [r.status for r in results]
        assert "keep" in statuses
        assert "discard" in statuses


# ---------------------------------------------------------------------------
# Self-improvement lessons
# ---------------------------------------------------------------------------

class TestSelfImprovement:
    @pytest.mark.asyncio
    async def test_lesson_on_provenance_fail(self, oracle_provenance_fail: Oracle) -> None:
        await oracle_provenance_fail.run_one_cycle()
        lessons = oracle_provenance_fail.store.get_lessons()
        assert len(lessons) >= 1
        assert any("node" in le.lesson_text.lower() for le in lessons)
