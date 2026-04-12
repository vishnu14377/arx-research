"""Tests for arx_research.agents — base agent and subclasses.

Mocks only the LLM backend. Tests real JSON parsing, retry logic,
token accumulation, prompt loading, and context formatting.
"""

from __future__ import annotations

import json
import pytest

from arx_research.llm.backend import LLMBackend, LLMResponse
from arx_research.agents.base import BaseResearchAgent, Finding
from arx_research.agents.explorer import ExplorerAgent
from arx_research.agents.critic import CriticAgent
from arx_research.agents.synthesizer import SynthesizerAgent
from arx_research.agents.contrarian import ContrarianAgent
from arx_research.agents.scoper import ScoperAgent


# ---------------------------------------------------------------------------
# Mock LLM backend
# ---------------------------------------------------------------------------

class MockLLMBackend(LLMBackend):
    """LLM backend that returns pre-configured responses."""

    def __init__(self, responses: list[str] | None = None) -> None:
        super().__init__(model="mock-model", temperature=0.5, max_tokens=1024)
        self._responses = responses or []
        self._call_count = 0

    async def complete(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        idx = min(self._call_count, len(self._responses) - 1)
        content = self._responses[idx] if self._responses else "{}"
        self._call_count += 1
        return LLMResponse(
            content=content,
            tokens_in=100,
            tokens_out=50,
            model="mock-model",
        )

    @property
    def call_count(self) -> int:
        return self._call_count


# ---------------------------------------------------------------------------
# Standard valid JSON response
# ---------------------------------------------------------------------------

VALID_FINDING_JSON = json.dumps({
    "claim": "GraphRAG community summaries outperform chunk retrieval",
    "evidence_nodes": ["node_1", "node_2"],
    "reasoning": "Community structure captures cross-document patterns",
    "category": "connection",
    "related_findings": ["f-0001"],
})

VALID_FINDING_FENCED = f"```json\n{VALID_FINDING_JSON}\n```"

VALID_FINDING_DOUBLE_FENCED = f"Here is my analysis:\n```json\n{VALID_FINDING_JSON}\n```\nDone."


# ---------------------------------------------------------------------------
# JSON Parsing Tests
# ---------------------------------------------------------------------------

class TestJSONParsing:
    def test_parse_raw_json(self) -> None:
        data = BaseResearchAgent._parse_json(VALID_FINDING_JSON)
        assert data["claim"] == "GraphRAG community summaries outperform chunk retrieval"
        assert data["evidence_nodes"] == ["node_1", "node_2"]

    def test_parse_fenced_json(self) -> None:
        data = BaseResearchAgent._parse_json(VALID_FINDING_FENCED)
        assert data["claim"] == "GraphRAG community summaries outperform chunk retrieval"

    def test_parse_bare_fence(self) -> None:
        bare = f"```\n{VALID_FINDING_JSON}\n```"
        data = BaseResearchAgent._parse_json(bare)
        assert data["category"] == "connection"

    def test_parse_with_surrounding_text(self) -> None:
        data = BaseResearchAgent._parse_json(VALID_FINDING_DOUBLE_FENCED)
        assert data["claim"] == "GraphRAG community summaries outperform chunk retrieval"

    def test_parse_with_whitespace(self) -> None:
        padded = f"\n\n  {VALID_FINDING_JSON}  \n\n"
        data = BaseResearchAgent._parse_json(padded)
        assert data["claim"] == "GraphRAG community summaries outperform chunk retrieval"

    def test_parse_invalid_json_raises(self) -> None:
        with pytest.raises(json.JSONDecodeError):
            BaseResearchAgent._parse_json("this is not json at all")

    def test_parse_empty_string_raises(self) -> None:
        with pytest.raises(json.JSONDecodeError):
            BaseResearchAgent._parse_json("")

    def test_parse_nested_fences(self) -> None:
        """Multiple code blocks — should extract the first one."""
        text = (
            "Some text\n"
            f"```json\n{VALID_FINDING_JSON}\n```\n"
            "More text\n"
            '```json\n{"claim": "other"}\n```'
        )
        data = BaseResearchAgent._parse_json(text)
        assert data["claim"] == "GraphRAG community summaries outperform chunk retrieval"


# ---------------------------------------------------------------------------
# Token Accumulation Tests
# ---------------------------------------------------------------------------

class TestTokenAccumulation:
    @pytest.mark.asyncio
    async def test_tokens_accumulate(self) -> None:
        backend = MockLLMBackend([VALID_FINDING_JSON])
        agent = ExplorerAgent(backend=backend, temperature=0.9)

        ctx = {
            "god_nodes": [],
            "community_a_summary": "Community A",
            "community_b_summary": "Community B",
            "recent_findings": [],
            "dead_ends": [],
            "lessons": [],
        }

        await agent.research(ctx)
        assert agent.cycle_tokens_in == 100
        assert agent.cycle_tokens_out == 50

    @pytest.mark.asyncio
    async def test_tokens_accumulate_on_retry(self) -> None:
        """Invalid JSON on first call, valid on second — tokens from both count."""
        backend = MockLLMBackend([
            "not valid json",
            VALID_FINDING_JSON,
        ])
        agent = ExplorerAgent(backend=backend, temperature=0.9)

        ctx = {
            "god_nodes": [],
            "community_a_summary": "",
            "community_b_summary": "",
            "recent_findings": [],
            "dead_ends": [],
            "lessons": [],
        }

        await agent.research(ctx)
        assert agent.cycle_tokens_in == 200  # 2 calls × 100
        assert agent.cycle_tokens_out == 100  # 2 calls × 50

    @pytest.mark.asyncio
    async def test_reset_cycle_tokens(self) -> None:
        backend = MockLLMBackend([VALID_FINDING_JSON])
        agent = ExplorerAgent(backend=backend, temperature=0.9)

        ctx = {
            "god_nodes": [],
            "community_a_summary": "",
            "community_b_summary": "",
            "recent_findings": [],
            "dead_ends": [],
            "lessons": [],
        }

        await agent.research(ctx)
        assert agent.cycle_tokens_in == 100
        agent.reset_cycle_tokens()
        assert agent.cycle_tokens_in == 0
        assert agent.cycle_tokens_out == 0


# ---------------------------------------------------------------------------
# Retry on Invalid JSON
# ---------------------------------------------------------------------------

class TestRetryOnInvalidJSON:
    @pytest.mark.asyncio
    async def test_retries_on_bad_json(self) -> None:
        """First two responses are bad, third is valid — should succeed."""
        backend = MockLLMBackend([
            "I'm thinking about this...",
            "Let me reconsider...",
            VALID_FINDING_JSON,
        ])
        agent = ExplorerAgent(backend=backend, temperature=0.9)

        ctx = {
            "god_nodes": [],
            "community_a_summary": "",
            "community_b_summary": "",
            "recent_findings": [],
            "dead_ends": [],
            "lessons": [],
        }

        finding = await agent.research(ctx)
        assert finding.claim == "GraphRAG community summaries outperform chunk retrieval"
        assert backend.call_count == 3

    @pytest.mark.asyncio
    async def test_raises_after_max_retries(self) -> None:
        """All 3 attempts return invalid JSON — should raise RuntimeError."""
        backend = MockLLMBackend([
            "not json 1",
            "not json 2",
            "not json 3",
        ])
        agent = ExplorerAgent(backend=backend, temperature=0.9)

        ctx = {
            "god_nodes": [],
            "community_a_summary": "",
            "community_b_summary": "",
            "recent_findings": [],
            "dead_ends": [],
            "lessons": [],
        }

        with pytest.raises(RuntimeError, match="failed to parse valid JSON"):
            await agent.research(ctx)


# ---------------------------------------------------------------------------
# Finding Conversion
# ---------------------------------------------------------------------------

class TestFindingConversion:
    @pytest.mark.asyncio
    async def test_finding_fields(self) -> None:
        backend = MockLLMBackend([VALID_FINDING_JSON])
        agent = ExplorerAgent(backend=backend, temperature=0.9)

        ctx = {
            "god_nodes": [],
            "community_a_summary": "",
            "community_b_summary": "",
            "recent_findings": [],
            "dead_ends": [],
            "lessons": [],
        }

        finding = await agent.research(ctx)
        assert isinstance(finding, Finding)
        assert finding.claim == "GraphRAG community summaries outperform chunk retrieval"
        assert finding.evidence_nodes == ["node_1", "node_2"]
        assert finding.reasoning == "Community structure captures cross-document patterns"
        assert finding.category == "connection"
        assert finding.related_findings == ["f-0001"]

    @pytest.mark.asyncio
    async def test_invention_fields(self) -> None:
        """Inventor agent response includes V2 fields."""
        invention_json = json.dumps({
            "claim": "Novel attention variant",
            "evidence_nodes": ["n1"],
            "reasoning": "Improves efficiency",
            "category": "algorithm",
            "mechanism": "Sparse attention pattern",
            "testable_prediction": "2x faster inference",
            "expected_result": "Latency < 50ms",
            "gap_targeted": "missing efficient attention",
        })
        backend = MockLLMBackend([invention_json])
        agent = ExplorerAgent(backend=backend, temperature=1.0)

        ctx = {
            "god_nodes": [],
            "community_a_summary": "",
            "community_b_summary": "",
            "recent_findings": [],
            "dead_ends": [],
            "lessons": [],
        }

        finding = await agent.research(ctx)
        assert finding.mechanism == "Sparse attention pattern"
        assert finding.testable_prediction == "2x faster inference"
        assert finding.expected_result == "Latency < 50ms"
        assert finding.gap_targeted == "missing efficient attention"

    def test_data_to_finding_missing_optional_fields(self) -> None:
        """Missing optional fields get defaults."""
        agent = ExplorerAgent(
            backend=MockLLMBackend(), temperature=0.9
        )
        data = {"claim": "test", "evidence_nodes": ["n1"], "reasoning": "r", "category": "gap"}
        finding = agent._data_to_finding(data)
        assert finding.related_findings == []
        assert finding.mechanism == ""
        assert finding.testable_prediction == ""


# ---------------------------------------------------------------------------
# Context Formatting
# ---------------------------------------------------------------------------

class TestContextFormatting:
    def test_format_god_nodes_empty(self) -> None:
        result = BaseResearchAgent._format_god_nodes([])
        assert result == "No god nodes available."

    def test_format_god_nodes(self) -> None:
        nodes = [
            {"id": "n1", "label": "Attention", "degree": 12, "type": "concept"},
            {"id": "n2", "label": "Transformer", "degree": 8, "type": "method"},
        ]
        result = BaseResearchAgent._format_god_nodes(nodes)
        assert "[n1] Attention" in result
        assert "degree=12" in result
        assert "[n2] Transformer" in result

    def test_format_findings_empty(self) -> None:
        result = BaseResearchAgent._format_findings([])
        assert result == "No findings yet."

    def test_format_findings(self) -> None:
        findings = [
            {"finding_id": "f-0001", "claim_text": "Test claim", "composite_score": 0.85, "category": "connection"},
        ]
        result = BaseResearchAgent._format_findings(findings)
        assert "[f-0001]" in result
        assert "score=0.85" in result

    def test_format_dead_ends_empty(self) -> None:
        result = BaseResearchAgent._format_dead_ends([])
        assert result == "No dead ends recorded."

    def test_format_dead_ends(self) -> None:
        dead = [
            {"finding_id": "f-0003", "reason": "Trivially obvious", "claim_summary": "Test"},
        ]
        result = BaseResearchAgent._format_dead_ends(dead)
        assert "DEAD END" in result
        assert "Trivially obvious" in result

    def test_format_lessons_empty(self) -> None:
        result = BaseResearchAgent._format_lessons([])
        assert result == "No lessons learned yet."

    def test_format_lessons(self) -> None:
        lessons = [{"lesson_text": "Do not cite nonexistent nodes"}]
        result = BaseResearchAgent._format_lessons(lessons)
        assert "Do not cite nonexistent nodes" in result


# ---------------------------------------------------------------------------
# Agent Subclass Prompt Loading
# ---------------------------------------------------------------------------

class TestSubclassPromptLoading:
    def test_explorer_has_prompt(self) -> None:
        agent = ExplorerAgent(backend=MockLLMBackend(), temperature=0.9)
        assert "Research Explorer" in agent._prompt_template

    def test_critic_has_prompt(self) -> None:
        agent = CriticAgent(backend=MockLLMBackend(), temperature=0.3)
        assert "Research Critic" in agent._prompt_template

    def test_synthesizer_has_prompt(self) -> None:
        agent = SynthesizerAgent(backend=MockLLMBackend(), temperature=0.5)
        assert "Research Synthesizer" in agent._prompt_template

    def test_contrarian_has_prompt(self) -> None:
        agent = ContrarianAgent(backend=MockLLMBackend(), temperature=0.7)
        assert "Research Contrarian" in agent._prompt_template

    def test_scoper_has_prompt(self) -> None:
        agent = ScoperAgent(backend=MockLLMBackend(), temperature=0.4)
        assert "Research Scoper" in agent._prompt_template

    def test_all_agents_have_role(self) -> None:
        assert ExplorerAgent.role == "explorer"
        assert CriticAgent.role == "critic"
        assert SynthesizerAgent.role == "synthesizer"
        assert ContrarianAgent.role == "contrarian"
        assert ScoperAgent.role == "scoper"


# ---------------------------------------------------------------------------
# Prompt Building
# ---------------------------------------------------------------------------

class TestPromptBuilding:
    def test_build_prompt_substitutes_context(self) -> None:
        agent = ExplorerAgent(backend=MockLLMBackend(), temperature=0.9)
        ctx = {
            "god_nodes": [{"id": "n1", "label": "Test", "degree": 5, "type": "concept"}],
            "community_a_summary": "Community about attention",
            "community_b_summary": "Community about graphs",
            "recent_findings": [],
            "dead_ends": [],
            "lessons": [],
        }
        prompt = agent._build_prompt(ctx)
        assert "[n1] Test" in prompt
        assert "Community about attention" in prompt
        assert "Community about graphs" in prompt
        assert "{god_nodes_block}" not in prompt
        assert "{community_a_summary}" not in prompt
