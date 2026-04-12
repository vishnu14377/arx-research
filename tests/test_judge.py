"""Tests for arx_research.judge.evaluator — LLM-as-judge evaluation."""

from __future__ import annotations

import json
import pytest

from arx_research.llm.backend import LLMBackend, LLMResponse
from arx_research.judge.evaluator import JudgeEvaluator, EvaluationResult
from arx_research.judge.provenance import ProvenanceResult, ProvenanceRecord
from arx_research.judge.rubric import default_rubric


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------

class MockJudgeBackend(LLMBackend):
    """Mock backend that returns pre-configured judge responses."""

    def __init__(self, responses: list[str] | None = None) -> None:
        super().__init__(model="mock-judge", temperature=0.0, max_tokens=1024)
        self._responses = responses or []
        self._call_count = 0

    async def complete(self, system: str, user: str, temperature: float | None = None) -> LLMResponse:
        idx = min(self._call_count, len(self._responses) - 1)
        content = self._responses[idx] if self._responses else "{}"
        self._call_count += 1
        return LLMResponse(content=content, tokens_in=200, tokens_out=100, model="mock-judge")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _good_judge_response() -> str:
    return json.dumps({
        "novelty_score": 0.90,
        "evidence_score": 0.85,
        "significance_score": 0.80,
        "clarity_score": 0.75,
        "surprise_score": 0.85,
        "composite_score": 0.84,
        "provenance_check": "pass",
        "hallucination_flag": False,
        "judge_reasoning": "Strong finding with solid evidence",
    })


def _hallucination_judge_response() -> str:
    return json.dumps({
        "novelty_score": 0.70,
        "evidence_score": 0.20,
        "significance_score": 0.60,
        "clarity_score": 0.50,
        "surprise_score": 0.40,
        "composite_score": 0.48,
        "provenance_check": "fail",
        "hallucination_flag": True,
        "judge_reasoning": "Evidence nodes do not support the claim",
    })


def _low_score_response() -> str:
    return json.dumps({
        "novelty_score": 0.10,
        "evidence_score": 0.20,
        "significance_score": 0.15,
        "clarity_score": 0.30,
        "surprise_score": 0.05,
        "composite_score": 0.15,
        "provenance_check": "pass",
        "hallucination_flag": False,
        "judge_reasoning": "Trivially obvious finding",
    })


def _mid_score_response() -> str:
    return json.dumps({
        "novelty_score": 0.55,
        "evidence_score": 0.60,
        "significance_score": 0.50,
        "clarity_score": 0.65,
        "surprise_score": 0.45,
        "composite_score": 0.55,
        "provenance_check": "pass",
        "hallucination_flag": False,
        "judge_reasoning": "Some merit but not conclusive",
    })


def _make_provenance_pass() -> ProvenanceResult:
    return ProvenanceResult(
        valid_nodes=[
            ProvenanceRecord(node_id="n1", valid=True, source_file="paper1.md", content="Attention"),
            ProvenanceRecord(node_id="n2", valid=True, source_file="paper1.md", content="Transformer"),
        ],
        invalid_nodes=[],
        provenance_pass=True,
    )


def _make_provenance_fail() -> ProvenanceResult:
    return ProvenanceResult(
        valid_nodes=[],
        invalid_nodes=[
            ProvenanceRecord(node_id="n999", valid=False),
        ],
        provenance_pass=False,
    )


def _sample_finding() -> dict:
    return {
        "claim_text": "GraphRAG community summaries outperform chunk retrieval",
        "evidence_chain": ["n1", "n2"],
        "reasoning": "Community structure captures cross-document patterns",
        "category": "connection",
    }


# ---------------------------------------------------------------------------
# Score Parsing
# ---------------------------------------------------------------------------

class TestScoreParsing:
    @pytest.mark.asyncio
    async def test_parses_good_scores(self) -> None:
        backend = MockJudgeBackend([_good_judge_response()])
        rubric = default_rubric("analyze")
        judge = JudgeEvaluator(backend, rubric)

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())

        assert result.dimension_scores["novelty"] == 0.90
        assert result.dimension_scores["evidence"] == 0.85
        assert result.dimension_scores["significance"] == 0.80
        assert result.dimension_scores["clarity"] == 0.75
        assert result.dimension_scores["surprise"] == 0.85
        assert result.provenance_check == "pass"
        assert result.hallucination_flag is False

    @pytest.mark.asyncio
    async def test_composite_computed_from_weights(self) -> None:
        """Composite should be computed from our rubric, not just the judge's."""
        backend = MockJudgeBackend([_good_judge_response()])
        rubric = default_rubric("analyze")
        judge = JudgeEvaluator(backend, rubric)

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())

        expected = rubric.compute_composite(result.dimension_scores)
        assert abs(result.composite_score - expected) < 0.001

    @pytest.mark.asyncio
    async def test_token_tracking(self) -> None:
        backend = MockJudgeBackend([_good_judge_response()])
        judge = JudgeEvaluator(backend, default_rubric())

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        assert result.tokens_in == 200
        assert result.tokens_out == 100


# ---------------------------------------------------------------------------
# Auto-Discard on Hallucination
# ---------------------------------------------------------------------------

class TestHallucinationAutoDiscard:
    @pytest.mark.asyncio
    async def test_hallucination_flag_detected(self) -> None:
        backend = MockJudgeBackend([_hallucination_judge_response()])
        judge = JudgeEvaluator(backend, default_rubric())

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        assert result.hallucination_flag is True

    @pytest.mark.asyncio
    async def test_hallucination_auto_discard_decision(self) -> None:
        backend = MockJudgeBackend([_hallucination_judge_response()])
        judge = JudgeEvaluator(backend, default_rubric(), hallucination_auto_discard=True)

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        decision = judge.decide(result)
        assert decision == "discard"

    @pytest.mark.asyncio
    async def test_hallucination_no_auto_discard_if_disabled(self) -> None:
        backend = MockJudgeBackend([_hallucination_judge_response()])
        judge = JudgeEvaluator(backend, default_rubric(), hallucination_auto_discard=False)

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        # With auto_discard disabled, score determines decision
        decision = judge.decide(result)
        # Score will be low but not auto-discarded for hallucination
        assert decision in ("park", "discard")


# ---------------------------------------------------------------------------
# Auto-Zero Evidence on Provenance Failure
# ---------------------------------------------------------------------------

class TestProvenanceFailure:
    @pytest.mark.asyncio
    async def test_provenance_fail_zeros_evidence(self) -> None:
        """When provenance fails, evidence_score is forced to 0.0."""
        backend = MockJudgeBackend([_good_judge_response()])
        judge = JudgeEvaluator(backend, default_rubric(), provenance_required=True)

        result = await judge.evaluate(_sample_finding(), _make_provenance_fail())

        assert result.provenance_check == "fail"
        assert result.dimension_scores.get("evidence", 0) == 0.0

    @pytest.mark.asyncio
    async def test_provenance_fail_lowers_composite(self) -> None:
        """Zeroing evidence should lower the composite."""
        backend_pass = MockJudgeBackend([_good_judge_response()])
        backend_fail = MockJudgeBackend([_good_judge_response()])
        rubric = default_rubric()

        judge_pass = JudgeEvaluator(backend_pass, rubric)
        judge_fail = JudgeEvaluator(backend_fail, rubric)

        result_pass = await judge_pass.evaluate(_sample_finding(), _make_provenance_pass())
        result_fail = await judge_fail.evaluate(_sample_finding(), _make_provenance_fail())

        assert result_fail.composite_score < result_pass.composite_score

    @pytest.mark.asyncio
    async def test_provenance_not_required_keeps_evidence(self) -> None:
        """When provenance_required=False, evidence score is not zeroed."""
        backend = MockJudgeBackend([_good_judge_response()])
        judge = JudgeEvaluator(backend, default_rubric(), provenance_required=False)

        result = await judge.evaluate(_sample_finding(), _make_provenance_fail())
        assert result.dimension_scores["evidence"] == 0.85  # kept from judge response


# ---------------------------------------------------------------------------
# Decision Logic
# ---------------------------------------------------------------------------

class TestDecisionLogic:
    @pytest.mark.asyncio
    async def test_keep_decision(self) -> None:
        backend = MockJudgeBackend([_good_judge_response()])
        judge = JudgeEvaluator(backend, default_rubric())

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        assert judge.decide(result) == "keep"

    @pytest.mark.asyncio
    async def test_discard_decision(self) -> None:
        backend = MockJudgeBackend([_low_score_response()])
        judge = JudgeEvaluator(backend, default_rubric())

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        assert judge.decide(result) == "discard"

    @pytest.mark.asyncio
    async def test_park_decision(self) -> None:
        backend = MockJudgeBackend([_mid_score_response()])
        judge = JudgeEvaluator(backend, default_rubric())

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        assert judge.decide(result) == "park"


# ---------------------------------------------------------------------------
# Retry on Parse Failure
# ---------------------------------------------------------------------------

class TestJudgeRetry:
    @pytest.mark.asyncio
    async def test_retries_on_bad_json(self) -> None:
        backend = MockJudgeBackend([
            "not json",
            "also not json",
            _good_judge_response(),
        ])
        judge = JudgeEvaluator(backend, default_rubric())

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        assert result.composite_score > 0
        assert result.judge_reasoning == "Strong finding with solid evidence"

    @pytest.mark.asyncio
    async def test_all_retries_fail_returns_conservative(self) -> None:
        backend = MockJudgeBackend([
            "bad 1", "bad 2", "bad 3",
        ])
        judge = JudgeEvaluator(backend, default_rubric())

        result = await judge.evaluate(_sample_finding(), _make_provenance_pass())
        # Should return a conservative fail-safe result
        assert result.composite_score == 0.0
        assert result.hallucination_flag is True
