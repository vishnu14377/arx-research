"""LLM-as-Judge evaluator for arx-research.

Evaluates findings using a structured rubric via a SEPARATE model instance
from the one that produced the finding. Temperature 0.0 for deterministic
scoring.

Key behaviors:
- If provenance_check == fail → evidence_score = 0.0 automatically
- If hallucination_flag == true → finding auto-discarded regardless of score
- Uses a different model than agents (configurable)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arx_research.agents.base import BaseResearchAgent
from arx_research.judge.provenance import ProvenanceResult
from arx_research.judge.rubric import Rubric
from arx_research.llm.backend import LLMBackend

logger = logging.getLogger(__name__)

_JUDGE_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "judge.md"
_MAX_RETRIES = 3


@dataclass
class EvaluationResult:
    """Result of a judge evaluation on a finding."""
    # Dimension scores (0.0–1.0)
    dimension_scores: dict[str, float] = field(default_factory=dict)
    composite_score: float = 0.0
    provenance_check: str = ""  # "pass" or "fail"
    hallucination_flag: bool = False
    judge_reasoning: str = ""
    # Token tracking
    tokens_in: int = 0
    tokens_out: int = 0


class JudgeEvaluator:
    """LLM-as-Judge for evaluating research findings.

    Parameters
    ----------
    backend : LLM backend (should be a DIFFERENT model from agents).
    rubric : Rubric with weights for scoring.
    hallucination_auto_discard : If True, hallucinated findings are auto-discarded.
    provenance_required : If True, provenance failure zeroes the evidence score.
    """

    def __init__(
        self,
        backend: LLMBackend,
        rubric: Rubric,
        hallucination_auto_discard: bool = True,
        provenance_required: bool = True,
    ) -> None:
        self.backend = backend
        self.rubric = rubric
        self.hallucination_auto_discard = hallucination_auto_discard
        self.provenance_required = provenance_required
        self._prompt_template = self._load_prompt()

    def _load_prompt(self) -> str:
        """Load the judge prompt template."""
        if _JUDGE_PROMPT_PATH.exists():
            return _JUDGE_PROMPT_PATH.read_text()
        return ""

    async def evaluate(
        self,
        finding: dict[str, Any],
        provenance_result: ProvenanceResult,
        evidence_content: list[dict[str, Any]] | None = None,
    ) -> EvaluationResult:
        """Evaluate a finding with the judge rubric.

        Parameters
        ----------
        finding : Dict with claim_text, evidence_chain, reasoning, category.
        provenance_result : Result from the deterministic provenance check.
        evidence_content : Actual content of cited graph nodes (for the judge to verify).

        Returns
        -------
        EvaluationResult with scores, provenance check, hallucination flag.
        """
        # Build the judge prompt
        prompt = self._build_judge_prompt(finding, provenance_result, evidence_content)

        system = (
            "You are a Research Judge. Evaluate the finding using the rubric. "
            "Respond with ONLY valid JSON. Temperature is 0.0 for consistency."
        )

        # Call the judge LLM
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                response = await self.backend.complete(
                    system=system,
                    user=prompt,
                    temperature=0.0,
                )

                data = BaseResearchAgent._parse_json(response.content)
                result = self._parse_evaluation(
                    data, provenance_result, response.tokens_in, response.tokens_out
                )
                return result

            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                last_exc = exc
                logger.warning(
                    "Judge JSON parse failed (attempt %d/%d): %s",
                    attempt + 1, _MAX_RETRIES, exc,
                )

        # All retries failed — return a conservative result
        logger.error("Judge failed to produce valid JSON after %d attempts", _MAX_RETRIES)
        return EvaluationResult(
            composite_score=0.0,
            provenance_check="fail" if not provenance_result.provenance_pass else "pass",
            hallucination_flag=True,
            judge_reasoning=f"Judge parse failure: {last_exc}",
        )

    def _build_judge_prompt(
        self,
        finding: dict[str, Any],
        provenance_result: ProvenanceResult,
        evidence_content: list[dict[str, Any]] | None,
    ) -> str:
        """Build the full judge prompt with finding + evidence + provenance."""
        prompt = self._prompt_template

        # Finding block
        claim = finding.get("claim_text", finding.get("claim", ""))
        category = finding.get("category", "")
        reasoning = finding.get("reasoning", "")
        evidence_nodes = finding.get("evidence_chain", finding.get("evidence_nodes", []))

        finding_block = (
            f"Claim: {claim}\n"
            f"Category: {category}\n"
            f"Reasoning: {reasoning}\n"
            f"Evidence nodes: {evidence_nodes}"
        )
        prompt = prompt.replace("{finding_block}", finding_block)

        # Evidence content block
        if evidence_content:
            ev_lines = []
            for ev in evidence_content:
                nid = ev.get("node_id", ev.get("id", "?"))
                content = ev.get("content", ev.get("label", ""))
                source = ev.get("source_file", "")
                ev_lines.append(f"[{nid}] (source: {source}) {content}")
            ev_text = "\n".join(ev_lines)
        else:
            # Use provenance result
            ev_lines = []
            for rec in provenance_result.valid_nodes:
                ev_lines.append(
                    f"[{rec.node_id}] (source: {rec.source_file}) {rec.content}"
                )
            ev_text = "\n".join(ev_lines) if ev_lines else "No evidence content available."

        prompt = prompt.replace("{evidence_content_block}", ev_text)

        # Provenance block
        prov_lines = []
        for rec in provenance_result.valid_nodes:
            prov_lines.append(f"✓ [{rec.node_id}] → {rec.source_file} (valid)")
        for rec in provenance_result.invalid_nodes:
            prov_lines.append(f"✗ [{rec.node_id}] → NOT FOUND IN GRAPH (invalid)")
        prov_text = "\n".join(prov_lines) if prov_lines else "No provenance data."
        prov_text += f"\nOverall provenance: {'PASS' if provenance_result.provenance_pass else 'FAIL'}"

        prompt = prompt.replace("{provenance_block}", prov_text)

        return prompt

    def _parse_evaluation(
        self,
        data: dict[str, Any],
        provenance_result: ProvenanceResult,
        tokens_in: int,
        tokens_out: int,
    ) -> EvaluationResult:
        """Parse the judge's JSON response into an EvaluationResult.

        Applies automatic overrides:
        - provenance fail → evidence_score = 0.0
        - hallucination flag → auto-discard
        """
        # Extract dimension scores
        dimension_scores: dict[str, float] = {}
        for dim in self.rubric.dimensions:
            key = f"{dim}_score"
            dimension_scores[dim] = float(data.get(key, 0.0))

        # Provenance check
        prov_check_str = data.get("provenance_check", "")
        if not provenance_result.provenance_pass:
            prov_check_str = "fail"
        elif prov_check_str not in ("pass", "fail"):
            prov_check_str = "pass" if provenance_result.provenance_pass else "fail"

        # If provenance fails, zero out evidence score
        if prov_check_str == "fail" and self.provenance_required:
            if "evidence" in dimension_scores:
                dimension_scores["evidence"] = 0.0

        # Hallucination flag
        hallucination = bool(data.get("hallucination_flag", False))

        # Compute composite
        composite = self.rubric.compute_composite(dimension_scores)

        # If judge provided a composite, use it as a cross-check but prefer our calculation
        judge_composite = data.get("composite_score")
        if judge_composite is not None:
            judge_composite = float(judge_composite)
            if abs(composite - judge_composite) > 0.15:
                logger.debug(
                    "Judge composite (%.2f) differs from computed (%.2f), using computed",
                    judge_composite, composite,
                )

        return EvaluationResult(
            dimension_scores=dimension_scores,
            composite_score=composite,
            provenance_check=prov_check_str,
            hallucination_flag=hallucination,
            judge_reasoning=data.get("judge_reasoning", ""),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    def decide(self, result: EvaluationResult, min_keep: float = 0.70, park_low: float = 0.40) -> str:
        """Make a KEEP / PARK / DISCARD decision based on evaluation result.

        Parameters
        ----------
        result : The evaluation result.
        min_keep : Minimum composite for KEEP.
        park_low : Lower bound for PARK.

        Returns
        -------
        ``"keep"``, ``"park"``, or ``"discard"``.
        """
        if result.hallucination_flag and self.hallucination_auto_discard:
            return "discard"

        if result.composite_score >= min_keep:
            return "keep"
        elif result.composite_score >= park_low:
            return "park"
        else:
            return "discard"
