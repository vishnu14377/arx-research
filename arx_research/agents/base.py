"""Base research agent for arx-research.

All agents inherit from BaseResearchAgent. Handles:
- Prompt template loading from src/arx_research/prompts/{role}.md
- JSON response parsing with markdown fence stripping
- Token accumulation tracking per cycle
- Context formatting for god nodes, findings, dead ends, lessons
- 3-retry loop on JSON parse failures
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arx_research.llm.backend import LLMBackend, LLMResponse

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_MAX_JSON_RETRIES = 3


@dataclass
class Finding:
    """A structured research finding produced by an agent."""
    claim: str
    evidence_nodes: list[str]
    reasoning: str
    category: str
    related_findings: list[str] = field(default_factory=list)
    # V2 invention fields (optional)
    mechanism: str = ""
    testable_prediction: str = ""
    expected_result: str = ""
    gap_targeted: str = ""


class BaseResearchAgent:
    """Base class for all research agents.

    Parameters
    ----------
    role : Agent role name (must match a prompt template file).
    backend : LLM backend to use for completions.
    temperature : Sampling temperature for this agent.
    """

    role: str = "base"

    def __init__(
        self,
        backend: LLMBackend,
        temperature: float = 0.7,
    ) -> None:
        self.backend = backend
        self.temperature = temperature
        self._cycle_tokens_in: int = 0
        self._cycle_tokens_out: int = 0
        self._prompt_template: str = self._load_prompt_template()

    # ------------------------------------------------------------------
    # Prompt template loading
    # ------------------------------------------------------------------

    def _load_prompt_template(self) -> str:
        """Load the prompt template for this agent role."""
        prompt_path = _PROMPTS_DIR / f"{self.role}.md"
        if not prompt_path.exists():
            logger.warning("No prompt template found at %s", prompt_path)
            return ""
        return prompt_path.read_text()

    # ------------------------------------------------------------------
    # Token tracking
    # ------------------------------------------------------------------

    @property
    def cycle_tokens_in(self) -> int:
        return self._cycle_tokens_in

    @property
    def cycle_tokens_out(self) -> int:
        return self._cycle_tokens_out

    def reset_cycle_tokens(self) -> None:
        """Reset token counters for a new cycle."""
        self._cycle_tokens_in = 0
        self._cycle_tokens_out = 0

    def _accumulate_tokens(self, response: LLMResponse) -> None:
        """Add response tokens to cycle accumulators."""
        self._cycle_tokens_in += response.tokens_in
        self._cycle_tokens_out += response.tokens_out

    # ------------------------------------------------------------------
    # JSON parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        """Parse JSON from LLM output, stripping markdown fences.

        Handles:
        - ```json ... ``` fences
        - ``` ... ``` fences
        - Raw JSON
        - Leading/trailing whitespace

        Raises
        ------
        json.JSONDecodeError if parsing fails after stripping.
        """
        cleaned = text.strip()

        # Try raw JSON first (handles cases where JSON values contain backticks)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Strip markdown fences: ```json ... ``` or ``` ... ```
        fence_pattern = r"^```(?:json)?\s*\n?(.*?)\n?\s*```$"
        match = re.match(fence_pattern, cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                pass

        # If still wrapped in fences (multi-block response), try extracting first block
        if "```" in cleaned:
            blocks = re.findall(r"```(?:json)?\s*\n?(.*?)\n?\s*```", cleaned, re.DOTALL)
            for block in blocks:
                try:
                    return json.loads(block.strip())
                except json.JSONDecodeError:
                    continue

        # Last resort
        return json.loads(cleaned)

    # ------------------------------------------------------------------
    # Context formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _format_god_nodes(god_nodes: list[dict[str, Any]]) -> str:
        """Format god nodes for prompt injection."""
        if not god_nodes:
            return "No god nodes available."
        lines = []
        for node in god_nodes:
            nid = node.get("id", "unknown")
            label = node.get("label", node.get("name", "unnamed"))
            degree = node.get("degree", 0)
            ntype = node.get("type", "concept")
            lines.append(f"- [{nid}] {label} (type={ntype}, degree={degree})")
        return "\n".join(lines)

    @staticmethod
    def _format_findings(findings: list[dict[str, Any]]) -> str:
        """Format findings list for prompt injection."""
        if not findings:
            return "No findings yet."
        lines = []
        for f in findings:
            fid = f.get("finding_id", "?")
            claim = f.get("claim_text", f.get("claim", ""))
            score = f.get("composite_score", "?")
            cat = f.get("category", "")
            lines.append(f"- [{fid}] ({cat}, score={score}) {claim[:150]}")
        return "\n".join(lines)

    @staticmethod
    def _format_dead_ends(dead_ends: list[dict[str, Any]]) -> str:
        """Format dead ends for prompt injection."""
        if not dead_ends:
            return "No dead ends recorded."
        lines = []
        for d in dead_ends:
            fid = d.get("finding_id", "?")
            reason = d.get("reason", "")
            claim = d.get("claim_summary", d.get("claim_text", ""))
            lines.append(f"- [{fid}] DEAD END: {claim[:100]}... Reason: {reason}")
        return "\n".join(lines)

    @staticmethod
    def _format_lessons(lessons: list[dict[str, Any]]) -> str:
        """Format lessons for prompt injection."""
        if not lessons:
            return "No lessons learned yet."
        lines = []
        for le in lessons:
            lines.append(f"- {le.get('lesson_text', '')}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Build prompt from template + context
    # ------------------------------------------------------------------

    def _build_prompt(self, context: dict[str, Any]) -> str:
        """Build the full prompt by substituting context into the template.

        Context keys that map to template placeholders:
        - god_nodes_block → _format_god_nodes()
        - recent_findings_block → _format_findings()
        - dead_ends_block → _format_dead_ends()
        - lessons_block → _format_lessons()
        - community_a_summary, community_b_summary → raw strings
        - finding_block → raw string (for critic/contrarian)
        - evidence_content_block → raw string
        - provenance_block → raw string
        - strongest_finding_block → raw string
        - findings_history_block → _format_findings()
        - community_summary_block → raw string
        """
        prompt = self._prompt_template

        # Format structured context
        if "god_nodes" in context:
            prompt = prompt.replace(
                "{god_nodes_block}",
                self._format_god_nodes(context["god_nodes"]),
            )
        if "recent_findings" in context:
            prompt = prompt.replace(
                "{recent_findings_block}",
                self._format_findings(context["recent_findings"]),
            )
        if "dead_ends" in context:
            prompt = prompt.replace(
                "{dead_ends_block}",
                self._format_dead_ends(context["dead_ends"]),
            )
        if "lessons" in context:
            prompt = prompt.replace(
                "{lessons_block}",
                self._format_lessons(context["lessons"]),
            )

        # Direct string substitutions
        for key in (
            "community_a_summary", "community_b_summary",
            "finding_block", "evidence_content_block",
            "provenance_block", "strongest_finding_block",
            "findings_history_block", "community_summary_block",
            "gap_description", "state_of_art_summary",
            "invention_block", "testable_prediction_block",
            "expected_result_block", "feasibility_block",
            "prior_art_block", "verification_block",
        ):
            placeholder = "{" + key + "}"
            if key in context and placeholder in prompt:
                prompt = prompt.replace(placeholder, str(context[key]))

        return prompt

    # ------------------------------------------------------------------
    # Core research method
    # ------------------------------------------------------------------

    async def research(self, context: dict[str, Any]) -> Finding:
        """Run one research cycle: build prompt, call LLM, parse response.

        Parameters
        ----------
        context : Dictionary with graph context, findings, dead ends, lessons.

        Returns
        -------
        Finding dataclass with the agent's structured output.

        Raises
        ------
        RuntimeError if JSON parsing fails after 3 retries.
        """
        prompt = self._build_prompt(context)
        system = f"You are a {self.role} research agent. Respond with ONLY valid JSON."

        last_exc: Exception | None = None

        for attempt in range(_MAX_JSON_RETRIES):
            response = await self.backend.complete(
                system=system,
                user=prompt,
                temperature=self.temperature,
            )
            self._accumulate_tokens(response)

            try:
                data = self._parse_json(response.content)
                return self._data_to_finding(data)
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                last_exc = exc
                logger.warning(
                    "%s agent: JSON parse failed (attempt %d/%d): %s",
                    self.role, attempt + 1, _MAX_JSON_RETRIES, exc,
                )

        raise RuntimeError(
            f"{self.role} agent: failed to parse valid JSON after "
            f"{_MAX_JSON_RETRIES} attempts"
        ) from last_exc

    def _data_to_finding(self, data: dict[str, Any]) -> Finding:
        """Convert parsed JSON dict to a Finding dataclass."""
        return Finding(
            claim=data.get("claim", data.get("invention", "")),
            evidence_nodes=data.get("evidence_nodes", []),
            reasoning=data.get("reasoning", ""),
            category=data.get("category", ""),
            related_findings=data.get("related_findings", []),
            mechanism=data.get("mechanism", ""),
            testable_prediction=data.get("testable_prediction", ""),
            expected_result=data.get("expected_result", ""),
            gap_targeted=data.get("gap_targeted", ""),
        )
