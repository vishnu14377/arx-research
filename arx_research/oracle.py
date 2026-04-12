"""Oracle — the core research orchestrator for arx-research.

State machine: INGEST → EXTRACT → EXPLORE → EVALUATE → DECIDE → REPORT
Each cycle produces exactly one finding, evaluated by the judge.
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console

from arx_research.agents.base import BaseResearchAgent, Finding
from arx_research.agents.explorer import ExplorerAgent
from arx_research.agents.critic import CriticAgent
from arx_research.agents.synthesizer import SynthesizerAgent
from arx_research.agents.contrarian import ContrarianAgent
from arx_research.agents.scoper import ScoperAgent
from arx_research.agents.inventor import InventorAgent
from arx_research.agents.feasibility import FeasibilityAgent
from arx_research.agents.prior_art import PriorArtAgent
from arx_research.agents.verifier import VerifierAgent
from arx_research.agents.refinement import RefinementAgent
from arx_research.config import AppConfig
from arx_research.db.store import ResearchStore
from arx_research.graph.builder import build_graph, load_graph, save_graph
from arx_research.graph.context import extract_subgraph_for_agent, extract_god_nodes
from arx_research.graph.updater import add_finding_to_graph, get_god_node_shift
from arx_research.judge.evaluator import JudgeEvaluator, EvaluationResult
from arx_research.judge.provenance import check_provenance
from arx_research.judge.prior_art_checker import check_prior_art_in_graph
from arx_research.judge.rubric import Rubric
from arx_research.llm.backend import LLMBackend

logger = logging.getLogger(__name__)
console = Console()


# ---------------------------------------------------------------------------
# Agent registry
# ---------------------------------------------------------------------------

AGENT_CLASSES: dict[str, type[BaseResearchAgent]] = {
    "explorer": ExplorerAgent,
    "critic": CriticAgent,
    "synthesizer": SynthesizerAgent,
    "contrarian": ContrarianAgent,
    "scoper": ScoperAgent,
    "inventor": InventorAgent,
    "feasibility": FeasibilityAgent,
    "prior_art": PriorArtAgent,
    "verifier": VerifierAgent,
    "refinement": RefinementAgent,
}


# ---------------------------------------------------------------------------
# Cycle result
# ---------------------------------------------------------------------------

@dataclass
class CycleResult:
    """Result of a single research cycle."""
    cycle_id: int
    finding_id: str
    agent_role: str
    claim_text: str
    status: str  # keep, park, discard
    composite_score: float
    provenance_pass: bool
    hallucination_flag: bool
    tokens_in: int = 0
    tokens_out: int = 0
    duration_seconds: float = 0.0
    evaluation: EvaluationResult | None = None


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_feasibility_score(finding: Finding) -> float:
    """Extract feasibility score from a feasibility agent's Finding response."""
    # The feasibility agent may encode the score in the reasoning or claim
    # Try to parse it from the claim text
    import re
    text = finding.reasoning + " " + finding.claim
    match = re.search(r"feasibility[_\s]*score[:\s]*([0-9]*\.?[0-9]+)", text.lower())
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    # Check if "feasible" or "not feasible" in text
    lower = text.lower()
    if "not feasible" in lower or "infeasible" in lower or "impossible" in lower:
        return 0.2
    if "feasible" in lower:
        return 0.7
    return 0.5  # inconclusive


def _empty_provenance():
    """Return a failed ProvenanceResult for when no graph is available."""
    from arx_research.judge.provenance import ProvenanceResult
    return ProvenanceResult(provenance_pass=False)


class Oracle:
    """Research orchestrator — runs the autonomous research loop.

    Parameters
    ----------
    config : Full application config.
    agent_backend : LLM backend for research agents.
    judge_backend : LLM backend for the judge (should be different model).
    store : Optional pre-initialized store (for testing).
    graph : Optional pre-loaded graph (for testing).
    """

    def __init__(
        self,
        config: AppConfig,
        agent_backend: LLMBackend,
        judge_backend: LLMBackend,
        store: ResearchStore | None = None,
        graph: Any = None,
    ) -> None:
        self.config = config
        self._agent_backend = agent_backend
        self._judge_backend = judge_backend

        # Research state
        self._research_dir = Path(config.output.report_dir)
        self._db_path = self._research_dir / "findings.db"
        self._graph_path = self._research_dir / "graph.json"

        # Init store
        self._store = store or ResearchStore(self._db_path)

        # Init graph
        self._graph = graph

        # Init agents
        self._agents: dict[str, BaseResearchAgent] = {}
        self._init_agents()

        # Init judge
        rubric = Rubric(
            weights=dict(config.judge.rubric_weights),
            mode=config.research.mode,
        )
        self._judge = JudgeEvaluator(
            backend=judge_backend,
            rubric=rubric,
            hallucination_auto_discard=config.judge.hallucination_auto_discard,
            provenance_required=config.judge.provenance_required,
        )

        # Cycle tracking
        self._cycle_count = 0
        self._total_tokens_in = 0
        self._total_tokens_out = 0
        self._stop_requested = False
        self._sandbox = None  # Set externally or created on demand in invention cycle

        # Agent schedule state
        self._schedule_index = 0

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_agents(self) -> None:
        """Create agent instances based on config."""
        temp_map = {
            "explorer": self.config.agents.explorer_temperature,
            "critic": self.config.agents.critic_temperature,
            "synthesizer": self.config.agents.synthesizer_temperature,
            "contrarian": self.config.agents.contrarian_temperature,
            "scoper": self.config.agents.scoper_temperature,
        }
        for role in self.config.agents.roles:
            if role in AGENT_CLASSES:
                self._agents[role] = AGENT_CLASSES[role](
                    backend=self._agent_backend,
                    temperature=temp_map.get(role, 0.7),
                )

        # Invention agents (always created, used when mode == "invent")
        inv_temp_map = {
            "inventor": self.config.invention.inventor_temperature,
            "feasibility": self.config.invention.feasibility_temperature,
            "verifier": self.config.invention.verifier_temperature,
            "prior_art": 0.3,
            "refinement": 0.5,
        }
        for role, temp in inv_temp_map.items():
            if role not in self._agents and role in AGENT_CLASSES:
                self._agents[role] = AGENT_CLASSES[role](
                    backend=self._agent_backend,
                    temperature=temp,
                )

    async def run_initial_extraction(self) -> None:
        """Build the knowledge graph from the corpus."""
        corpus_dir = Path(self.config.project.corpus_dir)
        if not corpus_dir.exists():
            console.print(f"[red]Error:[/red] Corpus directory '{corpus_dir}' not found.")
            return

        self._research_dir.mkdir(parents=True, exist_ok=True)

        console.print(f"[blue]Building knowledge graph from {corpus_dir}...[/blue]")
        self._graph = build_graph(
            corpus_dir=corpus_dir,
            output_path=self._graph_path,
            engine=self.config.graph.engine,
        )
        console.print(
            f"[green]✓[/green] Graph built: "
            f"{self._graph.number_of_nodes()} nodes, "
            f"{self._graph.number_of_edges()} edges"
        )

        # Save config snapshot
        import dataclasses
        config_dict = dataclasses.asdict(self.config)
        self._store.save_config_snapshot(json.dumps(config_dict, default=str))

    # ------------------------------------------------------------------
    # Agent scheduling
    # ------------------------------------------------------------------

    def _select_agent_role(self) -> str:
        """Select the next agent role based on schedule.

        Round-robin with:
        - Synthesizer fires every Nth cycle (default 5)
        - Scoper fires every Mth cycle (default 10)
        """
        cycle = self._cycle_count

        # Scoper every scoper_interval cycles
        if cycle % self.config.research.scoper_interval == 0 and "scoper" in self._agents:
            return "scoper"

        # Synthesizer every synthesizer_interval cycles
        if cycle % self.config.research.synthesizer_interval == 0 and "synthesizer" in self._agents:
            return "synthesizer"

        # Round-robin through base roles (explorer, critic, contrarian)
        base_roles = [r for r in self.config.agents.roles
                      if r not in ("synthesizer", "scoper")]
        if not base_roles:
            base_roles = ["explorer"]

        role = base_roles[self._schedule_index % len(base_roles)]
        self._schedule_index += 1
        return role

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------

    def _build_exploration_history(self) -> dict[str, Any]:
        """Build the exploration history dict for agent context."""
        keep_findings = [
            {
                "finding_id": f.finding_id,
                "claim_text": f.claim_text,
                "composite_score": f.composite_score,
                "category": f.category,
                "evidence_chain": f.evidence_chain,
                "reasoning": f.reasoning,
            }
            for f in self._store.get_recent(limit=10, status="keep")
        ]

        park_findings = [
            {
                "finding_id": f.finding_id,
                "claim_text": f.claim_text,
                "composite_score": f.composite_score,
                "category": f.category,
            }
            for f in self._store.get_recent(limit=5, status="park")
        ]

        dead_ends = self._store.get_dead_ends(limit=10)

        lessons = [
            {"lesson_text": le.lesson_text, "agent_role": le.agent_role}
            for le in self._store.get_lessons(limit=10)
        ]

        # Best finding for critic/contrarian
        best_findings = self._store.get_best_findings(limit=1)
        best_finding = (
            {
                "finding_id": best_findings[0].finding_id,
                "claim_text": best_findings[0].claim_text,
                "composite_score": best_findings[0].composite_score,
                "category": best_findings[0].category,
                "evidence_chain": best_findings[0].evidence_chain,
                "reasoning": best_findings[0].reasoning,
            }
            if best_findings
            else {}
        )

        return {
            "keep_findings": keep_findings,
            "park_findings": park_findings,
            "dead_ends": dead_ends,
            "lessons": lessons,
            "best_finding": best_finding,
            "target_finding": best_finding,
        }

    # ------------------------------------------------------------------
    # Core cycle
    # ------------------------------------------------------------------

    async def run_one_cycle(self) -> CycleResult:
        """Run a single research cycle.

        In ANALYZE mode: select → context → generate → provenance → judge → decide
        In INVENT mode: gap → invent → feasibility → prior art → verify → judge → refine
        """
        if self.config.research.mode == "invent":
            return await self._run_invention_cycle()

        self._cycle_count += 1
        cycle_start = time.monotonic()

        # 1. Select agent
        role = self._select_agent_role()
        agent = self._agents.get(role)
        if agent is None:
            agent = self._agents.get("explorer", list(self._agents.values())[0])
            role = agent.role

        agent.reset_cycle_tokens()

        # 2. Build context
        history = self._build_exploration_history()
        if self._graph is not None:
            context = extract_subgraph_for_agent(self._graph, role, history)
        else:
            # No graph yet — provide minimal context
            context = {
                "god_nodes": [],
                "community_a_summary": "No graph built yet.",
                "community_b_summary": "",
                "recent_findings": history.get("keep_findings", []),
                "dead_ends": history.get("dead_ends", []),
                "lessons": history.get("lessons", []),
                "finding_block": "",
                "evidence_content_block": "",
                "provenance_block": "",
                "strongest_finding_block": "",
                "findings_history_block": "",
                "community_summary_block": "",
            }

        # 3. Generate finding
        try:
            finding = await agent.research(context)
        except RuntimeError as exc:
            # Agent failed to produce valid JSON after retries
            logger.warning("Agent %s failed: %s", role, exc)
            # Create a placeholder finding and discard it
            finding_id = self._store.create_finding(
                cycle_id=self._cycle_count,
                agent_role=role,
                claim_text=f"[FAILED] Agent {role} failed to produce valid output",
            )
            self._store.discard_finding(finding_id, reason=f"JSON parse failure: {exc}")
            duration = time.monotonic() - cycle_start
            return CycleResult(
                cycle_id=self._cycle_count,
                finding_id=finding_id,
                agent_role=role,
                claim_text="[FAILED]",
                status="discard",
                composite_score=0.0,
                provenance_pass=False,
                hallucination_flag=False,
                tokens_in=agent.cycle_tokens_in,
                tokens_out=agent.cycle_tokens_out,
                duration_seconds=duration,
            )

        # 4. Store finding as pending
        finding_id = self._store.create_finding(
            cycle_id=self._cycle_count,
            agent_role=role,
            claim_text=finding.claim,
            evidence_chain=finding.evidence_nodes,
            reasoning=finding.reasoning,
            category=finding.category,
            related_findings=finding.related_findings,
            mechanism=finding.mechanism,
            testable_prediction=finding.testable_prediction,
            expected_result=finding.expected_result,
        )

        # 5. Provenance check (deterministic)
        if self._graph is not None:
            prov_result = check_provenance(finding.evidence_nodes, self._graph)
        else:
            # No graph — provenance trivially fails
            from arx_research.judge.provenance import ProvenanceResult
            prov_result = ProvenanceResult(provenance_pass=False)

        # Store provenance records
        for rec in prov_result.valid_nodes:
            self._store.save_provenance(
                finding_id, rec.node_id, rec.source_file, rec.content, valid=True
            )
        for rec in prov_result.invalid_nodes:
            self._store.save_provenance(
                finding_id, rec.node_id, valid=False
            )

        # Auto-discard if zero valid nodes and provenance is required
        if not prov_result.provenance_pass and self.config.research.require_provenance:
            self._store.complete_finding(
                finding_id,
                status="discard",
                composite_score=0.0,
                provenance_check="fail",
            )
            self._store.discard_finding(finding_id, reason="Provenance failed: no valid evidence nodes")
            self._maybe_save_lesson(finding_id, role, "evidence_score", 0.0)

            duration = time.monotonic() - cycle_start
            return CycleResult(
                cycle_id=self._cycle_count,
                finding_id=finding_id,
                agent_role=role,
                claim_text=finding.claim,
                status="discard",
                composite_score=0.0,
                provenance_pass=False,
                hallucination_flag=False,
                tokens_in=agent.cycle_tokens_in,
                tokens_out=agent.cycle_tokens_out,
                duration_seconds=duration,
            )

        # 6. Judge evaluation (LLM call)
        finding_dict = {
            "claim_text": finding.claim,
            "evidence_chain": finding.evidence_nodes,
            "reasoning": finding.reasoning,
            "category": finding.category,
        }
        eval_result = await self._judge.evaluate(finding_dict, prov_result)

        # 7. Decide
        status = self._judge.decide(
            eval_result,
            min_keep=self.config.research.min_composite_score,
            park_low=self.config.research.park_score_range[0],
        )

        # 8. Update DB
        self._store.complete_finding(
            finding_id,
            status=status,
            novelty_score=eval_result.dimension_scores.get("novelty"),
            evidence_score=eval_result.dimension_scores.get("evidence"),
            significance_score=eval_result.dimension_scores.get("significance"),
            clarity_score=eval_result.dimension_scores.get("clarity"),
            surprise_score=eval_result.dimension_scores.get("surprise"),
            composite_score=eval_result.composite_score,
            hallucination_flag=eval_result.hallucination_flag,
            provenance_check=eval_result.provenance_check,
            judge_reasoning=eval_result.judge_reasoning,
        )

        # If KEEP: add finding to graph
        if status == "keep" and self._graph is not None:
            old_gods = extract_god_nodes(self._graph, top_n=5)
            add_finding_to_graph(
                self._graph,
                finding_id=finding_id,
                claim_text=finding.claim,
                evidence_nodes=finding.evidence_nodes,
                category=finding.category,
                composite_score=eval_result.composite_score,
                agent_role=role,
                save_path=self._graph_path,
            )
            shift = get_god_node_shift(old_gods, self._graph)
            if shift["shifted"]:
                logger.info("God node shift detected: entered=%s", shift["entered"])

        # If DISCARD: record dead end + maybe lesson
        if status == "discard":
            reason_parts = []
            if eval_result.hallucination_flag:
                reason_parts.append("hallucination detected")
            if eval_result.composite_score < 0.4:
                reason_parts.append(f"low score ({eval_result.composite_score:.2f})")
            if eval_result.provenance_check == "fail":
                reason_parts.append("provenance failed")
            reason = "; ".join(reason_parts) if reason_parts else "below threshold"
            self._store.discard_finding(finding_id, reason=reason)
            self._maybe_save_lesson(
                finding_id, role,
                "composite", eval_result.composite_score,
                eval_result,
            )

        # Token tracking
        total_in = agent.cycle_tokens_in + eval_result.tokens_in
        total_out = agent.cycle_tokens_out + eval_result.tokens_out
        self._total_tokens_in += total_in
        self._total_tokens_out += total_out

        duration = time.monotonic() - cycle_start

        return CycleResult(
            cycle_id=self._cycle_count,
            finding_id=finding_id,
            agent_role=role,
            claim_text=finding.claim,
            status=status,
            composite_score=eval_result.composite_score,
            provenance_pass=prov_result.provenance_pass,
            hallucination_flag=eval_result.hallucination_flag,
            tokens_in=total_in,
            tokens_out=total_out,
            duration_seconds=duration,
            evaluation=eval_result,
        )

    # ------------------------------------------------------------------
    # Invention cycle (INVENT mode)
    # ------------------------------------------------------------------

    async def _run_invention_cycle(self) -> CycleResult:
        """Run one invention cycle: gap → invent → feasibility → prior art → judge.

        IDENTIFY GAP → INVENT → FEASIBILITY → PRIOR ART → VERIFY → JUDGE → REFINE
        - Feasibility score < 0.4 → skip verification, auto-discard
        - Prior art similarity > threshold → auto-discard with citation
        - Verification fail → auto-discard (Phase 7 wires this in)
        """
        self._cycle_count += 1
        cycle_start = time.monotonic()
        total_tokens_in = 0
        total_tokens_out = 0

        # 1. Build invention context (gap identification)
        history = self._build_exploration_history()
        inv_context = self._build_invention_context(history)

        # 2. INVENT — inventor agent generates a novel hypothesis
        inventor = self._agents.get("inventor")
        if inventor is None:
            inventor = self._agents.get("explorer", list(self._agents.values())[0])
        inventor.reset_cycle_tokens()

        try:
            invention = await inventor.research(inv_context)
        except RuntimeError as exc:
            logger.warning("Inventor failed: %s", exc)
            finding_id = self._store.create_finding(
                cycle_id=self._cycle_count, agent_role="inventor",
                claim_text="[FAILED] Inventor failed to produce valid output",
            )
            self._store.discard_finding(finding_id, reason=f"JSON parse failure: {exc}")
            return CycleResult(
                cycle_id=self._cycle_count, finding_id=finding_id,
                agent_role="inventor", claim_text="[FAILED]", status="discard",
                composite_score=0.0, provenance_pass=False, hallucination_flag=False,
                duration_seconds=time.monotonic() - cycle_start,
            )

        total_tokens_in += inventor.cycle_tokens_in
        total_tokens_out += inventor.cycle_tokens_out

        # Store invention as pending
        finding_id = self._store.create_finding(
            cycle_id=self._cycle_count, agent_role="inventor",
            claim_text=invention.claim,
            evidence_chain=invention.evidence_nodes,
            reasoning=invention.reasoning, category=invention.category,
            related_findings=invention.related_findings,
            mechanism=invention.mechanism,
            testable_prediction=invention.testable_prediction,
            expected_result=invention.expected_result,
        )

        # 3. FEASIBILITY CHECK
        feasibility_score = 1.0  # default if no feasibility agent
        feasibility_agent = self._agents.get("feasibility")
        if feasibility_agent:
            feasibility_agent.reset_cycle_tokens()
            feas_context = {
                "invention_block": (
                    f"Claim: {invention.claim}\n"
                    f"Mechanism: {invention.mechanism}\n"
                    f"Testable prediction: {invention.testable_prediction}"
                ),
                "evidence_content_block": inv_context.get("state_of_art_summary", ""),
                "lessons": history.get("lessons", []),
            }
            try:
                feas_result = await feasibility_agent.research(feas_context)
                # Extract feasibility score from the response
                feasibility_score = _extract_feasibility_score(feas_result)
            except RuntimeError:
                feasibility_score = 0.5  # inconclusive

            total_tokens_in += feasibility_agent.cycle_tokens_in
            total_tokens_out += feasibility_agent.cycle_tokens_out

        # Feasibility gate
        if feasibility_score < 0.4:
            self._store.complete_finding(
                finding_id, status="discard",
                composite_score=0.0, feasibility_score=feasibility_score,
            )
            self._store.discard_finding(finding_id, reason=f"Feasibility too low ({feasibility_score:.2f})")
            self._total_tokens_in += total_tokens_in
            self._total_tokens_out += total_tokens_out
            return CycleResult(
                cycle_id=self._cycle_count, finding_id=finding_id,
                agent_role="inventor", claim_text=invention.claim,
                status="discard", composite_score=0.0,
                provenance_pass=True, hallucination_flag=False,
                tokens_in=total_tokens_in, tokens_out=total_tokens_out,
                duration_seconds=time.monotonic() - cycle_start,
            )

        # 4. PRIOR ART CHECK
        prior_art_discarded = False
        if self.config.invention.prior_art_check and self._graph is not None:
            pa_result = check_prior_art_in_graph(
                invention.claim, self._graph,
                similarity_threshold=self.config.invention.prior_art_similarity_threshold,
            )
            if pa_result.prior_art_found:
                self._store.complete_finding(
                    finding_id, status="discard", composite_score=0.0,
                    feasibility_score=feasibility_score,
                )
                self._store.discard_finding(
                    finding_id,
                    reason=f"Prior art found: {pa_result.novelty_assessment}",
                )
                prior_art_discarded = True

            # Also run prior art agent for deeper analysis
            pa_agent = self._agents.get("prior_art")
            if pa_agent and not prior_art_discarded:
                pa_agent.reset_cycle_tokens()
                pa_context = {
                    "invention_block": f"Claim: {invention.claim}",
                    "evidence_content_block": inv_context.get("state_of_art_summary", ""),
                    "lessons": history.get("lessons", []),
                }
                try:
                    pa_finding = await pa_agent.research(pa_context)
                    # Check if agent found prior art
                    if hasattr(pa_finding, 'reasoning') and 'prior art found' in pa_finding.reasoning.lower():
                        # Agent-level prior art detection — defer to graph check threshold
                        pass
                except RuntimeError:
                    pass
                total_tokens_in += pa_agent.cycle_tokens_in
                total_tokens_out += pa_agent.cycle_tokens_out

        if prior_art_discarded:
            self._total_tokens_in += total_tokens_in
            self._total_tokens_out += total_tokens_out
            return CycleResult(
                cycle_id=self._cycle_count, finding_id=finding_id,
                agent_role="inventor", claim_text=invention.claim,
                status="discard", composite_score=0.0,
                provenance_pass=True, hallucination_flag=False,
                tokens_in=total_tokens_in, tokens_out=total_tokens_out,
                duration_seconds=time.monotonic() - cycle_start,
            )

        # 5. COMPUTATIONAL VERIFICATION
        verification_status = ""
        if (
            self.config.invention.require_computational_verification
            and invention.testable_prediction
        ):
            from arx_research.verification.sandbox import DockerSandbox
            from arx_research.verification.verifier import VerificationEngine

            sandbox = self._sandbox or DockerSandbox(
                timeout=self.config.invention.verification_timeout_seconds,
                memory_mb=self.config.invention.verification_memory_mb,
            )
            verifier_agent = self._agents.get("verifier")
            engine = VerificationEngine(sandbox=sandbox, verifier_agent=verifier_agent)

            inv_dict = {
                "claim_text": invention.claim,
                "mechanism": invention.mechanism,
                "testable_prediction": invention.testable_prediction,
                "expected_result": invention.expected_result,
            }
            ver_result = await engine.verify(inv_dict)
            verification_status = ver_result.status

            # Store verification result
            self._store.save_verification(
                finding_id=finding_id,
                verification_type=invention.category,
                script_language="python",
                script=ver_result.script,
                script_sha256=ver_result.script_sha256,
                execution_time_seconds=ver_result.execution_time,
                exit_code=ver_result.exit_code,
                stdout=ver_result.output,
                stderr=ver_result.stderr,
                status=ver_result.status,
                tests_run=ver_result.tests_run,
                tests_passed=ver_result.tests_passed,
                tests_failed=ver_result.tests_failed,
                notes=ver_result.notes,
                figures=ver_result.figures,
            )

            # Verification gates
            if ver_result.status == "fail":
                self._store.complete_finding(
                    finding_id, status="discard", composite_score=0.0,
                    feasibility_score=feasibility_score,
                    verification_status="fail",
                )
                self._store.discard_finding(
                    finding_id,
                    reason=f"Verification failed: {ver_result.notes}",
                )
                self._total_tokens_in += total_tokens_in
                self._total_tokens_out += total_tokens_out
                return CycleResult(
                    cycle_id=self._cycle_count, finding_id=finding_id,
                    agent_role="inventor", claim_text=invention.claim,
                    status="discard", composite_score=0.0,
                    provenance_pass=True, hallucination_flag=False,
                    tokens_in=total_tokens_in, tokens_out=total_tokens_out,
                    duration_seconds=time.monotonic() - cycle_start,
                )

            if ver_result.status == "inconclusive":
                # Park with needs_manual_verification
                self._store.complete_finding(
                    finding_id, status="park", composite_score=0.5,
                    feasibility_score=feasibility_score,
                    verification_status="inconclusive",
                    judge_reasoning="Verification inconclusive — needs manual review",
                )
                self._total_tokens_in += total_tokens_in
                self._total_tokens_out += total_tokens_out
                return CycleResult(
                    cycle_id=self._cycle_count, finding_id=finding_id,
                    agent_role="inventor", claim_text=invention.claim,
                    status="park", composite_score=0.5,
                    provenance_pass=True, hallucination_flag=False,
                    tokens_in=total_tokens_in, tokens_out=total_tokens_out,
                    duration_seconds=time.monotonic() - cycle_start,
                )

        elif not invention.testable_prediction:
            if self.config.invention.allow_theoretical_unverified:
                verification_status = "not_computable"
            else:
                self._store.complete_finding(
                    finding_id, status="discard", composite_score=0.0,
                    verification_status="not_computable",
                )
                self._store.discard_finding(finding_id, reason="Not computationally verifiable")
                self._total_tokens_in += total_tokens_in
                self._total_tokens_out += total_tokens_out
                return CycleResult(
                    cycle_id=self._cycle_count, finding_id=finding_id,
                    agent_role="inventor", claim_text=invention.claim,
                    status="discard", composite_score=0.0,
                    provenance_pass=True, hallucination_flag=False,
                    tokens_in=total_tokens_in, tokens_out=total_tokens_out,
                    duration_seconds=time.monotonic() - cycle_start,
                )

        # 6. JUDGE EVALUATION
        prov_result = check_provenance(
            invention.evidence_nodes, self._graph
        ) if self._graph is not None else _empty_provenance()

        finding_dict = {
            "claim_text": invention.claim,
            "evidence_chain": invention.evidence_nodes,
            "reasoning": invention.reasoning,
            "category": invention.category,
        }
        eval_result = await self._judge.evaluate(finding_dict, prov_result)
        total_tokens_in += eval_result.tokens_in
        total_tokens_out += eval_result.tokens_out

        status = self._judge.decide(
            eval_result,
            min_keep=self.config.research.min_composite_score,
            park_low=self.config.research.park_score_range[0],
        )

        # Update DB
        self._store.complete_finding(
            finding_id, status=status,
            novelty_score=eval_result.dimension_scores.get("novelty"),
            evidence_score=eval_result.dimension_scores.get("evidence"),
            significance_score=eval_result.dimension_scores.get("significance"),
            clarity_score=eval_result.dimension_scores.get("clarity"),
            surprise_score=eval_result.dimension_scores.get("surprise"),
            composite_score=eval_result.composite_score,
            hallucination_flag=eval_result.hallucination_flag,
            provenance_check=eval_result.provenance_check,
            judge_reasoning=eval_result.judge_reasoning,
            feasibility_score=feasibility_score,
            verification_status=verification_status,
        )

        # 7. If KEEP: add to graph + optional refinement
        if status == "keep" and self._graph is not None:
            add_finding_to_graph(
                self._graph, finding_id=finding_id,
                claim_text=invention.claim,
                evidence_nodes=invention.evidence_nodes,
                category=invention.category,
                composite_score=eval_result.composite_score,
                agent_role="inventor", save_path=self._graph_path,
            )

        if status == "discard":
            reason_parts = []
            if eval_result.hallucination_flag:
                reason_parts.append("hallucination")
            if eval_result.composite_score < 0.4:
                reason_parts.append(f"low score ({eval_result.composite_score:.2f})")
            self._store.discard_finding(
                finding_id,
                reason="; ".join(reason_parts) if reason_parts else "below threshold",
            )

        self._total_tokens_in += total_tokens_in
        self._total_tokens_out += total_tokens_out

        return CycleResult(
            cycle_id=self._cycle_count, finding_id=finding_id,
            agent_role="inventor", claim_text=invention.claim,
            status=status, composite_score=eval_result.composite_score,
            provenance_pass=prov_result.provenance_pass if hasattr(prov_result, 'provenance_pass') else False,
            hallucination_flag=eval_result.hallucination_flag,
            tokens_in=total_tokens_in, tokens_out=total_tokens_out,
            duration_seconds=time.monotonic() - cycle_start,
            evaluation=eval_result,
        )

    def _build_invention_context(self, history: dict[str, Any]) -> dict[str, Any]:
        """Build context for the inventor agent — gap identification."""
        god_nodes_list = []
        state_of_art = "No graph available."

        if self._graph is not None:
            god_nodes_list = extract_god_nodes(self._graph, top_n=5)
            # Summarize state of art from graph
            labels = [n.get("label", "") for n in god_nodes_list]
            state_of_art = f"Key concepts in the corpus: {', '.join(labels)}"

        return {
            "god_nodes": god_nodes_list,
            "gap_description": "Identify sparse regions and missing connections in the knowledge graph.",
            "state_of_art_summary": state_of_art,
            "dead_ends": history.get("dead_ends", []),
            "lessons": history.get("lessons", []),
            "community_a_summary": "",
            "community_b_summary": "",
            "recent_findings": history.get("keep_findings", []),
        }

    # ------------------------------------------------------------------
    # Self-improvement lessons
    # ------------------------------------------------------------------

    def _maybe_save_lesson(
        self,
        finding_id: str,
        agent_role: str,
        trigger_dim: str,
        trigger_score: float,
        eval_result: EvaluationResult | None = None,
    ) -> None:
        """Save a lesson if the failure pattern warrants it."""
        if trigger_dim == "evidence_score" and trigger_score < 0.3:
            self._store.save_lesson(
                lesson_text="Agent cited non-existent nodes. Verify node existence before citing.",
                finding_id=finding_id,
                agent_role=agent_role,
                trigger_pattern="evidence_score < 0.3",
            )
        elif trigger_dim == "composite" and trigger_score < 0.2:
            novelty = (eval_result.dimension_scores.get("novelty", 0)
                       if eval_result else 0)
            if novelty < 0.2:
                self._store.save_lesson(
                    lesson_text="Finding was trivially obvious. Require cross-community connections.",
                    finding_id=finding_id,
                    agent_role=agent_role,
                    trigger_pattern="novelty_score < 0.2",
                )

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    async def run(
        self,
        max_cycles: int | None = None,
        single: bool = False,
        focus: str | None = None,
    ) -> list[CycleResult]:
        """Run the research loop.

        Parameters
        ----------
        max_cycles : Stop after this many cycles. Defaults to config.
        single : Run exactly one cycle then stop.
        focus : Optional topic to constrain exploration.

        Returns
        -------
        List of CycleResult for all completed cycles.
        """
        if max_cycles is None:
            max_cycles = self.config.research.max_cycles
        if single:
            max_cycles = 1

        # Build graph if not already loaded
        if self._graph is None:
            if self._graph_path.exists():
                self._graph = load_graph(self._graph_path)
            else:
                await self.run_initial_extraction()

        # Setup signal handling for graceful stop
        self._stop_requested = False
        original_handler = signal.getsignal(signal.SIGINT)

        def _handle_sigint(signum, frame):
            self._stop_requested = True
            console.print("\n[yellow]Stop requested. Finishing current cycle...[/yellow]")

        try:
            signal.signal(signal.SIGINT, _handle_sigint)
        except (ValueError, OSError):
            # Can't set signal handler in non-main thread (e.g., tests)
            pass

        results: list[CycleResult] = []

        try:
            for i in range(max_cycles):
                if self._stop_requested:
                    break

                result = await self.run_one_cycle()
                results.append(result)
                self._print_cycle_result(result)

                if self._stop_requested:
                    break
        finally:
            try:
                signal.signal(signal.SIGINT, original_handler)
            except (ValueError, OSError):
                pass

        self._print_run_summary(results)
        return results

    # ------------------------------------------------------------------
    # Output formatting
    # ------------------------------------------------------------------

    def _print_cycle_result(self, result: CycleResult) -> None:
        """Print a single cycle result line."""
        status_icon = {"keep": "✓", "park": "◊", "discard": "✗"}.get(result.status, "?")
        status_color = {"keep": "green", "park": "yellow", "discard": "red"}.get(result.status, "white")

        claim_short = result.claim_text[:60] + ("..." if len(result.claim_text) > 60 else "")

        console.print(
            f"[{status_color}][{result.finding_id}][/{status_color}] "
            f"{result.agent_role} | \"{claim_short}\" | "
            f"[{status_color}]{result.status.upper()} {status_icon}[/{status_color}] | "
            f"{result.composite_score:.2f}"
        )

        if result.evaluation and result.evaluation.dimension_scores:
            scores = result.evaluation.dimension_scores
            score_parts = [f"{k}={v:.2f}" for k, v in scores.items()]
            console.print(f"  {' '.join(score_parts)}")

        console.print(
            f"  provenance: {'pass' if result.provenance_pass else 'fail'} | "
            f"hallucination: {str(result.hallucination_flag).lower()}"
        )
        console.print(
            f"  tokens: in={result.tokens_in:,} out={result.tokens_out:,} | "
            f"duration: {result.duration_seconds:.1f}s"
        )

    def _print_run_summary(self, results: list[CycleResult]) -> None:
        """Print end-of-run summary."""
        if not results:
            console.print("[yellow]No cycles completed.[/yellow]")
            return

        counts = {"keep": 0, "park": 0, "discard": 0}
        scores = []
        hallucinations = 0
        prov_failures = 0

        for r in results:
            counts[r.status] = counts.get(r.status, 0) + 1
            scores.append(r.composite_score)
            if r.hallucination_flag:
                hallucinations += 1
            if not r.provenance_pass:
                prov_failures += 1

        console.print("\n[bold]Research complete.[/bold]")
        console.print(
            f"  cycles={len(results)} "
            f"kept={counts['keep']} parked={counts['park']} discarded={counts['discard']}"
        )
        if scores:
            console.print(
                f"  avg_composite={sum(scores)/len(scores):.2f} "
                f"best={max(scores):.2f} worst={min(scores):.2f}"
            )
        console.print(
            f"  hallucinations_caught={hallucinations} "
            f"provenance_failures={prov_failures}"
        )
        console.print(
            f"  total_tokens: in={self._total_tokens_in:,} "
            f"out={self._total_tokens_out:,}"
        )

    # ------------------------------------------------------------------
    # Query helpers (for CLI)
    # ------------------------------------------------------------------

    @property
    def store(self) -> ResearchStore:
        return self._store

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    @property
    def total_tokens_in(self) -> int:
        return self._total_tokens_in

    @property
    def total_tokens_out(self) -> int:
        return self._total_tokens_out
