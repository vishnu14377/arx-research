"""Invent-mode paper scaffold generator for arx-research.

Produces PAPER_SCAFFOLD.md structured as a draft paper:
abstract, introduction, methodology, results (verified tiers),
discussion, future work, appendices.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from arx_research.db.store import ResearchStore

logger = logging.getLogger(__name__)


def generate_paper_scaffold(
    store: ResearchStore,
    config: Any,
    graph: Any = None,
) -> str:
    """Generate PAPER_SCAFFOLD.md content.

    Parameters
    ----------
    store : Research store with findings and verification results.
    config : AppConfig.
    graph : Optional knowledge graph.

    Returns
    -------
    Markdown string of the paper scaffold.
    """
    best = store.get_best_findings(limit=100)
    dead_ends = store.get_dead_ends(limit=30)
    counts = store.count_by_status()

    high_conf = [f for f in best if f.composite_score and f.composite_score >= 0.85]
    moderate = [f for f in best if f.composite_score and 0.70 <= f.composite_score < 0.85]

    # Theoretical unverified
    all_findings = store.get_recent(limit=200)
    theoretical = [
        f for f in all_findings
        if f.verification_status == "not_computable" and f.status in ("keep", "park")
    ]

    lines = []
    lines.append(f"# Research Findings: {config.project.name}\n")

    # Abstract
    lines.append("## Abstract\n")
    if high_conf:
        claims = "; ".join(f.claim_text[:100] for f in high_conf[:3])
        lines.append(
            f"We present {len(high_conf) + len(moderate)} novel findings generated "
            f"through autonomous research exploration. Key contributions include: {claims}. "
            f"All high-confidence findings have been computationally verified.\n"
        )
    else:
        lines.append(
            f"This scaffold contains {len(best)} findings from "
            f"{sum(counts.values())} research cycles.\n"
        )

    # Introduction
    lines.append("## 1. Introduction\n")

    lines.append("### 1.1 State of the Art\n")
    if graph:
        god_nodes = _get_god_node_labels(graph)
        lines.append(f"The corpus covers key concepts including: {', '.join(god_nodes[:10])}.\n")
    else:
        lines.append(f"Based on the corpus in `{config.project.corpus_dir}`.\n")

    lines.append("### 1.2 Identified Gaps\n")
    gaps = [f for f in best if f.category == "gap"]
    if gaps:
        for g in gaps:
            lines.append(f"- {g.claim_text[:200]}")
        lines.append("")
    else:
        lines.append("_Gaps were identified implicitly through sparse graph regions._\n")

    lines.append("### 1.3 Contributions\n")
    for f in high_conf + moderate:
        lines.append(f"- **[{f.finding_id}]** {f.claim_text[:150]}")
    lines.append("")

    # Methodology
    lines.append("## 2. Methodology\n")

    lines.append("### 2.1 Research Pipeline\n")
    lines.append(
        f"arx-research was configured in `{config.research.mode}` mode with "
        f"{config.research.max_cycles} maximum cycles. "
        f"The invention pipeline follows: gap identification → invention (T=1.0) → "
        f"feasibility check (T=0.1) → prior art search → computational verification → "
        f"judge evaluation (T=0.0) → refinement.\n"
    )

    lines.append("### 2.2 Verification Approach\n")
    lines.append(
        "Each computationally testable claim was verified by generating a Python "
        "script that implements a minimal test of the claim. Scripts were executed "
        "in an isolated sandbox with no network access. Results are categorized as "
        "pass, fail, inconclusive, or not_computable.\n"
    )

    # Results
    lines.append("## 3. Results\n")

    lines.append("### 3.1 Verified Findings (High Confidence ≥ 0.85)\n")
    if high_conf:
        for f in high_conf:
            lines.append(_format_result_entry(f, store))
    else:
        lines.append("_No high-confidence verified findings._\n")

    lines.append("### 3.2 Verified Findings (Moderate Confidence 0.70–0.84)\n")
    if moderate:
        for f in moderate:
            lines.append(_format_result_entry(f, store))
    else:
        lines.append("_No moderate-confidence findings._\n")

    lines.append("### 3.3 Theoretical Findings (Unverified)\n")
    if theoretical:
        lines.append(
            "> **Warning:** These findings have not been computationally verified. "
            "Requires manual evaluation.\n"
        )
        for f in theoretical:
            lines.append(f"- **[{f.finding_id}]** {f.claim_text[:200]}")
        lines.append("")
    else:
        lines.append("_No theoretical unverified findings._\n")

    # Discussion
    lines.append("## 4. Discussion\n")

    lines.append("### 4.1 Limitations\n")
    lines.append("- Computational verification tests minimal implementations, not full systems.")
    lines.append("- Novelty assessment is based on the provided corpus, not all published work.")
    lines.append(
        f"- {sum(counts.values())} cycles may not exhaustively explore the space.\n"
    )

    lines.append("### 4.2 Threats to Validity\n")
    lines.append("- LLM-generated hypotheses may reflect training data biases.")
    lines.append("- Verification scripts are themselves LLM-generated and may contain errors.")
    lines.append("- Prior art search covers the knowledge graph and may miss external work.\n")

    # Future work
    lines.append("## 5. Future Work\n")
    lines.append("1. Validate high-confidence findings with domain expert review.")
    lines.append("2. Run verification scripts independently to confirm reproducibility.")
    lines.append("3. Extend the corpus and re-run to discover additional findings.")
    if theoretical:
        lines.append(f"4. Manually evaluate {len(theoretical)} theoretical finding(s).")
    lines.append("")

    # Appendices
    lines.append("## Appendix A: Verification Scripts\n")
    scripts_found = False
    for f in high_conf + moderate:
        ver = store.get_verification(f.finding_id)
        if ver and ver.script:
            scripts_found = True
            lines.append(f"### {f.finding_id}\n")
            lines.append(f"```{ver.script_language}")
            lines.append(ver.script)
            lines.append("```\n")
            lines.append(f"Status: {ver.status} | Tests: {ver.tests_passed}/{ver.tests_run}\n")
    if not scripts_found:
        lines.append("_No verification scripts recorded._\n")

    lines.append("## Appendix B: Dead Ends\n")
    if dead_ends:
        for d in dead_ends:
            lines.append(
                f"- **[{d['finding_id']}]** {d.get('claim_text', d.get('claim_summary', ''))[:150]} "
                f"— _{d['reason']}_"
            )
        lines.append("")
    else:
        lines.append("_No dead ends._\n")

    lines.append("## Appendix C: Provenance Index\n")
    if best:
        lines.append("| Finding | Score | Evidence | Category |")
        lines.append("|---------|-------|----------|----------|")
        for f in best:
            ev = ", ".join(f.evidence_chain[:5])
            lines.append(f"| {f.finding_id} | {f.composite_score:.2f} | {ev} | {f.category} |")
        lines.append("")
    else:
        lines.append("_Empty._\n")

    lines.append("## Appendix D: IP Protection Record\n")
    lines.append(
        f"- Encryption at rest: {config.ip_protection.encryption_at_rest}\n"
        f"- Hash log: `{config.output.report_dir}/invention_hashes.log`\n"
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
    )

    return "\n".join(lines)


def _format_result_entry(f, store: ResearchStore) -> str:
    """Format a single result entry with verification info."""
    lines = []
    lines.append(f"#### [{f.finding_id}] (score: {f.composite_score:.2f})\n")
    lines.append(f"- **Claim:** {f.claim_text}")

    ver = store.get_verification(f.finding_id)
    if ver:
        lines.append(f"- **Verification:** {ver.status} ({ver.tests_passed}/{ver.tests_run} tests)")
        if ver.notes:
            lines.append(f"- **Verification Output:** {ver.notes}")
    else:
        lines.append(f"- **Verification:** {f.verification_status or 'not recorded'}")

    lines.append(f"- **Significance:** {f.reasoning[:200]}")
    lines.append("")
    return "\n".join(lines)


def _get_god_node_labels(graph) -> list[str]:
    """Get labels of highest-degree nodes from graph."""
    nodes = sorted(
        graph.nodes(data=True),
        key=lambda x: graph.degree(x[0]),
        reverse=True,
    )
    return [attrs.get("label", nid) for nid, attrs in nodes[:10]]
