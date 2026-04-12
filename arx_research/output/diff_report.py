"""Diff report generator for arx-research.

Compares current state against a previous report snapshot to show:
- New findings added
- Score changes
- New dead ends
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from arx_research.db.store import ResearchStore

logger = logging.getLogger(__name__)


def generate_diff_report(
    store: ResearchStore,
    config: Any,
    previous_report_path: str | Path | None = None,
) -> str:
    """Generate a diff report showing changes since last snapshot.

    Parameters
    ----------
    store : Current research store.
    config : AppConfig.
    previous_report_path : Path to a previous findings.json snapshot.
        If None, compares against empty state.

    Returns
    -------
    Markdown diff report.
    """
    current_findings = store.get_best_findings(limit=200)
    current_all = store.get_recent(limit=500)
    current_dead = store.get_dead_ends(limit=100)
    current_counts = store.count_by_status()

    # Load previous state
    prev_ids: set[str] = set()
    prev_scores: dict[str, float] = {}
    prev_dead_ids: set[str] = set()

    if previous_report_path:
        prev_path = Path(previous_report_path)
        if prev_path.exists():
            try:
                data = json.loads(prev_path.read_text())
                for f in data.get("findings", []):
                    fid = f.get("finding_id", "")
                    prev_ids.add(fid)
                    prev_scores[fid] = f.get("composite_score", 0)
                for d in data.get("dead_ends", []):
                    prev_dead_ids.add(d.get("finding_id", ""))
            except (json.JSONDecodeError, KeyError) as exc:
                logger.warning("Could not parse previous report: %s", exc)

    # Compute diffs
    current_ids = {f.finding_id for f in current_all}
    new_findings = [f for f in current_all if f.finding_id not in prev_ids]
    current_dead_ids = {d["finding_id"] for d in current_dead}
    new_dead_ends = [d for d in current_dead if d["finding_id"] not in prev_dead_ids]

    score_changes = []
    for f in current_findings:
        if f.finding_id in prev_scores:
            old = prev_scores[f.finding_id]
            new = f.composite_score or 0
            if abs(new - old) > 0.01:
                score_changes.append((f.finding_id, old, new))

    lines = []
    lines.append(f"# Diff Report: {config.project.name}\n")
    lines.append(f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append(f"**Previous findings:** {len(prev_ids)} | **Current:** {len(current_ids)}")
    lines.append("")

    # Summary
    lines.append("## Summary\n")
    lines.append(f"- New findings: {len(new_findings)}")
    lines.append(f"- Score changes: {len(score_changes)}")
    lines.append(f"- New dead ends: {len(new_dead_ends)}")
    lines.append(f"- Current totals: kept={current_counts.get('keep', 0)}, "
                 f"parked={current_counts.get('park', 0)}, "
                 f"discarded={current_counts.get('discard', 0)}")
    lines.append("")

    # New findings
    lines.append("## New Findings\n")
    if new_findings:
        for f in new_findings:
            score = f"{f.composite_score:.2f}" if f.composite_score else "—"
            lines.append(
                f"- **[{f.finding_id}]** ({f.status}, {score}) "
                f"{f.claim_text[:150]}"
            )
        lines.append("")
    else:
        lines.append("_No new findings since last report._\n")

    # Score changes
    lines.append("## Score Changes\n")
    if score_changes:
        lines.append("| Finding | Previous | Current | Change |")
        lines.append("|---------|----------|---------|--------|")
        for fid, old, new in score_changes:
            delta = new - old
            arrow = "↑" if delta > 0 else "↓"
            lines.append(f"| {fid} | {old:.2f} | {new:.2f} | {arrow} {abs(delta):.2f} |")
        lines.append("")
    else:
        lines.append("_No score changes._\n")

    # New dead ends
    lines.append("## New Dead Ends\n")
    if new_dead_ends:
        for d in new_dead_ends:
            lines.append(
                f"- **[{d['finding_id']}]** ({d['agent_role']}) "
                f"{d.get('claim_text', d.get('claim_summary', ''))[:120]} — "
                f"_{d['reason']}_"
            )
        lines.append("")
    else:
        lines.append("_No new dead ends._\n")

    return "\n".join(lines)


def save_findings_snapshot(store: ResearchStore, output_path: str | Path) -> None:
    """Save current findings as a JSON snapshot for future diffs.

    Parameters
    ----------
    store : Research store.
    output_path : Where to write findings.json.
    """
    findings = store.get_recent(limit=1000)
    dead_ends = store.get_dead_ends(limit=200)

    data = {
        "findings": [
            {
                "finding_id": f.finding_id,
                "status": f.status,
                "composite_score": f.composite_score,
                "claim_text": f.claim_text,
                "category": f.category,
            }
            for f in findings
        ],
        "dead_ends": [
            {"finding_id": d["finding_id"], "reason": d["reason"]}
            for d in dead_ends
        ],
        "snapshot_time": datetime.now(timezone.utc).isoformat(),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2))
