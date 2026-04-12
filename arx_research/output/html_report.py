"""Interactive HTML report generator for arx-research.

Produces report.html with:
- Click findings to expand details
- Filter by score
- Search findings
- View provenance chains
- Optional: disabled clipboard if IP protection enabled
"""

from __future__ import annotations

import html
import json
import logging
from typing import Any

from arx_research.db.store import ResearchStore

logger = logging.getLogger(__name__)


def generate_html_report(
    store: ResearchStore,
    config: Any,
    graph: Any = None,
) -> str:
    """Generate an interactive HTML report.

    Parameters
    ----------
    store : Research store.
    config : AppConfig.
    graph : Optional graph.

    Returns
    -------
    HTML string.
    """
    best = store.get_best_findings(limit=200)
    parked = store.get_recent(limit=50, status="park")
    dead_ends = store.get_dead_ends(limit=30)
    counts = store.count_by_status()

    disable_clipboard = getattr(
        config.ip_protection, "disable_clipboard_in_report", False
    )

    findings_json = json.dumps([
        {
            "id": f.finding_id,
            "score": f.composite_score,
            "agent": f.agent_role,
            "category": f.category,
            "claim": f.claim_text,
            "reasoning": f.reasoning,
            "evidence": f.evidence_chain,
            "status": f.status,
            "provenance": f.provenance_check,
            "hallucination": f.hallucination_flag,
        }
        for f in best + parked
    ])

    no_copy_css = "user-select: none; -webkit-user-select: none;" if disable_clipboard else ""
    no_copy_js = "document.addEventListener('copy', e => e.preventDefault());" if disable_clipboard else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Research Report: {html.escape(config.project.name)}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #f8f9fa; color: #212529; padding: 2rem; {no_copy_css} }}
  h1 {{ margin-bottom: 0.5rem; }}
  .stats {{ color: #6c757d; margin-bottom: 1.5rem; }}
  .controls {{ margin-bottom: 1.5rem; display: flex; gap: 1rem; flex-wrap: wrap; }}
  input, select {{ padding: 0.5rem; border: 1px solid #dee2e6; border-radius: 4px; font-size: 0.9rem; }}
  input[type=text] {{ width: 300px; }}
  .finding {{ background: #fff; border: 1px solid #dee2e6; border-radius: 8px;
              padding: 1rem; margin-bottom: 0.75rem; cursor: pointer; transition: box-shadow 0.2s; }}
  .finding:hover {{ box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
  .finding.keep {{ border-left: 4px solid #28a745; }}
  .finding.park {{ border-left: 4px solid #ffc107; }}
  .finding.discard {{ border-left: 4px solid #dc3545; }}
  .finding-header {{ display: flex; justify-content: space-between; align-items: center; }}
  .finding-id {{ font-weight: 600; color: #0d6efd; }}
  .finding-score {{ font-weight: 700; font-size: 1.1rem; }}
  .finding-claim {{ margin-top: 0.5rem; color: #495057; }}
  .finding-details {{ display: none; margin-top: 1rem; padding-top: 1rem; border-top: 1px solid #e9ecef; }}
  .finding.open .finding-details {{ display: block; }}
  .detail-row {{ margin-bottom: 0.5rem; }}
  .detail-label {{ font-weight: 600; color: #6c757d; font-size: 0.85rem; text-transform: uppercase; }}
  .badge {{ display: inline-block; padding: 0.2rem 0.5rem; border-radius: 4px;
            font-size: 0.75rem; font-weight: 600; }}
  .badge-keep {{ background: #d4edda; color: #155724; }}
  .badge-park {{ background: #fff3cd; color: #856404; }}
  .hidden {{ display: none; }}
</style>
</head>
<body>
<h1>Research Report: {html.escape(config.project.name)}</h1>
<div class="stats">
  Mode: {config.research.mode} |
  Findings: {sum(counts.values())} total
  (kept: {counts.get('keep', 0)},
   parked: {counts.get('park', 0)},
   discarded: {counts.get('discard', 0)})
</div>

<div class="controls">
  <input type="text" id="search" placeholder="Search findings..." oninput="filterFindings()">
  <select id="minScore" onchange="filterFindings()">
    <option value="0">All scores</option>
    <option value="0.5">Score ≥ 0.50</option>
    <option value="0.7">Score ≥ 0.70</option>
    <option value="0.85">Score ≥ 0.85</option>
  </select>
  <select id="statusFilter" onchange="filterFindings()">
    <option value="">All statuses</option>
    <option value="keep">Keep</option>
    <option value="park">Park</option>
  </select>
</div>

<div id="findings-container"></div>

<script>
{no_copy_js}
const findings = {findings_json};

function renderFindings(list) {{
  const container = document.getElementById('findings-container');
  container.innerHTML = '';
  if (list.length === 0) {{
    container.innerHTML = '<p style="color:#6c757d">No findings match your filters.</p>';
    return;
  }}
  list.forEach(f => {{
    const div = document.createElement('div');
    div.className = 'finding ' + f.status;
    div.onclick = () => div.classList.toggle('open');
    div.innerHTML = `
      <div class="finding-header">
        <span><span class="finding-id">${{f.id}}</span>
        <span class="badge badge-${{f.status}}">${{f.status.toUpperCase()}}</span>
        <span style="color:#6c757d;margin-left:0.5rem">${{f.agent}} · ${{f.category}}</span></span>
        <span class="finding-score">${{f.score ? f.score.toFixed(2) : '—'}}</span>
      </div>
      <div class="finding-claim">${{escapeHtml(f.claim.substring(0, 200))}}</div>
      <div class="finding-details">
        <div class="detail-row"><span class="detail-label">Full Claim</span><p>${{escapeHtml(f.claim)}}</p></div>
        <div class="detail-row"><span class="detail-label">Reasoning</span><p>${{escapeHtml(f.reasoning)}}</p></div>
        <div class="detail-row"><span class="detail-label">Evidence Nodes</span><p>${{f.evidence.join(', ')}}</p></div>
        <div class="detail-row"><span class="detail-label">Provenance</span><p>${{f.provenance || '—'}}</p></div>
      </div>
    `;
    container.appendChild(div);
  }});
}}

function filterFindings() {{
  const query = document.getElementById('search').value.toLowerCase();
  const minScore = parseFloat(document.getElementById('minScore').value);
  const status = document.getElementById('statusFilter').value;
  const filtered = findings.filter(f => {{
    if (query && !f.claim.toLowerCase().includes(query) && !f.id.toLowerCase().includes(query)) return false;
    if (f.score !== null && f.score < minScore) return false;
    if (status && f.status !== status) return false;
    return true;
  }});
  renderFindings(filtered);
}}

function escapeHtml(t) {{
  const d = document.createElement('div');
  d.textContent = t || '';
  return d.innerHTML;
}}

renderFindings(findings);
</script>
</body>
</html>"""
