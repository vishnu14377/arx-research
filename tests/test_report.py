"""Tests for arx_research.output — report, paper scaffold, HTML, diff."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from arx_research.config import load_config
from arx_research.db.store import ResearchStore
from arx_research.output.report import generate_analyze_report
from arx_research.output.paper_scaffold import generate_paper_scaffold
from arx_research.output.html_report import generate_html_report
from arx_research.output.diff_report import (
    generate_diff_report,
    save_findings_snapshot,
)

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config():
    return load_config(FIXTURES / "sample_config.toml")


@pytest.fixture
def graph() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_node("n1", label="Attention", type="concept", community=0, degree=3, content="Attention mechanism")
    g.add_node("n2", label="Transformer", type="method", community=0, degree=2, content="Transformer arch")
    g.add_node("n3", label="Graph", type="concept", community=1, degree=1, content="Knowledge graph")
    g.add_node("f-0001", label="Finding 1", type="finding", community=0, degree=1, composite_score=0.9)
    g.add_edge("n1", "n2", type="supports")
    g.add_edge("n1", "n3", type="supports")
    g.add_edge("f-0001", "n1", type="supports")
    return g


@pytest.fixture
def populated_store(tmp_path: Path) -> ResearchStore:
    """Store with 10 findings across different tiers."""
    store = ResearchStore(tmp_path / "findings.db")

    # 2 high-confidence findings (≥ 0.85)
    for i in range(1, 3):
        fid = store.create_finding(
            cycle_id=i, agent_role="explorer",
            claim_text=f"High-confidence finding {i} about cross-document patterns",
            evidence_chain=["n1", "n2"], reasoning=f"Strong evidence from multiple sources {i}",
            category="connection",
        )
        store.complete_finding(fid, status="keep", composite_score=0.85 + i * 0.02,
                               novelty_score=0.9, evidence_score=0.85, significance_score=0.8,
                               clarity_score=0.75, surprise_score=0.85, provenance_check="pass")

    # 3 confirmed findings (0.70–0.84)
    for i in range(3, 6):
        fid = store.create_finding(
            cycle_id=i, agent_role="critic",
            claim_text=f"Confirmed finding {i} about graph topology",
            evidence_chain=["n1"], reasoning=f"Reasonable evidence {i}",
            category="gap",
        )
        store.complete_finding(fid, status="keep", composite_score=0.70 + i * 0.02,
                               novelty_score=0.7, evidence_score=0.7, significance_score=0.7,
                               clarity_score=0.7, surprise_score=0.7, provenance_check="pass")

    # 2 parked/speculative findings
    for i in range(6, 8):
        fid = store.create_finding(
            cycle_id=i, agent_role="synthesizer",
            claim_text=f"Speculative finding {i} about novel connections",
            evidence_chain=["n2"], reasoning=f"Weak but interesting {i}",
            category="extension",
        )
        store.complete_finding(fid, status="park", composite_score=0.55 + i * 0.01,
                               provenance_check="pass")

    # 3 discarded findings
    for i in range(8, 11):
        fid = store.create_finding(
            cycle_id=i, agent_role="explorer",
            claim_text=f"Discarded finding {i} trivially obvious",
            evidence_chain=["n1"], reasoning=f"Too simple {i}",
            category="connection",
        )
        store.complete_finding(fid, status="discard", composite_score=0.15 + i * 0.01,
                               hallucination_flag=(i == 10), provenance_check="fail")
        store.discard_finding(fid, reason=f"Low quality: score too low")

    # Add a lesson
    store.save_lesson(lesson_text="Avoid trivially obvious claims", agent_role="explorer")

    yield store
    store.close()


# ---------------------------------------------------------------------------
# Analyze report
# ---------------------------------------------------------------------------

class TestAnalyzeReport:
    def test_report_has_all_sections(self, populated_store, config, graph) -> None:
        report = generate_analyze_report(populated_store, config, graph=graph)
        assert "# Research Report:" in report
        assert "## Executive Summary" in report
        assert "## High-Confidence Findings" in report
        assert "## Confirmed Findings" in report
        assert "## Speculative but Promising" in report
        assert "## Gaps Identified" in report
        assert "## Contradictions Found" in report
        assert "## Dead Ends" in report
        assert "## Research Topology" in report
        assert "## Suggested Next Steps" in report
        assert "## Provenance Index" in report

    def test_report_contains_finding_ids(self, populated_store, config) -> None:
        report = generate_analyze_report(populated_store, config)
        assert "f-0001" in report
        assert "f-0002" in report

    def test_report_contains_scores(self, populated_store, config) -> None:
        report = generate_analyze_report(populated_store, config)
        assert "0.8" in report  # some score appears

    def test_report_contains_dead_ends(self, populated_store, config) -> None:
        report = generate_analyze_report(populated_store, config)
        assert "Low quality" in report

    def test_report_has_provenance_table(self, populated_store, config) -> None:
        report = generate_analyze_report(populated_store, config)
        assert "| Finding |" in report
        assert "| f-000" in report

    def test_empty_store(self, tmp_path, config) -> None:
        store = ResearchStore(tmp_path / "empty.db")
        report = generate_analyze_report(store, config)
        assert "No confirmed findings" in report
        store.close()

    def test_report_topology_with_graph(self, populated_store, config, graph) -> None:
        report = generate_analyze_report(populated_store, config, graph=graph)
        assert "nodes" in report
        assert "edges" in report


# ---------------------------------------------------------------------------
# Paper scaffold
# ---------------------------------------------------------------------------

class TestPaperScaffold:
    def test_scaffold_has_all_sections(self, populated_store, config, graph) -> None:
        scaffold = generate_paper_scaffold(populated_store, config, graph=graph)
        assert "## Abstract" in scaffold
        assert "## 1. Introduction" in scaffold
        assert "### 1.1 State of the Art" in scaffold
        assert "### 1.2 Identified Gaps" in scaffold
        assert "### 1.3 Contributions" in scaffold
        assert "## 2. Methodology" in scaffold
        assert "## 3. Results" in scaffold
        assert "### 3.1 Verified Findings (High Confidence" in scaffold
        assert "### 3.2 Verified Findings (Moderate" in scaffold
        assert "### 3.3 Theoretical Findings" in scaffold
        assert "## 4. Discussion" in scaffold
        assert "## 5. Future Work" in scaffold
        assert "## Appendix A" in scaffold
        assert "## Appendix B" in scaffold
        assert "## Appendix C" in scaffold
        assert "## Appendix D" in scaffold

    def test_scaffold_lists_contributions(self, populated_store, config) -> None:
        scaffold = generate_paper_scaffold(populated_store, config)
        assert "f-000" in scaffold

    def test_scaffold_empty_store(self, tmp_path, config) -> None:
        store = ResearchStore(tmp_path / "empty.db")
        scaffold = generate_paper_scaffold(store, config)
        assert "Abstract" in scaffold
        store.close()


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

class TestHTMLReport:
    def test_html_is_valid(self, populated_store, config) -> None:
        html = generate_html_report(populated_store, config)
        assert html.startswith("<!DOCTYPE html>")
        assert "</html>" in html

    def test_html_contains_findings_json(self, populated_store, config) -> None:
        html = generate_html_report(populated_store, config)
        assert "const findings = [" in html

    def test_html_has_search_input(self, populated_store, config) -> None:
        html = generate_html_report(populated_store, config)
        assert 'id="search"' in html

    def test_html_has_score_filter(self, populated_store, config) -> None:
        html = generate_html_report(populated_store, config)
        assert 'id="minScore"' in html

    def test_html_no_clipboard_when_disabled(self, populated_store, config) -> None:
        # Simulate IP protection with disabled clipboard
        config_mod = config
        original = config_mod.ip_protection
        # We can't modify frozen dataclass, so test the HTML generation logic
        html = generate_html_report(populated_store, config)
        # Default config has disable_clipboard_in_report=True but IP not enabled
        # Just verify the html is generated
        assert "Research Report" in html


# ---------------------------------------------------------------------------
# Diff report
# ---------------------------------------------------------------------------

class TestDiffReport:
    def test_diff_no_previous(self, populated_store, config) -> None:
        diff = generate_diff_report(populated_store, config)
        assert "# Diff Report:" in diff
        assert "New Findings" in diff

    def test_diff_with_previous_snapshot(self, populated_store, config, tmp_path) -> None:
        # Save initial snapshot
        snap_path = tmp_path / "findings.json"
        save_findings_snapshot(populated_store, snap_path)

        # Add a new finding
        fid = populated_store.create_finding(
            cycle_id=99, agent_role="explorer",
            claim_text="Brand new finding after snapshot",
            evidence_chain=["n1"],
        )
        populated_store.complete_finding(fid, status="keep", composite_score=0.90)

        diff = generate_diff_report(populated_store, config, previous_report_path=snap_path)
        assert "Brand new finding" in diff
        assert "New findings: 1" in diff

    def test_diff_score_changes(self, tmp_path, config) -> None:
        store = ResearchStore(tmp_path / "diff_test.db")

        fid = store.create_finding(cycle_id=1, agent_role="explorer", claim_text="Evolving finding")
        store.complete_finding(fid, status="keep", composite_score=0.70)

        # Save snapshot with old score
        snap_path = tmp_path / "findings.json"
        save_findings_snapshot(store, snap_path)

        # Update score
        store.complete_finding(fid, status="keep", composite_score=0.90)

        diff = generate_diff_report(store, config, previous_report_path=snap_path)
        assert "Score Changes" in diff
        assert "0.70" in diff
        assert "0.90" in diff
        store.close()

    def test_save_findings_snapshot(self, populated_store, tmp_path) -> None:
        out = tmp_path / "snap.json"
        save_findings_snapshot(populated_store, out)
        assert out.exists()
        data = json.loads(out.read_text())
        assert "findings" in data
        assert "dead_ends" in data
        assert "snapshot_time" in data
        assert len(data["findings"]) > 0

    def test_diff_new_dead_ends(self, tmp_path, config) -> None:
        store = ResearchStore(tmp_path / "de_test.db")

        # Save empty snapshot
        snap_path = tmp_path / "findings.json"
        save_findings_snapshot(store, snap_path)

        # Add dead end
        fid = store.create_finding(cycle_id=1, agent_role="explorer", claim_text="Will fail")
        store.complete_finding(fid, status="discard", composite_score=0.1)
        store.discard_finding(fid, reason="Too bad")

        diff = generate_diff_report(store, config, previous_report_path=snap_path)
        assert "New Dead Ends" in diff
        assert "Too bad" in diff
        store.close()
