"""Tests for arx_research.db.store — SQLite store operations."""

from __future__ import annotations

from pathlib import Path

import pytest

from arx_research.db.store import ResearchStore, FindingRow, LessonRow, VerificationRow


# ---------------------------------------------------------------------------
# Finding CRUD
# ---------------------------------------------------------------------------

class TestFindingCRUD:
    def test_create_finding(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1,
            agent_role="explorer",
            claim_text="Test claim",
            evidence_chain=["n1", "n2"],
            reasoning="Test reasoning",
            category="connection",
        )
        assert fid == "f-0001"

    def test_create_increments_id(self, store: ResearchStore) -> None:
        f1 = store.create_finding(cycle_id=1, agent_role="explorer", claim_text="A")
        f2 = store.create_finding(cycle_id=2, agent_role="critic", claim_text="B")
        assert f1 == "f-0001"
        assert f2 == "f-0002"

    def test_get_finding(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1,
            agent_role="explorer",
            claim_text="Test claim",
            evidence_chain=["n1"],
            category="gap",
        )
        finding = store.get_finding(fid)
        assert finding is not None
        assert isinstance(finding, FindingRow)
        assert finding.finding_id == fid
        assert finding.agent_role == "explorer"
        assert finding.claim_text == "Test claim"
        assert finding.evidence_chain == ["n1"]
        assert finding.category == "gap"
        assert finding.status == "pending"

    def test_get_finding_not_found(self, store: ResearchStore) -> None:
        assert store.get_finding("f-9999") is None

    def test_complete_finding(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1, agent_role="explorer", claim_text="Test"
        )
        store.complete_finding(
            fid,
            status="keep",
            novelty_score=0.9,
            evidence_score=0.8,
            significance_score=0.7,
            clarity_score=0.6,
            surprise_score=0.5,
            composite_score=0.75,
            provenance_check="pass",
            judge_reasoning="Good finding",
        )
        finding = store.get_finding(fid)
        assert finding is not None
        assert finding.status == "keep"
        assert finding.novelty_score == 0.9
        assert finding.composite_score == 0.75
        assert finding.provenance_check == "pass"

    def test_discard_finding(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1, agent_role="explorer", claim_text="Bad claim"
        )
        store.discard_finding(fid, reason="Trivially obvious")
        finding = store.get_finding(fid)
        assert finding is not None
        assert finding.status == "discard"

        dead_ends = store.get_dead_ends()
        assert len(dead_ends) == 1
        assert dead_ends[0]["finding_id"] == fid
        assert dead_ends[0]["reason"] == "Trivially obvious"

    def test_discard_nonexistent_finding(self, store: ResearchStore) -> None:
        """Discarding a nonexistent finding should not raise."""
        store.discard_finding("f-9999", reason="test")

    def test_hallucination_flag_stored(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1, agent_role="explorer", claim_text="Hallucinated"
        )
        store.complete_finding(
            fid, status="discard", hallucination_flag=True, composite_score=0.3,
        )
        finding = store.get_finding(fid)
        assert finding is not None
        assert finding.hallucination_flag is True

    def test_json_fields_parsed(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1,
            agent_role="synthesizer",
            claim_text="Synthesis",
            evidence_chain=["n10", "n20", "n30"],
            related_findings=["f-0001", "f-0002"],
        )
        finding = store.get_finding(fid)
        assert finding is not None
        assert isinstance(finding.evidence_chain, list)
        assert finding.evidence_chain == ["n10", "n20", "n30"]
        assert isinstance(finding.related_findings, list)
        assert finding.related_findings == ["f-0001", "f-0002"]


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

class TestQueries:
    def test_get_recent(self, populated_store: ResearchStore) -> None:
        recent = populated_store.get_recent(limit=10)
        assert len(recent) == 3

    def test_get_recent_by_status(self, populated_store: ResearchStore) -> None:
        kept = populated_store.get_recent(status="keep")
        assert len(kept) == 1
        assert kept[0].status == "keep"

    def test_get_best_findings(self, populated_store: ResearchStore) -> None:
        best = populated_store.get_best_findings()
        assert len(best) == 1  # only one kept finding
        assert best[0].composite_score == 0.85

    def test_get_dead_ends(self, populated_store: ResearchStore) -> None:
        dead = populated_store.get_dead_ends()
        assert len(dead) == 1
        assert "Trivially obvious" in dead[0]["reason"]

    def test_get_by_category(self, populated_store: ResearchStore) -> None:
        connections = populated_store.get_by_category("connection")
        assert len(connections) == 2  # f-0001 and f-0003

    def test_count_by_status(self, populated_store: ResearchStore) -> None:
        counts = populated_store.count_by_status()
        assert counts.get("keep", 0) == 1
        assert counts.get("park", 0) == 1
        assert counts.get("discard", 0) == 1


# ---------------------------------------------------------------------------
# FTS search
# ---------------------------------------------------------------------------

class TestFTSSearch:
    def test_search_by_keyword(self, populated_store: ResearchStore) -> None:
        results = populated_store.search_findings("GraphRAG")
        assert len(results) >= 1
        assert any("GraphRAG" in r.claim_text for r in results)

    def test_search_by_category(self, populated_store: ResearchStore) -> None:
        results = populated_store.search_findings("gap")
        assert len(results) >= 1

    def test_search_no_results(self, populated_store: ResearchStore) -> None:
        results = populated_store.search_findings("quantumfluxxyzabc")
        assert len(results) == 0


# ---------------------------------------------------------------------------
# Lessons
# ---------------------------------------------------------------------------

class TestLessons:
    def test_save_and_get_lesson(self, store: ResearchStore) -> None:
        lid = store.save_lesson(
            lesson_text="Do not cite nonexistent nodes",
            agent_role="explorer",
            trigger_pattern="evidence_score < 0.3",
        )
        assert isinstance(lid, int)

        lessons = store.get_lessons()
        assert len(lessons) == 1
        assert lessons[0].lesson_text == "Do not cite nonexistent nodes"
        assert lessons[0].agent_role == "explorer"

    def test_get_lessons_by_role(self, store: ResearchStore) -> None:
        store.save_lesson(lesson_text="Lesson A", agent_role="explorer")
        store.save_lesson(lesson_text="Lesson B", agent_role="critic")
        store.save_lesson(lesson_text="Lesson C", agent_role="explorer")

        explorer_lessons = store.get_lessons(agent_role="explorer")
        assert len(explorer_lessons) == 2

        critic_lessons = store.get_lessons(agent_role="critic")
        assert len(critic_lessons) == 1

    def test_lesson_with_finding_id(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1, agent_role="explorer", claim_text="Test"
        )
        lid = store.save_lesson(
            lesson_text="Bad evidence",
            finding_id=fid,
            agent_role="explorer",
        )
        lessons = store.get_lessons()
        assert lessons[0].finding_id == fid


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

class TestVerification:
    def test_save_and_get_verification(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1, agent_role="inventor", claim_text="Novel algorithm"
        )
        vid = store.save_verification(
            finding_id=fid,
            verification_type="algorithmic",
            script_language="python",
            script="import numpy as np\nprint('PASS')",
            script_sha256="abc123",
            execution_time_seconds=2.5,
            exit_code=0,
            stdout="PASS",
            status="pass",
            tests_run=3,
            tests_passed=3,
            tests_failed=0,
            notes="All tests passed",
            figures=["fig1.png", "fig2.png"],
        )
        assert vid == "v-0001"

        v = store.get_verification(fid)
        assert v is not None
        assert isinstance(v, VerificationRow)
        assert v.status == "pass"
        assert v.tests_run == 3
        assert v.tests_passed == 3
        assert v.figures == ["fig1.png", "fig2.png"]
        assert v.execution_time_seconds == 2.5

    def test_get_verification_not_found(self, store: ResearchStore) -> None:
        assert store.get_verification("f-9999") is None


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

class TestProvenance:
    def test_save_provenance(self, store: ResearchStore) -> None:
        fid = store.create_finding(
            cycle_id=1, agent_role="explorer", claim_text="Test"
        )
        store.save_provenance(
            fid, node_id="node_42", source_file="paper1.md",
            node_content="Some content", valid=True,
        )
        # Verify by direct query
        row = store._conn.execute(
            "SELECT * FROM provenance WHERE finding_id = ?", (fid,)
        ).fetchone()
        assert row is not None
        assert row["node_id"] == "node_42"
        assert row["valid"] == 1


# ---------------------------------------------------------------------------
# Config snapshots
# ---------------------------------------------------------------------------

class TestConfigSnapshot:
    def test_save_config_snapshot(self, store: ResearchStore) -> None:
        store.save_config_snapshot('{"project": {"name": "test"}}')
        row = store._conn.execute(
            "SELECT * FROM config_snapshots"
        ).fetchone()
        assert row is not None
        assert '"test"' in row["config_json"]


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

class TestDatabaseSetup:
    def test_wal_mode(self, store: ResearchStore) -> None:
        mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"

    def test_foreign_keys_on(self, store: ResearchStore) -> None:
        fk = store._conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1

    def test_fts_table_exists(self, store: ResearchStore) -> None:
        tables = store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='findings_fts'"
        ).fetchone()
        assert tables is not None
