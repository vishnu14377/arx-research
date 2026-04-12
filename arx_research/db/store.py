"""SQLite-backed research store for arx-research.

Single connection, WAL mode, foreign keys ON.
All JSON fields (evidence_chain, scores) auto-parsed on read.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


@dataclass
class FindingRow:
    """A single finding record from the database."""
    finding_id: str
    cycle_id: int
    agent_role: str
    status: str
    claim_text: str
    evidence_chain: list[str]
    reasoning: str
    category: str
    related_findings: list[str]
    novelty_score: float | None
    evidence_score: float | None
    significance_score: float | None
    clarity_score: float | None
    surprise_score: float | None
    composite_score: float | None
    hallucination_flag: bool
    provenance_check: str
    parent_finding_id: str | None
    source_community: int | None
    judge_reasoning: str
    mechanism: str
    testable_prediction: str
    expected_result: str
    feasibility_score: float | None
    verification_status: str
    created_at: str


@dataclass
class LessonRow:
    """A lesson record from the database."""
    lesson_id: int
    finding_id: str | None
    agent_role: str
    lesson_text: str
    trigger_pattern: str
    created_at: str


@dataclass
class VerificationRow:
    """A verification result record."""
    verification_id: str
    finding_id: str
    verification_type: str
    script_language: str
    script: str
    script_sha256: str
    execution_time_seconds: float | None
    exit_code: int | None
    stdout: str
    stderr: str
    status: str
    tests_run: int
    tests_passed: int
    tests_failed: int
    notes: str
    figures: list[str]
    created_at: str


class ResearchStore:
    """SQLite store for research findings, evaluations, and lessons.

    Parameters
    ----------
    db_path : Path to the SQLite database file.
    encrypt_fn : Optional callable to encrypt text before INSERT.
    decrypt_fn : Optional callable to decrypt text after SELECT.
    """

    def __init__(
        self,
        db_path: str | Path,
        encrypt_fn: Any | None = None,
        decrypt_fn: Any | None = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._encrypt = encrypt_fn or (lambda x: x)
        self._decrypt = decrypt_fn or (lambda x: x)
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create tables from schema.sql if they don't exist."""
        schema = _SCHEMA_PATH.read_text()
        # Execute statements one at a time (executescript doesn't handle
        # PRAGMA well with transactions in all SQLite versions)
        self._conn.executescript(schema)

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # ------------------------------------------------------------------
    # Finding counter
    # ------------------------------------------------------------------

    def _next_finding_id(self) -> str:
        """Generate the next finding ID (f-0001, f-0002, ...)."""
        row = self._conn.execute(
            "SELECT COUNT(*) as cnt FROM findings"
        ).fetchone()
        n = row["cnt"] + 1
        return f"f-{n:04d}"

    def _next_verification_id(self) -> str:
        """Generate the next verification ID (v-0001, ...)."""
        row = self._conn.execute(
            "SELECT COUNT(*) as cnt FROM verification_results"
        ).fetchone()
        n = row["cnt"] + 1
        return f"v-{n:04d}"

    # ------------------------------------------------------------------
    # Findings CRUD
    # ------------------------------------------------------------------

    def create_finding(
        self,
        *,
        cycle_id: int,
        agent_role: str,
        claim_text: str,
        evidence_chain: list[str] | None = None,
        reasoning: str = "",
        category: str = "",
        related_findings: list[str] | None = None,
        parent_finding_id: str | None = None,
        source_community: int | None = None,
        mechanism: str = "",
        testable_prediction: str = "",
        expected_result: str = "",
    ) -> str:
        """Insert a new finding with status='pending'. Returns finding_id."""
        finding_id = self._next_finding_id()
        # Encrypt sensitive fields
        enc_claim = self._encrypt(claim_text)
        enc_reasoning = self._encrypt(reasoning)
        enc_mechanism = self._encrypt(mechanism)
        enc_testable = self._encrypt(testable_prediction)
        enc_expected = self._encrypt(expected_result)
        self._conn.execute(
            """
            INSERT INTO findings (
                finding_id, cycle_id, agent_role, status, claim_text,
                evidence_chain, reasoning, category, related_findings,
                parent_finding_id, source_community,
                mechanism, testable_prediction, expected_result
            ) VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                finding_id,
                cycle_id,
                agent_role,
                enc_claim,
                json.dumps(evidence_chain or []),
                enc_reasoning,
                category,
                json.dumps(related_findings or []),
                parent_finding_id,
                source_community,
                enc_mechanism,
                enc_testable,
                enc_expected,
            ),
        )
        self._conn.commit()
        return finding_id

    def complete_finding(
        self,
        finding_id: str,
        *,
        status: str,
        novelty_score: float | None = None,
        evidence_score: float | None = None,
        significance_score: float | None = None,
        clarity_score: float | None = None,
        surprise_score: float | None = None,
        composite_score: float | None = None,
        hallucination_flag: bool = False,
        provenance_check: str = "",
        judge_reasoning: str = "",
        feasibility_score: float | None = None,
        verification_status: str = "",
    ) -> None:
        """Update a finding with evaluation results and final status."""
        self._conn.execute(
            """
            UPDATE findings SET
                status = ?,
                novelty_score = ?,
                evidence_score = ?,
                significance_score = ?,
                clarity_score = ?,
                surprise_score = ?,
                composite_score = ?,
                hallucination_flag = ?,
                provenance_check = ?,
                judge_reasoning = ?,
                feasibility_score = ?,
                verification_status = ?
            WHERE finding_id = ?
            """,
            (
                status,
                novelty_score,
                evidence_score,
                significance_score,
                clarity_score,
                surprise_score,
                composite_score,
                1 if hallucination_flag else 0,
                provenance_check,
                judge_reasoning,
                feasibility_score,
                verification_status,
                finding_id,
            ),
        )
        self._conn.commit()

    def discard_finding(self, finding_id: str, reason: str) -> None:
        """Mark a finding as discarded and add to dead_ends."""
        finding = self.get_finding(finding_id)
        if finding is None:
            return

        self._conn.execute(
            "UPDATE findings SET status = 'discard' WHERE finding_id = ?",
            (finding_id,),
        )
        self._conn.execute(
            """
            INSERT INTO dead_ends (finding_id, reason, agent_role, claim_summary)
            VALUES (?, ?, ?, ?)
            """,
            (
                finding_id,
                reason,
                finding.agent_role,
                finding.claim_text[:200],
            ),
        )
        self._conn.commit()

    def get_finding(self, finding_id: str) -> FindingRow | None:
        """Retrieve a single finding by ID."""
        row = self._conn.execute(
            "SELECT * FROM findings WHERE finding_id = ?",
            (finding_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_finding(row)

    def get_recent(self, limit: int = 10, status: str | None = None) -> list[FindingRow]:
        """Get the most recent findings, optionally filtered by status."""
        if status:
            rows = self._conn.execute(
                "SELECT * FROM findings WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM findings ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_finding(r) for r in rows]

    def get_best_findings(self, limit: int = 20) -> list[FindingRow]:
        """Get top findings ordered by composite score descending."""
        rows = self._conn.execute(
            """
            SELECT * FROM findings
            WHERE status = 'keep' AND composite_score IS NOT NULL
            ORDER BY composite_score DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_finding(r) for r in rows]

    def get_dead_ends(self, limit: int = 20) -> list[dict[str, Any]]:
        """Get discarded findings with reasons."""
        rows = self._conn.execute(
            """
            SELECT d.*, f.claim_text, f.composite_score
            FROM dead_ends d
            JOIN findings f ON d.finding_id = f.finding_id
            ORDER BY d.created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_by_category(self, category: str) -> list[FindingRow]:
        """Get all findings for a category."""
        rows = self._conn.execute(
            "SELECT * FROM findings WHERE category = ? ORDER BY composite_score DESC",
            (category,),
        ).fetchall()
        return [self._row_to_finding(r) for r in rows]

    def search_findings(self, query: str, limit: int = 10) -> list[FindingRow]:
        """Full-text search across findings using FTS5."""
        rows = self._conn.execute(
            """
            SELECT f.* FROM findings f
            JOIN findings_fts fts ON f.rowid = fts.rowid
            WHERE findings_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, limit),
        ).fetchall()
        return [self._row_to_finding(r) for r in rows]

    def count_by_status(self) -> dict[str, int]:
        """Return counts grouped by status."""
        rows = self._conn.execute(
            "SELECT status, COUNT(*) as cnt FROM findings GROUP BY status"
        ).fetchall()
        return {row["status"]: row["cnt"] for row in rows}

    # ------------------------------------------------------------------
    # Lessons
    # ------------------------------------------------------------------

    def save_lesson(
        self,
        *,
        lesson_text: str,
        finding_id: str | None = None,
        agent_role: str = "",
        trigger_pattern: str = "",
    ) -> int:
        """Store a self-improvement lesson. Returns lesson_id."""
        cursor = self._conn.execute(
            """
            INSERT INTO lessons (finding_id, agent_role, lesson_text, trigger_pattern)
            VALUES (?, ?, ?, ?)
            """,
            (finding_id, agent_role, lesson_text, trigger_pattern),
        )
        self._conn.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    def get_lessons(
        self, agent_role: str | None = None, limit: int = 20
    ) -> list[LessonRow]:
        """Retrieve lessons, optionally filtered by agent role."""
        if agent_role:
            rows = self._conn.execute(
                "SELECT * FROM lessons WHERE agent_role = ? ORDER BY created_at DESC LIMIT ?",
                (agent_role, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM lessons ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            LessonRow(
                lesson_id=r["lesson_id"],
                finding_id=r["finding_id"],
                agent_role=r["agent_role"],
                lesson_text=r["lesson_text"],
                trigger_pattern=r["trigger_pattern"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def save_verification(
        self,
        *,
        finding_id: str,
        verification_type: str = "",
        script_language: str = "python",
        script: str = "",
        script_sha256: str = "",
        execution_time_seconds: float | None = None,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        status: str = "",
        tests_run: int = 0,
        tests_passed: int = 0,
        tests_failed: int = 0,
        notes: str = "",
        figures: list[str] | None = None,
    ) -> str:
        """Store a verification result. Returns verification_id."""
        verification_id = self._next_verification_id()
        self._conn.execute(
            """
            INSERT INTO verification_results (
                verification_id, finding_id, verification_type, script_language,
                script, script_sha256, execution_time_seconds, exit_code,
                stdout, stderr, status, tests_run, tests_passed, tests_failed,
                notes, figures_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                verification_id,
                finding_id,
                verification_type,
                script_language,
                script,
                script_sha256,
                execution_time_seconds,
                exit_code,
                stdout,
                stderr,
                status,
                tests_run,
                tests_passed,
                tests_failed,
                notes,
                json.dumps(figures or []),
            ),
        )
        self._conn.commit()
        return verification_id

    def get_verification(self, finding_id: str) -> VerificationRow | None:
        """Retrieve verification result for a finding."""
        row = self._conn.execute(
            "SELECT * FROM verification_results WHERE finding_id = ?",
            (finding_id,),
        ).fetchone()
        if row is None:
            return None
        return VerificationRow(
            verification_id=row["verification_id"],
            finding_id=row["finding_id"],
            verification_type=row["verification_type"],
            script_language=row["script_language"],
            script=row["script"],
            script_sha256=row["script_sha256"],
            execution_time_seconds=row["execution_time_seconds"],
            exit_code=row["exit_code"],
            stdout=row["stdout"],
            stderr=row["stderr"],
            status=row["status"],
            tests_run=row["tests_run"],
            tests_passed=row["tests_passed"],
            tests_failed=row["tests_failed"],
            notes=row["notes"],
            figures=json.loads(row["figures_json"]),
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------

    def save_provenance(
        self,
        finding_id: str,
        node_id: str,
        source_file: str = "",
        node_content: str = "",
        valid: bool = True,
    ) -> None:
        """Store a provenance record linking a finding to a graph node."""
        self._conn.execute(
            """
            INSERT INTO provenance (finding_id, node_id, source_file, node_content, valid)
            VALUES (?, ?, ?, ?, ?)
            """,
            (finding_id, node_id, source_file, node_content, 1 if valid else 0),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Config snapshots
    # ------------------------------------------------------------------

    def save_config_snapshot(self, config_json: str) -> None:
        """Store a config snapshot."""
        self._conn.execute(
            "INSERT INTO config_snapshots (config_json) VALUES (?)",
            (config_json,),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _row_to_finding(self, row: sqlite3.Row) -> FindingRow:
        """Convert a sqlite3.Row to a FindingRow with JSON parsing and decryption."""
        return FindingRow(
            finding_id=row["finding_id"],
            cycle_id=row["cycle_id"],
            agent_role=row["agent_role"],
            status=row["status"],
            claim_text=self._decrypt(row["claim_text"]),
            evidence_chain=json.loads(row["evidence_chain"]),
            reasoning=self._decrypt(row["reasoning"]),
            category=row["category"],
            related_findings=json.loads(row["related_findings"]),
            novelty_score=row["novelty_score"],
            evidence_score=row["evidence_score"],
            significance_score=row["significance_score"],
            clarity_score=row["clarity_score"],
            surprise_score=row["surprise_score"],
            composite_score=row["composite_score"],
            hallucination_flag=bool(row["hallucination_flag"]),
            provenance_check=row["provenance_check"],
            parent_finding_id=row["parent_finding_id"],
            source_community=row["source_community"],
            judge_reasoning=row["judge_reasoning"],
            mechanism=self._decrypt(row["mechanism"]),
            testable_prediction=self._decrypt(row["testable_prediction"]),
            expected_result=self._decrypt(row["expected_result"]),
            feasibility_score=row["feasibility_score"],
            verification_status=row["verification_status"],
            created_at=row["created_at"],
        )
