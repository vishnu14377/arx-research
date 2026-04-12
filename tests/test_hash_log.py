"""Tests for arx_research.ip.hash_log — append-only SHA-256 hash log."""

from __future__ import annotations

from pathlib import Path

import pytest

from arx_research.ip.hash_log import HashLog


@pytest.fixture
def log(tmp_path: Path) -> HashLog:
    return HashLog(log_path=tmp_path / "invention_hashes.log")


class TestLogAndVerify:
    def test_log_returns_hash(self, log: HashLog) -> None:
        digest = log.log_invention("f-0001", "My invention claim")
        assert len(digest) == 64  # SHA-256 hex

    def test_verify_correct_content(self, log: HashLog) -> None:
        log.log_invention("f-0001", "My invention claim")
        assert log.verify_hash("f-0001", "My invention claim") is True

    def test_verify_wrong_content_fails(self, log: HashLog) -> None:
        log.log_invention("f-0001", "My invention claim")
        assert log.verify_hash("f-0001", "Different content") is False

    def test_verify_wrong_finding_id(self, log: HashLog) -> None:
        log.log_invention("f-0001", "My invention claim")
        assert log.verify_hash("f-9999", "My invention claim") is False

    def test_verify_no_log_file(self, tmp_path: Path) -> None:
        log = HashLog(log_path=tmp_path / "nonexistent.log")
        assert log.verify_hash("f-0001", "anything") is False

    def test_multiple_entries(self, log: HashLog) -> None:
        log.log_invention("f-0001", "Claim one")
        log.log_invention("f-0002", "Claim two")
        log.log_invention("f-0003", "Claim three")

        assert log.verify_hash("f-0001", "Claim one") is True
        assert log.verify_hash("f-0002", "Claim two") is True
        assert log.verify_hash("f-0003", "Claim three") is True
        assert log.verify_hash("f-0001", "Claim two") is False


class TestEntryRetrieval:
    def test_get_entry(self, log: HashLog) -> None:
        log.log_invention("f-0001", "My claim")
        entry = log.get_entry("f-0001")
        assert entry is not None
        assert entry["finding_id"] == "f-0001"
        assert len(entry["hash"]) == 64
        assert "T" in entry["timestamp"]  # ISO format

    def test_get_entry_not_found(self, log: HashLog) -> None:
        assert log.get_entry("f-9999") is None

    def test_get_all_entries(self, log: HashLog) -> None:
        log.log_invention("f-0001", "A")
        log.log_invention("f-0002", "B")
        entries = log.get_all_entries()
        assert len(entries) == 2

    def test_get_all_empty(self, log: HashLog) -> None:
        entries = log.get_all_entries()
        assert entries == []


class TestAppendOnly:
    def test_log_is_append_only(self, log: HashLog) -> None:
        log.log_invention("f-0001", "First")
        log.log_invention("f-0002", "Second")

        lines = log._log_path.read_text().strip().split("\n")
        assert len(lines) == 2
        assert "f-0001" in lines[0]
        assert "f-0002" in lines[1]

    def test_log_format(self, log: HashLog) -> None:
        log.log_invention("f-0001", "Claim")
        line = log._log_path.read_text().strip()
        parts = line.split("\t")
        assert len(parts) == 3
        # timestamp, finding_id, hash
        assert parts[1] == "f-0001"
        assert len(parts[2]) == 64


class TestHashConsistency:
    def test_same_content_same_hash(self, log: HashLog) -> None:
        h1 = HashLog._compute_hash("same content")
        h2 = HashLog._compute_hash("same content")
        assert h1 == h2

    def test_different_content_different_hash(self, log: HashLog) -> None:
        h1 = HashLog._compute_hash("content A")
        h2 = HashLog._compute_hash("content B")
        assert h1 != h2
