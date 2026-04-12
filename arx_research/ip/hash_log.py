"""Append-only hash log for arx-research IP protection.

Every KEEP finding gets a SHA-256 hash of its content written to
an append-only log file with an ISO timestamp. This establishes
prior art dating without revealing the content of the invention.

Format per line: {timestamp}\t{finding_id}\t{sha256_hex}
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


class HashLog:
    """Append-only hash log for invention records.

    Parameters
    ----------
    log_path : Path to the log file. Created on first write.
    """

    def __init__(self, log_path: str | Path) -> None:
        self._log_path = Path(log_path)

    def log_invention(self, finding_id: str, claim_text: str) -> str:
        """Write a SHA-256 hash of the invention to the log.

        Parameters
        ----------
        finding_id : Unique finding identifier.
        claim_text : The invention claim text to hash.

        Returns
        -------
        The SHA-256 hex digest.
        """
        digest = self._compute_hash(claim_text)
        timestamp = datetime.now(timezone.utc).isoformat()

        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._log_path, "a") as f:
            f.write(f"{timestamp}\t{finding_id}\t{digest}\n")

        logger.info("Logged hash for %s: %s", finding_id, digest[:16] + "...")
        return digest

    def verify_hash(self, finding_id: str, claim_text: str) -> bool:
        """Verify that a finding's hash matches the stored hash.

        Parameters
        ----------
        finding_id : Finding to verify.
        claim_text : The claim text to verify against.

        Returns
        -------
        True if the computed hash matches the stored hash for this finding_id.
        False if no matching entry found or hash doesn't match.
        """
        if not self._log_path.exists():
            return False

        expected = self._compute_hash(claim_text)

        for line in self._log_path.read_text().strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            _, fid, stored_hash = parts
            if fid == finding_id:
                return stored_hash == expected

        return False

    def get_entry(self, finding_id: str) -> dict[str, str] | None:
        """Retrieve the log entry for a specific finding.

        Returns
        -------
        Dict with ``timestamp``, ``finding_id``, ``hash`` or None.
        """
        if not self._log_path.exists():
            return None

        for line in self._log_path.read_text().strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            ts, fid, digest = parts
            if fid == finding_id:
                return {"timestamp": ts, "finding_id": fid, "hash": digest}

        return None

    def get_all_entries(self) -> list[dict[str, str]]:
        """Return all log entries."""
        entries = []
        if not self._log_path.exists():
            return entries

        for line in self._log_path.read_text().strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            ts, fid, digest = parts
            entries.append({"timestamp": ts, "finding_id": fid, "hash": digest})

        return entries

    @staticmethod
    def _compute_hash(text: str) -> str:
        """Compute SHA-256 hex digest of text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
