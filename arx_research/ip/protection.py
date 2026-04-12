"""IP protection manager for arx-research.

Wraps encryption and hash logging into a single interface.
Validates IP protection config. Blocks consumer-tier endpoints.
"""

from __future__ import annotations

import base64
import logging
import sys
from pathlib import Path
from typing import Any

from arx_research.config import IPProtectionConfig
from arx_research.ip.encryption import EncryptionManager
from arx_research.ip.hash_log import HashLog

logger = logging.getLogger(__name__)

# Providers/models known to be consumer-tier (not API)
_CONSUMER_INDICATORS = {
    "chat.openai.com",
    "chatgpt",
    "claude.ai",
    "gemini.google.com",
    "bard",
}


class IPProtectionManager:
    """Manages IP protection for invention-mode findings.

    Wraps:
    - Encryption at rest (AES-256-GCM)
    - Hash logging (SHA-256 with timestamps)
    - Config validation
    - Consumer endpoint blocking

    Parameters
    ----------
    config : IP protection configuration.
    research_dir : Path to the research directory.
    """

    def __init__(
        self,
        config: IPProtectionConfig,
        research_dir: str | Path,
    ) -> None:
        self.config = config
        self._research_dir = Path(research_dir)

        # Encryption
        salt_path = self._research_dir / ".salt"
        self._encryption = EncryptionManager(salt_path=salt_path)
        self._key: bytes | None = None

        # Hash log
        log_path = self._research_dir / "invention_hashes.log"
        self._hash_log = HashLog(log_path=log_path)

    @property
    def encryption(self) -> EncryptionManager:
        return self._encryption

    @property
    def hash_log(self) -> HashLog:
        return self._hash_log

    # ------------------------------------------------------------------
    # Key management
    # ------------------------------------------------------------------

    def set_passphrase(self, passphrase: str) -> None:
        """Derive and store the encryption key from a passphrase.

        The key is held in memory only — never written to disk.
        """
        self._key = self._encryption.derive_key(passphrase)

    @property
    def has_key(self) -> bool:
        """Whether a passphrase has been set."""
        return self._key is not None

    # ------------------------------------------------------------------
    # Finding encryption
    # ------------------------------------------------------------------

    def encrypt_finding(self, finding: dict[str, Any]) -> dict[str, Any]:
        """Encrypt sensitive fields of a finding record.

        Encrypted fields: claim_text, evidence_chain, reasoning, mechanism,
        testable_prediction, expected_result.
        Unencrypted fields: finding_id, scores, timestamps, status.

        Returns a copy of the finding with encrypted fields replaced by
        base64-encoded ciphertext.
        """
        if not self.config.encryption_at_rest or self._key is None:
            return finding

        encrypted = dict(finding)
        sensitive_fields = [
            "claim_text", "evidence_chain", "reasoning",
            "mechanism", "testable_prediction", "expected_result",
        ]

        for field in sensitive_fields:
            if field in encrypted and encrypted[field]:
                plaintext = str(encrypted[field])
                ct = self._encryption.encrypt(plaintext, self._key)
                encrypted[field] = base64.b64encode(ct).decode("ascii")

        encrypted["_encrypted"] = True
        return encrypted

    def decrypt_finding(
        self,
        encrypted_finding: dict[str, Any],
        passphrase: str | None = None,
    ) -> dict[str, Any]:
        """Decrypt sensitive fields of a finding record.

        Parameters
        ----------
        encrypted_finding : Finding dict with base64-encoded encrypted fields.
        passphrase : Optional passphrase override. Uses stored key if not provided.

        Returns
        -------
        Finding dict with plaintext fields restored.

        Raises
        ------
        ValueError if no key is available.
        cryptography.exceptions.InvalidTag if passphrase is wrong.
        """
        if not encrypted_finding.get("_encrypted", False):
            return encrypted_finding

        key = self._key
        if passphrase is not None:
            key = self._encryption.derive_key(passphrase)
        if key is None:
            raise ValueError("No encryption key available. Set passphrase first.")

        decrypted = dict(encrypted_finding)
        sensitive_fields = [
            "claim_text", "evidence_chain", "reasoning",
            "mechanism", "testable_prediction", "expected_result",
        ]

        for field in sensitive_fields:
            if field in decrypted and decrypted[field]:
                try:
                    ct = base64.b64decode(decrypted[field])
                    decrypted[field] = self._encryption.decrypt(ct, key)
                except Exception:
                    # Field may not actually be encrypted (e.g., empty string)
                    pass

        decrypted.pop("_encrypted", None)
        return decrypted

    # ------------------------------------------------------------------
    # Hash logging
    # ------------------------------------------------------------------

    def log_finding_hash(self, finding_id: str, claim_text: str) -> str:
        """Log a SHA-256 hash of the finding for prior art dating."""
        if not self.config.timestamp_hashes:
            return ""
        return self._hash_log.log_invention(finding_id, claim_text)

    def verify_finding_hash(self, finding_id: str, claim_text: str) -> bool:
        """Verify a finding's hash against the log."""
        return self._hash_log.verify_hash(finding_id, claim_text)

    # ------------------------------------------------------------------
    # Config validation
    # ------------------------------------------------------------------

    @staticmethod
    def validate_config(config: IPProtectionConfig) -> list[str]:
        """Validate IP protection configuration. Returns list of warnings."""
        warnings = []

        if config.enabled:
            if not config.require_api_mode:
                warnings.append(
                    "IP protection enabled but require_api_mode is false. "
                    "Consumer endpoints may leak invention data."
                )
            if not config.require_zdr:
                warnings.append(
                    "IP protection enabled but require_zdr is false. "
                    "API provider may retain data for up to 7 days."
                )
            if not config.encryption_at_rest:
                warnings.append(
                    "IP protection enabled but encryption_at_rest is false. "
                    "Invention records stored in plaintext on disk."
                )
            if not config.timestamp_hashes:
                warnings.append(
                    "IP protection enabled but timestamp_hashes is false. "
                    "No cryptographic proof of invention date."
                )

        return warnings

    @staticmethod
    def block_consumer_endpoints(
        provider: str,
        model: str = "",
        base_url: str = "",
    ) -> None:
        """Raise an error if the provider/model appears to be consumer-tier.

        Parameters
        ----------
        provider : LLM provider name.
        model : Model identifier.
        base_url : API base URL.

        Raises
        ------
        SystemExit if a consumer endpoint is detected.
        """
        check_str = f"{provider} {model} {base_url}".lower()
        for indicator in _CONSUMER_INDICATORS:
            if indicator in check_str:
                print(
                    f"arx-research IP protection error: Consumer endpoint detected "
                    f"('{indicator}'). Invention mode requires API-only endpoints. "
                    f"Use the API with an API key, not consumer UI.",
                    file=sys.stderr,
                )
                raise SystemExit(1)
