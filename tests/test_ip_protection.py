"""Tests for arx_research.ip.protection — IP protection manager."""

from __future__ import annotations

from pathlib import Path

import pytest

from arx_research.config import IPProtectionConfig
from arx_research.db.store import ResearchStore
from arx_research.ip.encryption import EncryptionManager
from arx_research.ip.protection import IPProtectionManager


def _enabled_config(**overrides) -> IPProtectionConfig:
    defaults = dict(
        enabled=True,
        require_api_mode=True,
        require_zdr=True,
        encryption_at_rest=True,
        encryption_algorithm="AES-256-GCM",
        key_derivation="argon2id",
        timestamp_hashes=True,
        timestamp_service="local",
        disable_git_in_invent=True,
        disable_clipboard_in_report=True,
        export_requires_passphrase=True,
        plaintext_export_allowed=False,
    )
    defaults.update(overrides)
    return IPProtectionConfig(**defaults)


@pytest.fixture
def ip_mgr(tmp_path: Path) -> IPProtectionManager:
    config = _enabled_config()
    mgr = IPProtectionManager(config, research_dir=tmp_path / "research")
    mgr.set_passphrase("test-passphrase-123")
    return mgr


# ---------------------------------------------------------------------------
# Consumer endpoint blocking
# ---------------------------------------------------------------------------

class TestConsumerEndpointBlocking:
    def test_blocks_chatgpt(self) -> None:
        with pytest.raises(SystemExit):
            IPProtectionManager.block_consumer_endpoints("openai", base_url="chat.openai.com")

    def test_blocks_claude_ai(self) -> None:
        with pytest.raises(SystemExit):
            IPProtectionManager.block_consumer_endpoints("anthropic", base_url="claude.ai")

    def test_blocks_gemini(self) -> None:
        with pytest.raises(SystemExit):
            IPProtectionManager.block_consumer_endpoints("google", base_url="gemini.google.com")

    def test_allows_anthropic_api(self) -> None:
        # Should NOT raise
        IPProtectionManager.block_consumer_endpoints("anthropic", model="claude-opus-4-5")

    def test_allows_openai_api(self) -> None:
        IPProtectionManager.block_consumer_endpoints("openai", model="gpt-4")

    def test_allows_local(self) -> None:
        IPProtectionManager.block_consumer_endpoints(
            "openai_compat", base_url="http://localhost:11434/v1"
        )


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

class TestConfigValidation:
    def test_valid_config_no_warnings(self) -> None:
        config = _enabled_config()
        warnings = IPProtectionManager.validate_config(config)
        assert warnings == []

    def test_no_api_mode_warning(self) -> None:
        config = _enabled_config(require_api_mode=False)
        warnings = IPProtectionManager.validate_config(config)
        assert any("require_api_mode" in w for w in warnings)

    def test_no_zdr_warning(self) -> None:
        config = _enabled_config(require_zdr=False)
        warnings = IPProtectionManager.validate_config(config)
        assert any("require_zdr" in w for w in warnings)

    def test_no_encryption_warning(self) -> None:
        config = _enabled_config(encryption_at_rest=False)
        warnings = IPProtectionManager.validate_config(config)
        assert any("encryption_at_rest" in w for w in warnings)

    def test_no_hashes_warning(self) -> None:
        config = _enabled_config(timestamp_hashes=False)
        warnings = IPProtectionManager.validate_config(config)
        assert any("timestamp_hashes" in w for w in warnings)

    def test_disabled_no_warnings(self) -> None:
        config = _enabled_config(enabled=False)
        warnings = IPProtectionManager.validate_config(config)
        assert warnings == []


# ---------------------------------------------------------------------------
# Finding encryption / decryption
# ---------------------------------------------------------------------------

class TestFindingEncryption:
    def test_encrypt_and_decrypt_round_trip(self, ip_mgr: IPProtectionManager) -> None:
        finding = {
            "finding_id": "f-0001",
            "claim_text": "My secret invention",
            "evidence_chain": '["n1", "n2"]',
            "reasoning": "Because of reasons",
            "mechanism": "Sparse attention",
            "testable_prediction": "2x speedup",
            "expected_result": "Latency < 50ms",
            "composite_score": 0.85,
        }

        encrypted = ip_mgr.encrypt_finding(finding)
        assert encrypted["_encrypted"] is True
        assert encrypted["claim_text"] != "My secret invention"
        assert encrypted["composite_score"] == 0.85  # not encrypted

        decrypted = ip_mgr.decrypt_finding(encrypted)
        assert decrypted["claim_text"] == "My secret invention"
        assert decrypted["reasoning"] == "Because of reasons"
        assert decrypted["mechanism"] == "Sparse attention"

    def test_encryption_disabled(self, tmp_path: Path) -> None:
        config = _enabled_config(encryption_at_rest=False)
        mgr = IPProtectionManager(config, research_dir=tmp_path)
        finding = {"claim_text": "visible", "composite_score": 0.5}
        result = mgr.encrypt_finding(finding)
        assert result["claim_text"] == "visible"
        assert "_encrypted" not in result

    def test_decrypt_unencrypted_finding(self, ip_mgr: IPProtectionManager) -> None:
        finding = {"claim_text": "plain text", "_encrypted": False}
        result = ip_mgr.decrypt_finding(finding)
        assert result["claim_text"] == "plain text"

    def test_decrypt_with_explicit_passphrase(self, ip_mgr: IPProtectionManager) -> None:
        finding = {"claim_text": "secret", "reasoning": "", "mechanism": "",
                    "testable_prediction": "", "expected_result": ""}
        encrypted = ip_mgr.encrypt_finding(finding)
        decrypted = ip_mgr.decrypt_finding(encrypted, passphrase="test-passphrase-123")
        assert decrypted["claim_text"] == "secret"

    def test_decrypt_no_key_raises(self, tmp_path: Path) -> None:
        config = _enabled_config()
        mgr = IPProtectionManager(config, research_dir=tmp_path)
        # No passphrase set
        encrypted = {"_encrypted": True, "claim_text": "encrypted_data"}
        with pytest.raises(ValueError, match="No encryption key"):
            mgr.decrypt_finding(encrypted)


# ---------------------------------------------------------------------------
# Hash logging
# ---------------------------------------------------------------------------

class TestHashLogging:
    def test_log_and_verify(self, ip_mgr: IPProtectionManager) -> None:
        digest = ip_mgr.log_finding_hash("f-0001", "My invention")
        assert len(digest) == 64
        assert ip_mgr.verify_finding_hash("f-0001", "My invention") is True

    def test_tampered_fails_verify(self, ip_mgr: IPProtectionManager) -> None:
        ip_mgr.log_finding_hash("f-0001", "Original")
        assert ip_mgr.verify_finding_hash("f-0001", "Tampered") is False

    def test_hashes_disabled(self, tmp_path: Path) -> None:
        config = _enabled_config(timestamp_hashes=False)
        mgr = IPProtectionManager(config, research_dir=tmp_path)
        result = mgr.log_finding_hash("f-0001", "Claim")
        assert result == ""


# ---------------------------------------------------------------------------
# Store integration with encryption
# ---------------------------------------------------------------------------

class TestStoreEncryptionIntegration:
    def test_encrypted_store_round_trip(self, tmp_path: Path) -> None:
        """Store with encrypt/decrypt hooks preserves data through round-trip."""
        enc_mgr = EncryptionManager()
        enc_mgr.set_salt(b"test_salt_123456")
        key = enc_mgr.derive_key("test-pass")

        def encrypt(text: str) -> str:
            if not text:
                return text
            import base64
            ct = enc_mgr.encrypt(text, key)
            return base64.b64encode(ct).decode("ascii")

        def decrypt(text: str) -> str:
            if not text:
                return text
            try:
                import base64
                ct = base64.b64decode(text)
                return enc_mgr.decrypt(ct, key)
            except Exception:
                return text  # Not encrypted

        store = ResearchStore(
            tmp_path / "encrypted.db",
            encrypt_fn=encrypt,
            decrypt_fn=decrypt,
        )

        fid = store.create_finding(
            cycle_id=1,
            agent_role="inventor",
            claim_text="Secret invention about sparse attention",
            reasoning="Uses locality-sensitive hashing",
        )

        # Verify the raw DB has encrypted content
        raw = store._conn.execute(
            "SELECT claim_text FROM findings WHERE finding_id = ?", (fid,)
        ).fetchone()
        assert raw["claim_text"] != "Secret invention about sparse attention"

        # But reading through the store decrypts it
        finding = store.get_finding(fid)
        assert finding is not None
        assert finding.claim_text == "Secret invention about sparse attention"
        assert finding.reasoning == "Uses locality-sensitive hashing"

        store.close()
