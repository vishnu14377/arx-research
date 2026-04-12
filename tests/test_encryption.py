"""Tests for arx_research.ip.encryption — AES-256-GCM encryption."""

from __future__ import annotations

from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag

from arx_research.ip.encryption import EncryptionManager


@pytest.fixture
def mgr(tmp_path: Path) -> EncryptionManager:
    return EncryptionManager(salt_path=tmp_path / ".salt")


class TestEncryptDecryptRoundTrip:
    def test_basic_round_trip(self, mgr: EncryptionManager) -> None:
        key = mgr.derive_key("test-passphrase")
        plaintext = "This is a secret invention."
        ct = mgr.encrypt(plaintext, key)
        result = mgr.decrypt(ct, key)
        assert result == plaintext

    def test_unicode_round_trip(self, mgr: EncryptionManager) -> None:
        key = mgr.derive_key("passphrase")
        plaintext = "Ünïcödé tëxt with émojis 🔬🧪"
        ct = mgr.encrypt(plaintext, key)
        assert mgr.decrypt(ct, key) == plaintext

    def test_empty_string(self, mgr: EncryptionManager) -> None:
        key = mgr.derive_key("passphrase")
        ct = mgr.encrypt("", key)
        assert mgr.decrypt(ct, key) == ""

    def test_long_text(self, mgr: EncryptionManager) -> None:
        key = mgr.derive_key("passphrase")
        plaintext = "A" * 100_000
        ct = mgr.encrypt(plaintext, key)
        assert mgr.decrypt(ct, key) == plaintext

    def test_ciphertext_different_from_plaintext(self, mgr: EncryptionManager) -> None:
        key = mgr.derive_key("passphrase")
        plaintext = "secret data"
        ct = mgr.encrypt(plaintext, key)
        assert ct != plaintext.encode()

    def test_different_nonce_each_time(self, mgr: EncryptionManager) -> None:
        key = mgr.derive_key("passphrase")
        ct1 = mgr.encrypt("same text", key)
        ct2 = mgr.encrypt("same text", key)
        assert ct1 != ct2  # Different nonce → different ciphertext


class TestWrongPassphrase:
    def test_wrong_passphrase_fails(self, mgr: EncryptionManager) -> None:
        key_correct = mgr.derive_key("correct")
        key_wrong = mgr.derive_key("wrong")
        ct = mgr.encrypt("secret", key_correct)
        with pytest.raises(InvalidTag):
            mgr.decrypt(ct, key_wrong)

    def test_tampered_ciphertext_fails(self, mgr: EncryptionManager) -> None:
        key = mgr.derive_key("passphrase")
        ct = mgr.encrypt("secret", key)
        tampered = ct[:-1] + bytes([ct[-1] ^ 0xFF])
        with pytest.raises(InvalidTag):
            mgr.decrypt(tampered, key)


class TestKeyDerivation:
    def test_deterministic_with_same_salt(self, mgr: EncryptionManager) -> None:
        salt = mgr._ensure_salt()
        key1 = mgr.derive_key("passphrase", salt=salt)
        key2 = mgr.derive_key("passphrase", salt=salt)
        assert key1 == key2

    def test_different_salt_different_key(self, mgr: EncryptionManager) -> None:
        key1 = mgr.derive_key("passphrase", salt=b"salt1___________")
        key2 = mgr.derive_key("passphrase", salt=b"salt2___________")
        assert key1 != key2

    def test_key_is_32_bytes(self, mgr: EncryptionManager) -> None:
        key = mgr.derive_key("passphrase")
        assert len(key) == 32


class TestSaltManagement:
    def test_salt_generated_and_saved(self, tmp_path: Path) -> None:
        salt_path = tmp_path / ".salt"
        mgr = EncryptionManager(salt_path=salt_path)
        mgr._ensure_salt()
        assert salt_path.exists()
        assert len(salt_path.read_bytes()) == 16

    def test_salt_reloaded(self, tmp_path: Path) -> None:
        salt_path = tmp_path / ".salt"
        mgr1 = EncryptionManager(salt_path=salt_path)
        salt1 = mgr1._ensure_salt()

        mgr2 = EncryptionManager(salt_path=salt_path)
        salt2 = mgr2._ensure_salt()

        assert salt1 == salt2

    def test_no_salt_path(self) -> None:
        mgr = EncryptionManager()
        salt = mgr._ensure_salt()
        assert len(salt) == 16

    def test_set_salt(self, mgr: EncryptionManager) -> None:
        custom_salt = b"custom_salt_1234"
        mgr.set_salt(custom_salt)
        assert mgr.salt == custom_salt
