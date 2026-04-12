"""Encryption manager for arx-research IP protection.

Uses AES-256-GCM via cryptography.hazmat for encryption at rest.
Key derived from user-provided passphrase via argon2id (through PBKDF2
fallback since argon2id requires argon2-cffi which may not be installed).
Salt stored in research/.salt (generated on init).
"""

from __future__ import annotations

import os
import logging
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

logger = logging.getLogger(__name__)

_SALT_SIZE = 16  # 128-bit salt
_KEY_SIZE = 32   # 256-bit key for AES-256
_NONCE_SIZE = 12 # 96-bit nonce for GCM
_KDF_ITERATIONS = 600_000  # OWASP recommended for PBKDF2-SHA256


class EncryptionManager:
    """AES-256-GCM encryption with passphrase-derived keys.

    Parameters
    ----------
    salt_path : Path to the salt file. Created on first use.
    """

    def __init__(self, salt_path: str | Path | None = None) -> None:
        self._salt_path = Path(salt_path) if salt_path else None
        self._salt: bytes | None = None

    def _ensure_salt(self) -> bytes:
        """Load or generate the salt."""
        if self._salt is not None:
            return self._salt

        if self._salt_path and self._salt_path.exists():
            self._salt = self._salt_path.read_bytes()
        else:
            self._salt = os.urandom(_SALT_SIZE)
            if self._salt_path:
                self._salt_path.parent.mkdir(parents=True, exist_ok=True)
                self._salt_path.write_bytes(self._salt)
                logger.info("Generated new encryption salt at %s", self._salt_path)

        return self._salt

    def derive_key(self, passphrase: str, salt: bytes | None = None) -> bytes:
        """Derive a 256-bit key from a passphrase using PBKDF2-SHA256.

        Parameters
        ----------
        passphrase : User-provided passphrase.
        salt : Optional salt override. Uses stored salt if not provided.

        Returns
        -------
        32-byte derived key.
        """
        if salt is None:
            salt = self._ensure_salt()

        # Try argon2id first if available
        try:
            from argon2.low_level import hash_secret_raw, Type
            key = hash_secret_raw(
                secret=passphrase.encode("utf-8"),
                salt=salt,
                time_cost=3,
                memory_cost=65536,  # 64 MB
                parallelism=4,
                hash_len=_KEY_SIZE,
                type=Type.ID,
            )
            return key
        except ImportError:
            pass

        # Fallback to PBKDF2-SHA256
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=_KEY_SIZE,
            salt=salt,
            iterations=_KDF_ITERATIONS,
        )
        return kdf.derive(passphrase.encode("utf-8"))

    def encrypt(self, plaintext: str, key: bytes) -> bytes:
        """Encrypt plaintext using AES-256-GCM.

        Parameters
        ----------
        plaintext : UTF-8 string to encrypt.
        key : 32-byte encryption key.

        Returns
        -------
        Bytes: nonce (12 bytes) + ciphertext (variable) + tag (16 bytes).
        """
        nonce = os.urandom(_NONCE_SIZE)
        aesgcm = AESGCM(key)
        ciphertext = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), None)
        # Return nonce prepended to ciphertext+tag
        return nonce + ciphertext

    def decrypt(self, ciphertext: bytes, key: bytes) -> str:
        """Decrypt ciphertext using AES-256-GCM.

        Parameters
        ----------
        ciphertext : Bytes from encrypt() (nonce + ciphertext + tag).
        key : 32-byte encryption key (must match the one used to encrypt).

        Returns
        -------
        Decrypted UTF-8 string.

        Raises
        ------
        cryptography.exceptions.InvalidTag if key is wrong or data is tampered.
        """
        nonce = ciphertext[:_NONCE_SIZE]
        ct = ciphertext[_NONCE_SIZE:]
        aesgcm = AESGCM(key)
        plaintext = aesgcm.decrypt(nonce, ct, None)
        return plaintext.decode("utf-8")

    @property
    def salt(self) -> bytes | None:
        """Return the current salt, or None if not yet initialized."""
        return self._salt

    def set_salt(self, salt: bytes) -> None:
        """Set the salt directly (for testing)."""
        self._salt = salt
