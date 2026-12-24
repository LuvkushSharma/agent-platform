"""Authenticated encryption for credentials configured by workspace users."""

from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException

from agent_platform.config import settings


def _fernet() -> Fernet:
    key = settings.platform_credential_encryption_key.get_secret_value().strip()
    if not key:
        raise HTTPException(
            503,
            "Credential storage is not configured. Set PLATFORM_CREDENTIAL_ENCRYPTION_KEY in the platform environment.",
        )
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise HTTPException(503, "Platform credential encryption key is invalid") from exc


def encrypt_credential(value: str) -> str:
    """Encrypt a submitted integration credential before it reaches persistent storage."""
    return _fernet().encrypt(value.encode("utf-8")).decode("ascii")


def decrypt_credential(value: str) -> str:
    """Decrypt a credential only at the point an approved tool is called."""
    try:
        return _fernet().decrypt(value.encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise HTTPException(503, "Saved credential cannot be decrypted; check the platform encryption key") from exc
