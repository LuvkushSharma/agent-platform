"""Local password sign-in and short-lived signed bearer sessions."""

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from agent_platform.config import settings

router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])
_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Email or password is incorrect, or the session has expired",
    headers={"WWW-Authenticate": "Bearer"},
)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=1024)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if "@" not in normalized or normalized.startswith("@") or normalized.endswith("@"):
            raise ValueError("Enter a valid email address")
        return normalized


class SignupRequest(LoginRequest):
    password: str = Field(min_length=10, max_length=1024)


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _signing_key() -> bytes:
    value = settings.platform_session_signing_key.get_secret_value()
    if len(value) < 32:
        raise HTTPException(503, "Local sign-in is not configured: session signing key must be at least 32 characters")
    return value.encode("utf-8")


def _accounts_db() -> sqlite3.Connection:
    Path(".local").mkdir(exist_ok=True)
    db = sqlite3.connect(".local/studio.db")
    db.execute("CREATE TABLE IF NOT EXISTS local_accounts (email TEXT PRIMARY KEY, tenant_id TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    return db


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${_b64encode(salt)}${_b64encode(digest)}"


def _password_matches(password: str, saved: str) -> bool:
    try:
        algorithm, salt, expected = saved.split("$", 2)
        if algorithm != "scrypt":
            return False
        actual = _hash_password(password, _b64decode(salt)).split("$", 2)[2]
        return secrets.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def issue_session(email: str, tenant_id: str, now: int | None = None) -> str:
    """Create a compact HMAC-signed token. Tenant identity comes from settings."""
    issued_at = int(time.time()) if now is None else now
    payload = _b64encode(json.dumps({
        "sub": email.casefold(),
        "tenant": tenant_id,
        "iat": issued_at,
        "exp": issued_at + settings.platform_session_ttl_seconds,
    }, separators=(",", ":")).encode("utf-8"))
    signature = _b64encode(hmac.new(_signing_key(), payload.encode("ascii"), hashlib.sha256).digest())
    return f"{payload}.{signature}"


def verify_session(token: str, now: int | None = None) -> tuple[str, str]:
    """Verify signature and expiry, returning the signed email and tenant."""
    try:
        payload, provided_signature = token.split(".", 1)
        expected_signature = _b64encode(hmac.new(_signing_key(), payload.encode("ascii"), hashlib.sha256).digest())
        if not secrets.compare_digest(provided_signature, expected_signature):
            raise _UNAUTHORIZED
        claims = json.loads(_b64decode(payload))
        current = int(time.time()) if now is None else now
        if not isinstance(claims.get("sub"), str) or not isinstance(claims.get("tenant"), str):
            raise _UNAUTHORIZED
        if not isinstance(claims.get("exp"), int) or claims["exp"] <= current:
            raise _UNAUTHORIZED
        return claims["sub"], claims["tenant"]
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise _UNAUTHORIZED from exc


def _session(email: str, tenant_id: str) -> dict[str, object]:
    token = issue_session(email, tenant_id)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": settings.platform_session_ttl_seconds,
        "user": {"email": email, "tenant_id": tenant_id},
    }


@router.post("/signup", status_code=201)
def signup(request: SignupRequest) -> dict[str, object]:
    """Create a local account and a private tenant/workspace."""
    if settings.app_env != "local":
        raise HTTPException(404, "Local registration is only available in local development")
    tenant_id = "tenant-" + uuid.uuid4().hex
    try:
        with _accounts_db() as db:
            db.execute("INSERT INTO local_accounts (email, tenant_id, password_hash) VALUES (?, ?, ?)", (request.email, tenant_id, _hash_password(request.password)))
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "An account with this email already exists") from exc
    return _session(request.email, tenant_id)


@router.post("/login")
def login(request: LoginRequest) -> dict[str, object]:
    """Verify a persisted local account and issue a tenant-scoped session."""
    if settings.app_env != "local":
        raise HTTPException(404, "Local sign-in is only available in local development")
    with _accounts_db() as db:
        row = db.execute("SELECT tenant_id, password_hash FROM local_accounts WHERE email=?", (request.email,)).fetchone()
    if row is not None:
        tenant_id, password_hash = row
        if _password_matches(request.password, password_hash):
            return _session(request.email, tenant_id)
        raise _UNAUTHORIZED
    # Keep the original operator-configured account available for migration.
    expected_email = settings.platform_local_email.strip().casefold()
    expected_password = settings.platform_local_password.get_secret_value()
    if expected_email and expected_password and secrets.compare_digest(request.email, expected_email) and secrets.compare_digest(request.password, expected_password):
        return _session(request.email, settings.platform_demo_tenant_id)
    raise _UNAUTHORIZED


def require_demo_tenant(authorization: str | None = Header(default=None)) -> str:
    """Authenticate a signed local session, with the old demo key as fallback."""
    if settings.app_env != "local":
        raise HTTPException(status_code=503, detail="Local authentication is disabled")
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if provided:
        try:
            _email, tenant_id = verify_session(provided)
            return tenant_id
        except HTTPException:
            # Temporary compatibility for existing local console users.
            expected = settings.platform_demo_api_key.get_secret_value()
            if expected and secrets.compare_digest(provided, expected):
                return settings.platform_demo_tenant_id
    raise _UNAUTHORIZED


def require_workflow_service_tenant(
    authorization: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None),
) -> str:
    """Authenticate internal Temporal activities and preserve the tenant scope."""
    expected = settings.workflow_management_service_token.get_secret_value()
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if not expected or not provided or not secrets.compare_digest(provided, expected):
        raise _UNAUTHORIZED
    if not x_tenant_id or len(x_tenant_id) > 200 or any(char in x_tenant_id for char in "\r\n"):
        raise HTTPException(400, "A valid X-Tenant-ID header is required")
    return x_tenant_id


@router.get("/me")
def current_user(authorization: str | None = Header(default=None)) -> dict[str, str]:
    if settings.app_env != "local":
        raise HTTPException(404, "Local sign-in is only available in local development")
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if not provided:
        raise _UNAUTHORIZED
    email, tenant_id = verify_session(provided)
    return {"email": email, "tenant_id": tenant_id}
