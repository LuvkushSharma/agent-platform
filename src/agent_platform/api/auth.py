"""Local password sign-in and short-lived signed bearer sessions."""

import base64
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
import uuid
from datetime import UTC, datetime
from fastapi import APIRouter, Header, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from agent_platform.accounts import AccountConflict, SQLiteAccountRepository, account_repository
from agent_platform.config import settings
from agent_platform.persistence import platform_repository

router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])
_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Email or password is incorrect, or the session has expired",
    headers={"WWW-Authenticate": "Bearer"},
)
_INVALID_API_TOKEN = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="The API token is invalid, revoked, or expired",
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


class GoogleLoginRequest(BaseModel):
    credential: str = Field(min_length=20, max_length=8192, repr=False)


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
    """Compatibility helper for local tools; routes use the repository interface."""
    return SQLiteAccountRepository()._connect()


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
            raise _INVALID_API_TOKEN
        claims = json.loads(_b64decode(payload))
        current = int(time.time()) if now is None else now
        if not isinstance(claims.get("sub"), str) or not isinstance(claims.get("tenant"), str):
            raise _INVALID_API_TOKEN
        if not isinstance(claims.get("exp"), int) or claims["exp"] <= current:
            raise _INVALID_API_TOKEN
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
    """Create a password account and private tenant without email delivery."""
    if settings.app_env != "local" and settings.platform_storage_provider.strip().casefold() != "mongodb":
        raise HTTPException(503, "Hosted registration requires MongoDB persistence")
    tenant_id = "tenant-" + uuid.uuid4().hex
    try:
        account_repository().create_password_account(
            request.email,
            tenant_id,
            _hash_password(request.password),
            email_verified=True,
            verification_token_hash=None,
            verification_expires_at=None,
        )
    except AccountConflict as exc:
        raise HTTPException(409, "An account with this email already exists") from exc
    return _session(request.email, tenant_id)


@router.post("/login")
def login(request: LoginRequest) -> dict[str, object]:
    """Verify a persisted local account and issue a tenant-scoped session."""
    row = account_repository().find_by_email(request.email)
    if row is not None:
        tenant_id, password_hash = row.get("tenant_id"), row.get("password_hash")
        if password_hash and _password_matches(request.password, str(password_hash)):
            return _session(request.email, tenant_id)
        raise _UNAUTHORIZED
    # Keep the original operator-configured account available for migration.
    expected_email = settings.platform_local_email.strip().casefold()
    expected_password = settings.platform_local_password.get_secret_value()
    if settings.app_env == "local" and expected_email and expected_password and secrets.compare_digest(request.email, expected_email) and secrets.compare_digest(request.password, expected_password):
        return _session(request.email, settings.platform_demo_tenant_id)
    raise _UNAUTHORIZED


@router.post("/google")
def google_login(request: GoogleLoginRequest) -> dict[str, object]:
    """Verify Google's signed ID token and issue a Northstar tenant session."""
    client_id = settings.google_oauth_client_id.strip()
    if not client_id:
        raise HTTPException(503, "Google sign-in is not configured on this platform")
    try:
        from google.auth.transport.requests import Request as GoogleRequest
        from google.oauth2 import id_token
        identity = id_token.verify_oauth2_token(request.credential, GoogleRequest(), client_id)
    except ImportError as exc:  # pragma: no cover - deployment dependency guard
        raise HTTPException(503, "Google sign-in dependencies are not installed") from exc
    except Exception as exc:
        raise HTTPException(401, "Google sign-in could not verify this account", headers={"WWW-Authenticate": "Bearer"}) from exc
    email = str(identity.get("email", "")).strip().casefold()
    subject = str(identity.get("sub", ""))
    if identity.get("email_verified") is not True or not email or not subject:
        raise HTTPException(401, "Google must provide a verified email address")
    try:
        tenant_id = account_repository().get_or_create_google_account(email, subject)
    except AccountConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    return _session(email, tenant_id)


def _api_token_tenant(token: str) -> tuple[str, set[str]]:
    try:
        public_id, secret = token.removeprefix("nsp_").split(".", 1)
        if not re.fullmatch(r"[a-f0-9]{32}", public_id) or len(secret) < 32:
            raise _INVALID_API_TOKEN
        record = platform_repository().get_resource_any_tenant("api_tokens", public_id)
        if not record or not isinstance(record.get("config"), dict):
            raise _INVALID_API_TOKEN
        config = record["config"]
        if config.get("revoked_at") or not secrets.compare_digest(str(config.get("token_hash", "")), hashlib.sha256(secret.encode()).hexdigest()):
            raise _INVALID_API_TOKEN
        expires = datetime.fromisoformat(str(config.get("expires_at", "")))
        if expires <= datetime.now(UTC):
            raise _INVALID_API_TOKEN
        scopes = config.get("scopes", [])
        if not isinstance(scopes, list) or any(not isinstance(scope, str) for scope in scopes):
            raise _INVALID_API_TOKEN
        return str(record["tenant_id"]), set(scopes)
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise _INVALID_API_TOKEN from exc


def _required_api_scope(method: str, path: str) -> str | None:
    if path == "/api/v1/workflows": return "workflows:write" if method == "POST" else "workflows:read"
    if path.startswith("/api/v1/workflows/"):
        if path.endswith("/runs"): return "workflows:run" if method == "POST" else "workflows:read"
        if "/runs/" in path: return "workflows:read"
        return "workflows:write" if method in {"POST", "PUT", "DELETE"} else "workflows:read"
    if path.startswith("/api/v1/agents/"):
        if path.endswith("/runs"): return "agents:run" if method == "POST" else "agents:read"
        if "/runs/" in path: return "agents:read"
        return "agents:write" if method in {"POST", "PUT", "DELETE"} else "agents:read"
    if path == "/api/v1/resources/agents": return "agents:read"
    if path == "/api/v1/knowledge/search": return "knowledge:search"
    if path.startswith("/api/v1/knowledge/"): return "knowledge:write"
    if path == "/api/v1/memory/search" or path.startswith("/api/v1/memory/operations") or path.startswith("/api/v1/memory/episodes/"): return "memory:read"
    if path.startswith("/api/v1/memory/"): return "memory:write"
    return "__not_exposed__"


def require_demo_tenant(request: Request, authorization: str | None = Header(default=None)) -> str:
    """Authenticate a browser session or scoped, revocable workspace API token."""
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if provided:
        if provided.startswith("nsp_"):
            tenant_id, scopes = _api_token_tenant(provided)
            required = _required_api_scope(request.method.upper(), request.url.path)
            if required is None or required not in scopes:
                raise HTTPException(403, "This API token does not have permission for this operation")
            return tenant_id
        _email, tenant_id = verify_session(provided)
        return tenant_id
    raise _UNAUTHORIZED


def require_workflow_service_tenant(
    authorization: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None),
) -> str:
    """Authenticate internal Temporal activities and preserve the tenant scope."""
    expected = settings.workflow_management_service_token.get_secret_value()
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if len(expected) < 32:
        raise HTTPException(503, "Workflow service authentication needs a 32-character or longer token")
    if not provided or not secrets.compare_digest(provided, expected):
        raise _INVALID_API_TOKEN
    if not x_tenant_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", x_tenant_id):
        raise HTTPException(400, "A valid X-Tenant-ID header is required")
    return x_tenant_id


@router.get("/me")
def current_user(authorization: str | None = Header(default=None)) -> dict[str, str]:
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if not provided:
        raise _UNAUTHORIZED
    email, tenant_id = verify_session(provided)
    return {"email": email, "tenant_id": tenant_id}
