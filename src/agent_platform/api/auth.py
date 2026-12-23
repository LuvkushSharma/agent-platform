"""Local password sign-in and short-lived signed bearer sessions."""

import base64
import hashlib
import hmac
import json
import secrets
import time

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


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _signing_key() -> bytes:
    value = settings.platform_session_signing_key.get_secret_value()
    if len(value) < 32:
        raise HTTPException(503, "Local sign-in is not configured: session signing key must be at least 32 characters")
    return value.encode("utf-8")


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
        if claims.get("tenant") != settings.platform_demo_tenant_id:
            raise _UNAUTHORIZED
        return claims["sub"], claims["tenant"]
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise _UNAUTHORIZED from exc


@router.post("/login")
def login(request: LoginRequest) -> dict[str, object]:
    """Sign in to the single local development workspace."""
    if settings.app_env != "local":
        raise HTTPException(404, "Local sign-in is only available in local development")
    expected_email = settings.platform_local_email.strip().casefold()
    expected_password = settings.platform_local_password.get_secret_value()
    if not expected_email or not expected_password:
        raise HTTPException(503, "Configure PLATFORM_LOCAL_EMAIL and PLATFORM_LOCAL_PASSWORD for local sign-in")
    submitted_email = str(request.email).casefold()
    if not secrets.compare_digest(submitted_email, expected_email) or not secrets.compare_digest(request.password, expected_password):
        raise _UNAUTHORIZED
    token = issue_session(submitted_email, settings.platform_demo_tenant_id)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": settings.platform_session_ttl_seconds,
        "user": {"email": submitted_email, "tenant_id": settings.platform_demo_tenant_id},
    }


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


@router.get("/me")
def current_user(authorization: str | None = Header(default=None)) -> dict[str, str]:
    if settings.app_env != "local":
        raise HTTPException(404, "Local sign-in is only available in local development")
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if not provided:
        raise _UNAUTHORIZED
    email, tenant_id = verify_session(provided)
    return {"email": email, "tenant_id": tenant_id}
