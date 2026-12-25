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
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode

from fastapi import APIRouter, Header, HTTPException, Response, status
from pydantic import BaseModel, Field, field_validator

from agent_platform.accounts import AccountConflict, SQLiteAccountRepository, account_repository
from agent_platform.config import settings
from agent_platform.email_service import get_email_sender, password_reset_email, verification_email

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


class GoogleLoginRequest(BaseModel):
    credential: str = Field(min_length=20, max_length=8192, repr=False)


class TokenRequest(BaseModel):
    token: str = Field(min_length=20, max_length=512, repr=False)


class ResetPasswordRequest(TokenRequest):
    new_password: str = Field(min_length=10, max_length=1024, repr=False)


class EmailRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return LoginRequest.validate_email(value)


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


def _email_enabled() -> bool:
    return bool(settings.resend_api_key.get_secret_value().strip())


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _send_account_email(email: str, token: str, *, reset: bool) -> None:
    query = urlencode({"reset_password" if reset else "verify_email": token})
    url = f"{settings.console_public_url.rstrip('/')}/?{query}"
    subject, html, text = password_reset_email(url) if reset else verification_email(url)
    try:
        get_email_sender().send(to=email, subject=subject, html=html, text=text)
    except Exception as exc:
        raise HTTPException(503, "Account email could not be sent. Check the email service configuration and try again.") from exc


@router.post("/signup", status_code=201)
def signup(request: SignupRequest, response: Response) -> dict[str, object]:
    """Create an account and private tenant; hosted accounts require email confirmation."""
    if settings.app_env != "local" and settings.platform_storage_provider.strip().casefold() != "mongodb":
        raise HTTPException(503, "Hosted registration requires MongoDB persistence")
    verification_required = settings.app_env != "local" or _email_enabled()
    if verification_required and not _email_enabled():
        raise HTTPException(503, "Email verification is not configured on this platform")
    tenant_id = "tenant-" + uuid.uuid4().hex
    token = secrets.token_urlsafe(32) if verification_required else None
    now = datetime.now(UTC)
    try:
        account_repository().create_password_account(
            request.email, tenant_id, _hash_password(request.password),
            email_verified=not verification_required,
            verification_token_hash=_token_hash(token) if token else None,
            verification_expires_at=now + timedelta(hours=24) if token else None,
        )
    except AccountConflict as exc:
        existing = account_repository().find_by_email(request.email)
        if (
            verification_required
            and existing is not None
            and existing.get("email_verified", True) in (False, 0)
            and existing.get("password_hash")
            and _password_matches(request.password, str(existing["password_hash"]))
        ):
            retry_token = secrets.token_urlsafe(32)
            if account_repository().set_verification_token(
                request.email, _token_hash(retry_token), now + timedelta(hours=24)
            ):
                _send_account_email(request.email, retry_token, reset=False)
                response.status_code = status.HTTP_202_ACCEPTED
                return {"message": "A fresh verification link was sent to your inbox."}
        raise HTTPException(409, "An account with this email already exists") from exc
    if token:
        _send_account_email(request.email, token, reset=False)
        response.status_code = status.HTTP_202_ACCEPTED
        return {"message": "Check your inbox for a link to verify your Northstar account."}
    return _session(request.email, tenant_id)


@router.post("/login")
def login(request: LoginRequest) -> dict[str, object]:
    """Verify a persisted local account and issue a tenant-scoped session."""
    row = account_repository().find_by_email(request.email)
    if row is not None:
        tenant_id, password_hash = row.get("tenant_id"), row.get("password_hash")
        if password_hash and _password_matches(request.password, str(password_hash)):
            if row.get("email_verified", True) is not True and row.get("email_verified", True) != 1:
                raise HTTPException(403, "Confirm your email before signing in. You can request a new verification link.")
            return _session(request.email, tenant_id)
        raise _UNAUTHORIZED
    # Keep the original operator-configured account available for migration.
    expected_email = settings.platform_local_email.strip().casefold()
    expected_password = settings.platform_local_password.get_secret_value()
    if settings.app_env == "local" and expected_email and expected_password and secrets.compare_digest(request.email, expected_email) and secrets.compare_digest(request.password, expected_password):
        return _session(request.email, settings.platform_demo_tenant_id)
    raise _UNAUTHORIZED


@router.post("/verify-email")
def verify_email(request: TokenRequest) -> dict[str, object]:
    row = account_repository().consume_email_verification(_token_hash(request.token), datetime.now(UTC))
    if row is None:
        raise HTTPException(400, "This verification link is invalid or expired. Request a new one and try again.")
    return _session(str(row["email"]), str(row["tenant_id"]))


@router.post("/resend-verification")
def resend_verification(request: EmailRequest) -> dict[str, str]:
    if not _email_enabled():
        raise HTTPException(503, "Account email is not configured on this platform")
    email = request.email
    row = account_repository().find_by_email(email)
    if row and row.get("email_verified", True) in (False, 0) and row.get("password_hash"):
        token = secrets.token_urlsafe(32)
        if account_repository().set_verification_token(email, _token_hash(token), datetime.now(UTC) + timedelta(hours=24)):
            _send_account_email(email, token, reset=False)
    return {"message": "If an unverified account exists, a fresh verification link has been sent."}


@router.post("/forgot-password")
def forgot_password(request: EmailRequest) -> dict[str, str]:
    if not _email_enabled():
        raise HTTPException(503, "Account email is not configured on this platform")
    row = account_repository().find_by_email(request.email)
    if row and row.get("email_verified", True) in (True, 1) and row.get("password_hash"):
        token = secrets.token_urlsafe(32)
        if account_repository().set_password_reset_token(request.email, _token_hash(token), datetime.now(UTC) + timedelta(minutes=30)):
            _send_account_email(request.email, token, reset=True)
    return {"message": "If a verified account exists for this email, a password reset link has been sent."}


@router.post("/reset-password")
def reset_password(request: ResetPasswordRequest) -> dict[str, str]:
    updated = account_repository().reset_password(_token_hash(request.token), _hash_password(request.new_password), datetime.now(UTC))
    if not updated:
        raise HTTPException(400, "This password reset link is invalid, expired, or already used.")
    return {"message": "Your password has been updated. Sign in with your new password."}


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


def require_demo_tenant(authorization: str | None = Header(default=None)) -> str:
    """Authenticate a signed user session and return its signed tenant."""
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if provided:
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
        raise _UNAUTHORIZED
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
