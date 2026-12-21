"""Local demo authentication. Replace with tenant identity before deployment."""

import secrets

from fastapi import Header, HTTPException, status

from agent_platform.config import settings


def require_demo_tenant(authorization: str | None = Header(default=None)) -> str:
    """Authenticate a local demo API key and return its configured tenant."""
    expected = settings.platform_demo_api_key.get_secret_value()
    if settings.app_env != "local":
        raise HTTPException(status_code=503, detail="Demo authentication is local-only")
    if not expected:
        raise HTTPException(status_code=503, detail="Platform demo authentication is not configured")
    provided = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Valid platform API authorization is required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return settings.platform_demo_tenant_id
