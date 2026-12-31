"""Tenant-owned access tokens for Northstar's public integration API."""

from datetime import UTC, datetime, timedelta
import hashlib
import secrets
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from agent_platform.api.auth import require_demo_tenant
from agent_platform.persistence import platform_repository

router = APIRouter(prefix="/api/v1/developer", tags=["developer access"])
ALLOWED_SCOPES = {"workflows:read", "workflows:run", "agents:read", "agents:run", "knowledge:search", "memory:read", "memory:write"}


class TokenCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    expires_in_days: int
    scopes: list[str] = Field(min_length=1, max_length=7)

    @field_validator("expires_in_days")
    @classmethod
    def expiry_choice(cls, value: int) -> int:
        if value not in {30, 60, 90}:
            raise ValueError("Choose an expiry of 30, 60, or 90 days")
        return value

    @field_validator("scopes")
    @classmethod
    def valid_scopes(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value) or set(value) - ALLOWED_SCOPES:
            raise ValueError("One or more API scopes are invalid")
        return value


def public_token(item: dict) -> dict:
    config = item.get("config", {})
    return {
        "id": item["id"], "name": item["name"],
        "created_at": config["created_at"], "expires_at": config["expires_at"],
        "revoked_at": config.get("revoked_at"), "scopes": config.get("scopes", []),
        "status": "revoked" if config.get("revoked_at") else "expired" if datetime.fromisoformat(config["expires_at"]) <= datetime.now(UTC) else "active",
    }


@router.get("/api-tokens")
def list_api_tokens(tenant: str = Depends(require_demo_tenant)) -> list[dict]:
    return [public_token(item) for item in platform_repository().list_resources(tenant, "api_tokens")]


@router.post("/api-tokens", status_code=201)
def create_api_token(body: TokenCreate, tenant: str = Depends(require_demo_tenant)) -> dict:
    now = datetime.now(UTC)
    token_id = uuid.uuid4().hex
    secret = secrets.token_urlsafe(32)
    value = f"nsp_{token_id}.{secret}"
    item = {
        "id": token_id, "name": body.name.strip(),
        "config": {
            "token_hash": hashlib.sha256(secret.encode()).hexdigest(),
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(days=body.expires_in_days)).isoformat(),
            "scopes": body.scopes,
        },
    }
    platform_repository().create_resource(tenant, "api_tokens", item)
    return {**public_token(item), "token": value}


@router.delete("/api-tokens/{token_id}", status_code=204)
def revoke_api_token(token_id: str, tenant: str = Depends(require_demo_tenant)) -> None:
    repo = platform_repository()
    item = repo.get_resource(tenant, "api_tokens", token_id)
    if item is None:
        raise HTTPException(404, "API token not found")
    config = dict(item.get("config", {}))
    if not config.get("revoked_at"):
        config["revoked_at"] = datetime.now(UTC).isoformat()
        item["config"] = config
        repo.update_resource(tenant, "api_tokens", token_id, item)
