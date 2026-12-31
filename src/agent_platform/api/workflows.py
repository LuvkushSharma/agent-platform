"""Tenant-scoped facade over the internal workflow management API."""

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field
from typing import Any, Literal

from agent_platform.api.auth import require_demo_tenant
from agent_platform.config import settings

router = APIRouter(prefix="/api/v1/workflows", tags=["workflows"])


class Definition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = Field(default=1, ge=1, le=1)
    nodes: list[dict] = Field(min_length=1, max_length=200)
    edges: list[dict] = Field(default_factory=list, max_length=500)


class WorkflowCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    definition: Definition
    editor_state: dict = Field(default_factory=dict)


class WorkflowTransition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_status: Literal["active", "shadow", "archived"]


class WorkflowVersionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    definition: Definition
    editor_state: dict[str, Any] = Field(default_factory=dict)


class WorkflowVersionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    definition: Definition | None = None
    editor_state: dict[str, Any] | None = None


async def _forward(request: Request, method: str, path: str, tenant_id: str, **kwargs):
    token = settings.workflow_management_service_token.get_secret_value()
    if not token:
        raise HTTPException(status_code=503, detail="Workflow service connection is not configured")
    client: httpx.AsyncClient = request.app.state.workflow_client
    try:
        response = await client.request(
            method,
            f"{settings.workflow_management_base_url.rstrip('/')}{path}",
            headers={"Authorization": f"Bearer {token}", "X-Tenant-ID": tenant_id},
            **kwargs,
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Workflow service timed out") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Workflow service is unavailable") from exc
    if response.status_code >= 500:
        raise HTTPException(status_code=502, detail="Workflow service returned an error")
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", "Workflow request failed")
        except ValueError:
            detail = "Workflow request failed"
        raise HTTPException(status_code=response.status_code, detail=detail)
    return response.json() if response.content else None


@router.get("")
async def list_workflows(request: Request, tenant_id: str = Depends(require_demo_tenant)):
    return await _forward(request, "GET", "/internal/v1/workflows", tenant_id)


@router.post("", status_code=201)
async def create_workflow(
    body: WorkflowCreate,
    request: Request,
    tenant_id: str = Depends(require_demo_tenant),
):
    return await _forward(
        request,
        "POST",
        "/internal/v1/workflows",
        tenant_id,
        json=body.model_dump(mode="json"),
    )


@router.get("/{workflow_id}")
async def get_workflow(
    workflow_id: str,
    request: Request,
    tenant_id: str = Depends(require_demo_tenant),
):
    return await _forward(request, "GET", f"/internal/v1/workflows/{workflow_id}", tenant_id)


@router.delete("/{workflow_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_workflow(
    workflow_id: str,
    request: Request,
    tenant_id: str = Depends(require_demo_tenant),
) -> Response:
    await _forward(request, "DELETE", f"/internal/v1/workflows/{workflow_id}", tenant_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{workflow_id}/versions", status_code=201)
async def create_version(
    workflow_id: str,
    body: WorkflowVersionCreate,
    request: Request,
    tenant_id: str = Depends(require_demo_tenant),
):
    return await _forward(
        request,
        "POST",
        f"/internal/v1/workflows/{workflow_id}/versions",
        tenant_id,
        json=body.model_dump(mode="json", exclude_none=True),
    )


@router.put("/{workflow_id}/versions/{version_number}")
async def update_draft(
    workflow_id: str,
    version_number: int,
    body: WorkflowVersionUpdate,
    request: Request,
    tenant_id: str = Depends(require_demo_tenant),
):
    return await _forward(
        request,
        "PUT",
        f"/internal/v1/workflows/{workflow_id}/versions/{version_number}",
        tenant_id,
        json=body.model_dump(mode="json"),
    )


@router.post("/{workflow_id}/versions/{version_number}/transitions")
async def transition_version(
    workflow_id: str,
    version_number: int,
    body: WorkflowTransition,
    request: Request,
    tenant_id: str = Depends(require_demo_tenant),
):
    return await _forward(
        request,
        "POST",
        f"/internal/v1/workflows/{workflow_id}/versions/{version_number}/transitions",
        tenant_id,
        json=body.model_dump(mode="json"),
    )
