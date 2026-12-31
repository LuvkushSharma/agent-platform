"""Contract tests for the platform's workflow facade."""

from fastapi.testclient import TestClient
import httpx

from pydantic import SecretStr
import pytest

from agent_platform.api.auth import issue_session
from agent_platform.config import settings
from agent_platform.main import app


def _auth_headers():
    return {"Authorization": f"Bearer {issue_session('developer@example.local', 'tenant-a')}"}


def _configure_session(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "platform_session_signing_key", SecretStr("test-session-signing-key-is-32-bytes-long"))
    monkeypatch.setattr(settings, "platform_session_ttl_seconds", 3600)


def test_workflow_list_forwards_platform_tenant_and_internal_token(monkeypatch):
    _configure_session(monkeypatch)
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "workflow_management_service_token", type(settings.workflow_management_service_token)("test-internal-service-token-is-at-least-32-chars"))
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[])

    with TestClient(app) as client:
        app.state.workflow_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        response = client.get("/api/v1/workflows", headers=_auth_headers())
        client.portal.call(app.state.workflow_client.aclose)
    assert response.status_code == 200
    assert response.json() == []
    assert requests[0].headers["authorization"] == "Bearer test-internal-service-token-is-at-least-32-chars"
    assert requests[0].headers["x-tenant-id"] == "tenant-a"


def test_workflow_api_rejects_missing_signed_session(monkeypatch):
    _configure_session(monkeypatch)
    with TestClient(app) as client:
        response = client.get("/api/v1/workflows")
    assert response.status_code == 401


def test_legacy_plain_bearer_key_is_not_accepted(monkeypatch):
    _configure_session(monkeypatch)
    with TestClient(app) as client:
        response = client.get("/api/v1/workflows", headers={"Authorization": "Bearer test-key"})
    assert response.status_code == 401


def test_workflow_api_rejects_local_sessions_outside_local(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "production")
    with pytest.raises(RuntimeError, match="PLATFORM_STORAGE_PROVIDER=mongodb"):
        with TestClient(app):
            pass


def test_workflow_creation_forwards_graph_to_internal_service(monkeypatch):
    _configure_session(monkeypatch)
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "workflow_management_service_token", type(settings.workflow_management_service_token)("test-internal-service-token-is-at-least-32-chars"))
    observed = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request)
        return httpx.Response(201, json={"id": "wf-1", "name": "Example"})

    with TestClient(app) as client:
        app.state.workflow_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        response = client.post(
            "/api/v1/workflows",
            headers=_auth_headers(),
            json={
                "name": "Example",
                "definition": {
                    "schema_version": 1,
                    "nodes": [{"id": "start", "type": "manual_trigger", "config": {}}],
                    "edges": [],
                },
            },
        )
        client.portal.call(app.state.workflow_client.aclose)
    assert response.status_code == 201
    assert observed[0].headers["authorization"] == "Bearer test-internal-service-token-is-at-least-32-chars"
    assert observed[0].headers["x-tenant-id"] == "tenant-a"
    assert response.json()["id"] == "wf-1"


def test_new_version_request_is_scoped_and_forwarded(monkeypatch):
    _configure_session(monkeypatch)
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "workflow_management_service_token", type(settings.workflow_management_service_token)("test-internal-service-token-is-at-least-32-chars"))
    observed = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request)
        return httpx.Response(201, json={"id": "version-2", "version_number": 2, "status": "draft"})

    with TestClient(app) as client:
        app.state.workflow_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        response = client.post(
            "/api/v1/workflows/wf-1/versions",
            headers=_auth_headers(),
            json={},
        )
        client.portal.call(app.state.workflow_client.aclose)
    assert response.status_code == 201
    assert observed[0].url.path == "/internal/v1/workflows/wf-1/versions"
    assert observed[0].headers["x-tenant-id"] == "tenant-a"


def test_workflow_delete_is_forwarded_and_tenant_scoped(monkeypatch):
    _configure_session(monkeypatch)
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "workflow_management_service_token", type(settings.workflow_management_service_token)("test-internal-service-token-is-at-least-32-chars"))
    observed = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request)
        return httpx.Response(204)

    with TestClient(app) as client:
        app.state.workflow_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        response = client.delete("/api/v1/workflows/wf-1", headers=_auth_headers())
        client.portal.call(app.state.workflow_client.aclose)
    assert response.status_code == 204
    assert observed[0].method == "DELETE"
    assert observed[0].url.path == "/internal/v1/workflows/wf-1"
    assert observed[0].headers["x-tenant-id"] == "tenant-a"
