"""Contract tests for the platform's workflow facade."""

from fastapi.testclient import TestClient
import httpx

from agent_platform.config import settings
from agent_platform.main import app


def test_workflow_list_forwards_platform_tenant_and_internal_token(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "platform_demo_api_key", type(settings.platform_demo_api_key)("platform-key"))
    monkeypatch.setattr(settings, "workflow_management_service_token", type(settings.workflow_management_service_token)("internal-key"))
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[])

    with TestClient(app) as client:
        app.state.workflow_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        response = client.get("/api/v1/workflows", headers={"Authorization": "Bearer platform-key"})
        client.portal.call(app.state.workflow_client.aclose)
    assert response.status_code == 200
    assert response.json() == []
    assert requests[0].headers["authorization"] == "Bearer internal-key"
    assert requests[0].headers["x-tenant-id"] == "tenant-a"


def test_workflow_api_rejects_missing_demo_key(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "platform_demo_api_key", type(settings.platform_demo_api_key)("platform-key"))
    with TestClient(app) as client:
        response = client.get("/api/v1/workflows")
    assert response.status_code == 401


def test_workflow_api_rejects_demo_auth_outside_local(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(settings, "platform_demo_api_key", type(settings.platform_demo_api_key)("platform-key"))
    with TestClient(app) as client:
        response = client.get("/api/v1/workflows", headers={"Authorization": "Bearer platform-key"})
    assert response.status_code == 503


def test_workflow_creation_forwards_graph_to_internal_service(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "platform_demo_api_key", type(settings.platform_demo_api_key)("platform-key"))
    monkeypatch.setattr(settings, "workflow_management_service_token", type(settings.workflow_management_service_token)("internal-key"))
    observed = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request)
        return httpx.Response(201, json={"id": "wf-1", "name": "Example"})

    with TestClient(app) as client:
        app.state.workflow_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        response = client.post(
            "/api/v1/workflows",
            headers={"Authorization": "Bearer platform-key"},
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
    assert observed[0].headers["authorization"] == "Bearer internal-key"
    assert observed[0].headers["x-tenant-id"] == "tenant-a"
    assert response.json()["id"] == "wf-1"


def test_new_version_request_is_scoped_and_forwarded(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "platform_demo_api_key", type(settings.platform_demo_api_key)("platform-key"))
    monkeypatch.setattr(settings, "workflow_management_service_token", type(settings.workflow_management_service_token)("internal-key"))
    observed = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request)
        return httpx.Response(201, json={"id": "version-2", "version_number": 2, "status": "draft"})

    with TestClient(app) as client:
        app.state.workflow_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        response = client.post(
            "/api/v1/workflows/wf-1/versions",
            headers={"Authorization": "Bearer platform-key"},
            json={},
        )
        client.portal.call(app.state.workflow_client.aclose)
    assert response.status_code == 201
    assert observed[0].url.path == "/internal/v1/workflows/wf-1/versions"
    assert observed[0].headers["x-tenant-id"] == "tenant-a"
