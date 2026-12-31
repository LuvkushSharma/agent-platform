"""Agent run and bounded handoff API contract tests."""

import asyncio
import json

from fastapi.testclient import TestClient
from fastapi import HTTPException
from pydantic import SecretStr
import pytest
from cryptography.fernet import Fernet

from agent_platform.api import agents as runtime
from agent_platform.api.credential_vault import decrypt_credential
from agent_platform.api import studio as knowledge
from agent_platform.api.vector_store import PineconeAdapter
from agent_platform.api.auth import issue_session
from agent_platform.config import settings
from agent_platform.main import app


def _configure(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "platform_session_signing_key", SecretStr("test-session-signing-key-is-32-bytes-long"))


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {issue_session('developer@example.local', 'tenant-a')}"}


def _create_agent(client: TestClient, name: str, prompt: str, tools=None, memory_enabled: bool = False) -> str:
    response = client.post(
        "/api/v1/resources/agents",
        headers=_auth_headers(),
        json={"name": name, "config": {"system_prompt": prompt, "status": "draft", "tools": tools if tools is not None else ["delegate_to_agent"], "memory_enabled": memory_enabled, "memory_types": ["episodic", "semantic", "procedural"] if memory_enabled else []}},
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_knowledge_search_accepts_bounded_top_k(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    observed = []

    async def query(tenant, query_text, limit=5):
        observed.append((tenant, query_text, limit))
        return [
            {"score": 0.41, "payload": {"text": "lower match"}},
            {"score": 0.92, "payload": {"text": "best match"}},
        ][:limit]

    monkeypatch.setattr(knowledge, "_knowledge_query", query)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/knowledge/search",
            headers=_auth_headers(),
            json={"query": "founding date", "top_k": 2},
        )
        invalid = client.post(
            "/api/v1/knowledge/search",
            headers=_auth_headers(),
            json={"query": "founding date", "top_k": 21},
        )

    assert response.status_code == 200
    assert observed == [("tenant-a", "founding date", 2)]
    assert invalid.status_code == 422


def test_knowledge_query_orders_passages_by_similarity(monkeypatch):
    monkeypatch.setattr(knowledge.vector_store, "get_config", lambda tenant: {"provider": "pinecone"})
    monkeypatch.setattr(knowledge.vector_store, "embedding_model_for", lambda config, fallback: "model")
    monkeypatch.setattr(knowledge.vector_store, "uses_integrated_embeddings", lambda config: True)

    async def query(config, **kwargs):
        return [
            {"score": 0.4, "payload": {"text": "lower match"}},
            {"score": 0.9, "payload": {"text": "best match"}},
        ]

    monkeypatch.setattr(knowledge.vector_store, "query", query)
    results = asyncio.run(knowledge._knowledge_query("tenant-a", "founding date", 1))
    assert [item["payload"]["text"] for item in results] == ["best match"]


def test_active_agent_can_delegate_to_active_specialist_and_saves_trace(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    with TestClient(app) as client:
        headers = _auth_headers()
        parent_id = _create_agent(client, "Coordinator", "Route specialist work and summarize it.")
        child_id = _create_agent(client, "Policy specialist", "Answer policy questions.")
        assert client.post(f"/api/v1/agents/{parent_id}/activate", headers=headers).status_code == 200
        assert client.post(f"/api/v1/agents/{child_id}/activate", headers=headers).status_code == 200

        calls = []

        async def model(messages, tools, profile):
            calls.append((messages, tools))
            system_prompt = messages[0]["content"]
            if system_prompt == "Route specialist work and summarize it." and len(messages) == 2:
                return {
                    "content": None,
                    "tool_calls": [{
                        "id": "call-specialist",
                        "function": {
                            "name": "delegate_to_agent",
                            "arguments": json.dumps({"agent_id": child_id, "task": "Find the relevant policy."}),
                        },
                    }],
                }
            if system_prompt == "Answer policy questions.":
                return {"content": "The policy allows a 30-day return."}
            return {"content": "The specialist says the policy allows a 30-day return."}

        monkeypatch.setattr(runtime, "request_model", model)
        response = client.post(
            f"/api/v1/agents/{parent_id}/runs",
            headers=headers,
            json={"message": "What is the return window?", "user_id": "user-1"},
        )

        assert response.status_code == 201
        run = response.json()
        assert run["output"] == "The specialist says the policy allows a 30-day return."
        assert [step["agent_id"] for step in run["trace"]] == [parent_id, child_id]
        assert run["trace"][0]["handoffs"][0]["result"] == "The policy allows a 30-day return."
        listed = client.get(f"/api/v1/agents/{parent_id}/runs", headers=headers)
        assert listed.status_code == 200
        assert listed.json()[0]["id"] == run["id"]
        assert len(calls) == 3


def test_profile_provider_overrides_use_backend_credentials(monkeypatch):
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("openrouter-secret"))
    monkeypatch.setattr(settings, "google_api_key", SecretStr("google-secret"))
    monkeypatch.setattr(settings, "studio_llm_api_key", SecretStr("default-secret"))
    monkeypatch.setattr(settings, "studio_llm_base_url", "https://default.example/v1")
    monkeypatch.setattr(settings, "studio_llm_model", "default-model")

    base, key, model = runtime.resolve_provider({"config": {"model_provider": "openrouter", "model": "openai/gpt-4o-mini"}})
    assert (base, key, model) == ("https://openrouter.ai/api/v1", "openrouter-secret", "openai/gpt-4o-mini")

    base, key, model = runtime.resolve_provider({"config": {"model_provider": "google"}})
    assert base == settings.google_llm_base_url
    assert key == "google-secret"
    assert model == settings.google_llm_model

    base, key, model = runtime.resolve_provider({"config": {"model_provider": "workspace_default"}})
    assert (base, key, model) == ("https://default.example/v1", "default-secret", "default-model")


def test_profile_provider_requires_its_server_side_key(monkeypatch):
    monkeypatch.setattr(settings, "google_api_key", SecretStr(""))
    with pytest.raises(HTTPException) as error:
        runtime.resolve_provider({"config": {"model_provider": "google"}})
    assert error.value.status_code == 503
    assert "GOOGLE_API_KEY" in error.value.detail


def test_unknown_profile_provider_is_rejected():
    with pytest.raises(HTTPException) as error:
        runtime.resolve_provider({"config": {"model_provider": "unknown"}})
    assert error.value.status_code == 422


def test_knowledge_document_can_be_indexed_listed_and_deleted(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "embedding_api_key", SecretStr("embedding-test"))
    monkeypatch.setattr(settings, "embedding_model", "test-embed")
    vector_calls = []
    pinecone_config = {"provider": "pinecone", "endpoint": "https://index.example.test", "index": "knowledge", "api_key": "secret"}

    async def vectors(texts):
        assert texts == ["A useful handbook section."]
        return [[0.1, 0.2, 0.3]]

    async def upsert(config, **kwargs):
        vector_calls.append(("upsert", config, kwargs))

    async def delete_document(config, **kwargs):
        vector_calls.append(("delete", config, kwargs))

    monkeypatch.setattr(knowledge, "vectors", vectors)
    monkeypatch.setattr(knowledge, "_configured_vector_store", lambda tenant: pinecone_config)
    monkeypatch.setattr(knowledge.vector_store, "upsert", upsert)
    monkeypatch.setattr(knowledge.vector_store, "delete_document", delete_document)
    with TestClient(app) as client:
        headers = _auth_headers()
        created = client.post("/api/v1/knowledge/documents", headers=headers, json={
            "name": "Handbook", "text": "  A useful handbook section.  ",
        })
        assert created.status_code == 201
        document = created.json()
        assert document["config"]["chunks"] == 1
        listed = client.get("/api/v1/resources/documents", headers=headers)
        assert [item["id"] for item in listed.json()] == [document["id"]]
        deleted = client.delete(f"/api/v1/knowledge/documents/{document['id']}", headers=headers)
        assert deleted.status_code == 204
        assert client.get("/api/v1/resources/documents", headers=headers).json() == []
        assert [call[0] for call in vector_calls] == ["upsert", "delete"]
        assert vector_calls[0][2]["tenant"] == "tenant-a"
        assert vector_calls[0][2]["vectors"] is None
        assert vector_calls[0][2]["model"] == "pinecone/llama-text-embed-v2"
        assert vector_calls[1][2]["tenant"] == "tenant-a"


def test_pinecone_integrated_embedding_adapter_batches_documents_and_searches(monkeypatch):
    adapter = PineconeAdapter({
        "endpoint": "https://index.example.test",
        "index": "knowledge",
        "api_key": "secret",
    })
    calls = []

    class Response:
        def json(self):
            return {"result": {"hits": [{
                "_id": "doc-0",
                "_score": 0.91,
                "fields": {"chunk_text": "Useful passage", "document_id": "doc", "source": "Guide", "chunk": 0},
            }]}}

    async def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return Response()

    monkeypatch.setattr(adapter, "_request", request)
    async def exercise_adapter():
        assert adapter.uses_integrated_embeddings is True
        await adapter.upsert(tenant="tenant-a", model=adapter.embedding_model, chunks=[f"chunk {i}" for i in range(97)], vectors=None, document_id="doc", source="Guide")
        assert [len(call[2]["json_body"]["documents"]) for call in calls] == [96, 1]
        assert calls[0][1].endswith("/namespaces/tenant-a/documents/upsert")
        assert calls[0][2]["json_body"]["documents"][0]["chunk_text"] == "chunk 0"

        results = await adapter.query(tenant="tenant-a", model=adapter.embedding_model, vector=None, query_text="How does it work?", limit=3)
        assert results == [{"id": "doc-0", "score": 0.91, "payload": {"text": "Useful passage", "document_id": "doc", "source": "Guide", "chunk": 0}}]
        assert calls[-1][2]["json_body"]["score_by"] == [{"type": "embed", "fields": ["chunk_text"], "query": "How does it work?"}]

        await adapter.delete_document(tenant="tenant-a", document_id="doc")
        assert calls[-1][1].endswith("/namespaces/tenant-a/documents/delete")
        assert calls[-1][2]["json_body"] == {"filter": {"document_id": {"$eq": "doc"}}}

    asyncio.run(exercise_adapter())


def test_custom_http_tool_is_tenant_scoped_and_can_be_deleted(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "platform_tool_secret_env_allowlist", "SHIPMENTS_API_KEY")
    with TestClient(app) as client:
        headers = _auth_headers()
        created = client.post("/api/v1/gateway/tools", headers=headers, json={
            "name": "Shipment lookup",
            "description": "Look up a shipment by its reference number.",
            "method": "POST",
            "url": "https://shipping.example.test/api/search",
            "input_schema": {"type": "object", "properties": {"reference": {"type": "string"}}, "required": ["reference"]},
            "auth_env_var": "SHIPMENTS_API_KEY",
        })
        assert created.status_code == 201
        tool = created.json()
        assert tool["id"].startswith("custom_")
        assert "secret" not in json.dumps(tool).casefold()
        listed = client.get("/api/v1/gateway/tools", headers=headers)
        assert next(item for item in listed.json() if item["id"] == tool["id"])["available"] is False
        assert client.delete(f"/api/v1/gateway/tools/{tool['id']}", headers=headers).status_code == 204
        assert tool["id"] not in {item["id"] for item in client.get("/api/v1/gateway/tools", headers=headers).json()}


def test_custom_tool_secret_reference_must_be_operator_allowlisted(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    with TestClient(app) as client:
        response = client.post("/api/v1/gateway/tools", headers=_auth_headers(), json={
            "name": "Shipment lookup",
            "description": "Look up a shipment by its reference number.",
            "method": "GET",
            "url": "https://shipping.example.test/api/search",
            "auth_env_var": "SHIPMENTS_API_KEY",
        })
    assert response.status_code == 422
    assert "PLATFORM_TOOL_SECRET_ENV_ALLOWLIST" in response.json()["detail"]


def test_custom_tool_secret_is_encrypted_at_rest_and_never_returned(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    secret = "user-provided-example-bearer-token"
    monkeypatch.setattr(settings, "platform_credential_encryption_key", SecretStr(Fernet.generate_key().decode("ascii")))
    with TestClient(app) as client:
        response = client.post("/api/v1/gateway/tools", headers=_auth_headers(), json={
            "name": "Private shipment lookup",
            "description": "Find a shipment by its reference number.",
            "method": "GET",
            "url": "https://shipping.example.test/api/search",
            "auth_secret": secret,
        })
    assert response.status_code == 201
    assert secret not in response.text
    from agent_platform.persistence import platform_repository
    saved = platform_repository().get_resource("tenant-a", "gateway_tools", response.json()["id"])
    assert saved is not None
    saved_text = json.dumps(saved)
    assert secret not in saved_text
    encrypted = saved["config"]["auth_secret_encrypted"]
    assert decrypt_credential(encrypted) == secret


def test_agent_can_call_selected_custom_http_tool(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    with TestClient(app) as client:
        headers = _auth_headers()
        tool = client.post("/api/v1/gateway/tools", headers=headers, json={
            "name": "Shipment lookup",
            "description": "Look up a shipment by its reference number.",
            "method": "POST",
            "url": "https://shipping.example.test/api/search",
            "input_schema": {"type": "object", "properties": {"reference": {"type": "string"}}, "required": ["reference"]},
        }).json()
        agent_id = _create_agent(client, "Shipment assistant", "Look up shipment status.", [tool["id"]])
        assert client.post(f"/api/v1/agents/{agent_id}/activate", headers=headers).status_code == 200
        seen = []

        async def model(messages, tools, profile):
            seen.extend(tools)
            if len(messages) == 2:
                return {"tool_calls": [{"id": "shipment-call", "function": {"name": tool["id"], "arguments": json.dumps({"reference": "LOAD-42"})}}]}
            return {"content": "Shipment LOAD-42 arrives at 15:00 UTC."}

        async def execute(custom_tool, arguments):
            assert custom_tool["id"] == tool["id"]
            assert arguments == {"reference": "LOAD-42"}
            return {"status": "in_transit", "eta": "15:00 UTC"}

        monkeypatch.setattr(runtime, "request_model", model)
        monkeypatch.setattr(runtime, "call_custom_tool", execute)
        run = client.post(f"/api/v1/agents/{agent_id}/runs", headers=headers, json={"message": "Check LOAD-42"}).json()
        assert seen[0]["function"]["name"] == tool["id"]
        assert run["trace"][0]["tool_calls"][0]["output"]["status"] == "in_transit"


def test_custom_tool_rejects_insecure_or_invalid_configuration(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    with TestClient(app) as client:
        headers = _auth_headers()
        payload = {"name": "Bad endpoint", "description": "This is sufficiently descriptive.", "method": "POST", "url": "http://example.com/private", "input_schema": {"type": "object", "properties": {}}}
        response = client.post("/api/v1/gateway/tools", headers=headers, json=payload)
        assert response.status_code == 422


def test_workflow_service_can_run_agent_with_signed_tenant_scope(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    workflow_token = "workflow-service-test-token-at-least-32-characters"
    monkeypatch.setattr(settings, "workflow_management_service_token", type(settings.workflow_management_service_token)(workflow_token))
    async def model(messages, tools, profile):
        return {"content": "Agent result for the workflow."}
    monkeypatch.setattr(runtime, "request_model", model)
    with TestClient(app) as client:
        headers = _auth_headers()
        agent_id = _create_agent(client, "Workflow agent", "Summarize workflow inputs.", [])
        client.post(f"/api/v1/agents/{agent_id}/activate", headers=headers)
        denied = client.post(f"/api/v1/agents/internal/{agent_id}/runs", headers={"Authorization": "Bearer wrong", "X-Tenant-ID": "tenant-a"}, json={"message": "hello"})
        assert denied.status_code == 401
        result = client.post(f"/api/v1/agents/internal/{agent_id}/runs", headers={"Authorization": f"Bearer {workflow_token}", "X-Tenant-ID": "tenant-a"}, json={"message": "Summarize these steps"})
        assert result.status_code == 201
        assert result.json()["output"] == "Agent result for the workflow."


def test_memory_tool_is_allowlisted_scoped_and_traced(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    calls = []
    pinecone_config = {"provider": "pinecone", "endpoint": "https://index.example.test", "index": "knowledge", "api_key": "secret"}
    async def memory(method, path, *, tenant, body=None, **kwargs):
        calls.append((method, path, tenant, body))
        if path == "/v1/episodes":
            return {"episode_id": "episode-1", "operation_id": "operation-1", "status": "pending"}
        return {"results": [{"content": "Prefers concise answers."}]}
    monkeypatch.setattr(runtime, "_memory_call", memory)
    with TestClient(app) as client:
        headers = _auth_headers()
        agent_id = _create_agent(client, "Memory user", "Use memory", ["search_memory"], memory_enabled=True)
        client.post(f"/api/v1/agents/{agent_id}/activate", headers=headers)
        responses = iter([
            {"tool_calls": [{"id": "memory-1", "function": {"name": "search_memory", "arguments": json.dumps({"query": "response style"})}}]},
            {"content": "The user prefers concise answers."},
        ])
        async def model(messages, tools, profile):
            assert tools[0]["function"]["name"] == "search_memory"
            return next(responses)
        monkeypatch.setattr(runtime, "request_model", model)
        response = client.post(f"/api/v1/agents/{agent_id}/runs", headers=headers, json={"message": "How should I respond?", "user_id": "user-7", "session_id": "session-3"})
    assert response.status_code == 201
    search_call = next(call for call in calls if call[1] == "/v1/memories/search")
    capture_call = next(call for call in calls if call[1] == "/v1/episodes")
    assert search_call[2] == "tenant-a"
    assert search_call[3]["scope"] == {"user_id": "user-7", "agent_id": agent_id, "session_id": "session-3"}
    assert response.json()["trace"][0]["tool_calls"][0]["output"]["results"][0]["content"] == "Prefers concise answers."
    assert capture_call[2] == "tenant-a"
    assert capture_call[3]["scope"] == {"user_id": "user-7", "agent_id": agent_id, "session_id": "session-3"}
    assert capture_call[3]["source"] == "conversation"
    assert capture_call[3]["metadata"]["memory_types"] == ["episodic", "semantic", "procedural"]
    assert "User:\nHow should I respond?" in capture_call[3]["content"]
    assert "Assistant:\nThe user prefers concise answers." in capture_call[3]["content"]
    assert response.json()["memory_capture"] == {"status": "submitted", "episode_id": "episode-1", "operation_id": "operation-1"}


def test_agent_run_succeeds_when_automatic_memory_capture_is_unavailable(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)

    async def memory(*args, **kwargs):
        raise HTTPException(503, "memory service unavailable")

    async def model(messages, tools, profile):
        return {"content": "The answer is 42."}

    monkeypatch.setattr(runtime, "_memory_call", memory)
    monkeypatch.setattr(runtime, "request_model", model)
    with TestClient(app) as client:
        headers = _auth_headers()
        agent_id = _create_agent(client, "Memory enabled agent", "Answer clearly.", ["search_memory"], memory_enabled=True)
        client.post(f"/api/v1/agents/{agent_id}/activate", headers=headers)
        response = client.post(f"/api/v1/agents/{agent_id}/runs", headers=headers, json={"message": "What is the answer?"})

    assert response.status_code == 201
    assert response.json()["output"] == "The answer is 42."
    assert response.json()["memory_capture"]["status"] == "failed"


def test_search_tool_alone_does_not_automatically_capture_without_memory_opt_in(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    calls = []

    async def memory(*args, **kwargs):
        calls.append((args, kwargs))
        return {"results": []}

    responses = iter([
        {"tool_calls": [{"id": "disabled-memory", "function": {"name": "search_memory", "arguments": '{"query":"test"}'}}]},
        {"content": "Ready."},
    ])

    async def model(messages, tools, profile):
        return next(responses)

    monkeypatch.setattr(runtime, "_memory_call", memory)
    monkeypatch.setattr(runtime, "request_model", model)
    with TestClient(app) as client:
        headers = _auth_headers()
        agent_id = _create_agent(client, "Search-only agent", "Answer clearly.", ["search_memory"])
        client.post(f"/api/v1/agents/{agent_id}/activate", headers=headers)
        response = client.post(f"/api/v1/agents/{agent_id}/runs", headers=headers, json={"message": "Hello"})

    assert response.status_code == 403
    assert calls == []


def test_unselected_tool_cannot_be_called(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    with TestClient(app) as client:
        headers = _auth_headers()
        agent_id = _create_agent(client, "No tools", "Do not use tools", [])
        client.post(f"/api/v1/agents/{agent_id}/activate", headers=headers)
        async def model(messages, tools, profile):
            assert tools == []
            return {"tool_calls": [{"id": "nope", "function": {"name": "search_memory", "arguments": '{"query":"x"}'}}]}
        monkeypatch.setattr(runtime, "request_model", model)
        response = client.post(f"/api/v1/agents/{agent_id}/runs", headers=headers, json={"message": "Try a tool"})
    assert response.status_code == 403


def test_knowledge_tool_filters_by_tenant_and_saves_result_trace(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    calls = []
    async def knowledge_query(tenant, query, limit):
        calls.append((tenant, query, limit))
        return [{"score": 0.9, "payload": {"tenant": tenant, "text": "Notify the carrier."}}]
    monkeypatch.setattr(runtime, "_knowledge_query", knowledge_query)
    with TestClient(app) as client:
        headers = _auth_headers()
        agent_id = _create_agent(client, "Knowledge user", "Search policy", ["search_knowledge"])
        client.post(f"/api/v1/agents/{agent_id}/activate", headers=headers)
        responses = iter([
            {"tool_calls": [{"id": "knowledge-1", "function": {"name": "search_knowledge", "arguments": json.dumps({"query": "late shipment policy"})}}]},
            {"content": "Notify the carrier."},
        ])
        async def model(messages, tools, profile):
            assert tools[0]["function"]["name"] == "search_knowledge"
            return next(responses)
        monkeypatch.setattr(runtime, "request_model", model)
        response = client.post(f"/api/v1/agents/{agent_id}/runs", headers=headers, json={"message": "What does policy say?"})
    assert response.status_code == 201
    assert calls == [("tenant-a", "late shipment policy", 5)]
    assert response.json()["trace"][0]["tool_calls"][0]["output"][0]["payload"]["text"] == "Notify the carrier."


def test_gateway_catalog_reports_service_availability(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    from agent_platform.api import gateway
    monkeypatch.setattr(settings, "memory_api_key", SecretStr("memory-key"))
    monkeypatch.setattr(settings, "embedding_api_key", SecretStr("embed-key"))
    monkeypatch.setattr(settings, "embedding_model", "embed-model")
    async def reachable(url):
        return True
    monkeypatch.setattr(gateway, "_service_reachable", reachable)
    monkeypatch.setattr(gateway.vector_store, "get_config", lambda tenant: {"provider": "pinecone", "endpoint": "https://index.example.test", "index": "knowledge", "api_key": "secret"})
    async def vector_ready(config):
        return None
    monkeypatch.setattr(gateway.vector_store, "check_connection", vector_ready)
    with TestClient(app) as client:
        result = client.get("/api/v1/gateway/tools", headers=_auth_headers())
    assert result.status_code == 200
    assert {tool["id"] for tool in result.json()} == {"delegate_to_agent", "search_memory", "search_knowledge"}
    assert all(tool["available"] for tool in result.json())


def test_draft_agent_cannot_run(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    with TestClient(app) as client:
        headers = _auth_headers()
        agent_id = _create_agent(client, "Draft", "Not available until activated.")
        response = client.post(
            f"/api/v1/agents/{agent_id}/runs", headers=headers, json={"message": "Run this."}
        )
    assert response.status_code == 409
