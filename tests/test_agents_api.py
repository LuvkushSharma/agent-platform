"""Agent run and bounded handoff API contract tests."""

import json

from fastapi.testclient import TestClient

from agent_platform.api import agents as runtime
from agent_platform.config import settings
from agent_platform.main import app


def _configure(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "tenant-a")
    monkeypatch.setattr(settings, "platform_demo_api_key", type(settings.platform_demo_api_key)("test-key"))


def _create_agent(client: TestClient, name: str, prompt: str) -> str:
    response = client.post(
        "/api/v1/resources/agents",
        headers={"Authorization": "Bearer test-key"},
        json={"name": name, "config": {"system_prompt": prompt, "status": "draft"}},
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_active_agent_can_delegate_to_active_specialist_and_saves_trace(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer test-key"}
        parent_id = _create_agent(client, "Coordinator", "Route specialist work and summarize it.")
        child_id = _create_agent(client, "Policy specialist", "Answer policy questions.")
        assert client.post(f"/api/v1/agents/{parent_id}/activate", headers=headers).status_code == 200
        assert client.post(f"/api/v1/agents/{child_id}/activate", headers=headers).status_code == 200

        calls = []

        async def model(messages, tools):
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


def test_draft_agent_cannot_run(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer test-key"}
        agent_id = _create_agent(client, "Draft", "Not available until activated.")
        response = client.post(
            f"/api/v1/agents/{agent_id}/runs", headers=headers, json={"message": "Run this."}
        )
    assert response.status_code == 409
