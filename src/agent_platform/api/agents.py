"""Tenant-scoped agent profiles, bounded handoffs, and run traces."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from agent_platform.api.auth import require_demo_tenant
from agent_platform.config import settings

router = APIRouter(prefix="/api/v1/agents", tags=["agents"])
MAX_HANDOFF_DEPTH = 4
MAX_MODEL_TURNS = 8
MAX_HANDOFFS_PER_RUN = 8


class AgentRunRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    user_id: str | None = Field(default=None, min_length=1, max_length=256)
    session_id: str | None = Field(default=None, min_length=1, max_length=256)


def database() -> sqlite3.Connection:
    Path(".local").mkdir(exist_ok=True)
    db = sqlite3.connect(".local/studio.db")
    db.execute(
        "CREATE TABLE IF NOT EXISTS resources (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS agent_runs (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, agent_id TEXT NOT NULL, body TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    return db


def _profile(db: sqlite3.Connection, tenant: str, agent_id: str) -> dict[str, Any]:
    row = db.execute(
        "SELECT body FROM resources WHERE id=? AND tenant=? AND kind='agents'",
        (agent_id, tenant),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Agent profile not found")
    return json.loads(row[0])


def _active_profiles(db: sqlite3.Connection, tenant: str) -> list[dict[str, Any]]:
    rows = db.execute(
        "SELECT body FROM resources WHERE tenant=? AND kind='agents' ORDER BY rowid",
        (tenant,),
    ).fetchall()
    return [profile for (raw,) in rows if (profile := json.loads(raw)).get("config", {}).get("status") == "active"]


@router.post("/{agent_id}/activate")
def activate_agent(agent_id: str, tenant: str = Depends(require_demo_tenant)) -> dict[str, Any]:
    """Make a saved agent callable by users and other agents in this tenant."""
    with database() as db:
        profile = _profile(db, tenant, agent_id)
        if not str(profile.get("config", {}).get("system_prompt", "")).strip():
            raise HTTPException(409, "Add system instructions before activating this agent")
        profile.setdefault("config", {})["status"] = "active"
        db.execute(
            "UPDATE resources SET body=? WHERE id=? AND tenant=? AND kind='agents'",
            (json.dumps(profile), agent_id, tenant),
        )
    return profile


@router.post("/{agent_id}/archive")
def archive_agent(agent_id: str, tenant: str = Depends(require_demo_tenant)) -> dict[str, Any]:
    """Prevent new runs and delegation to this agent."""
    with database() as db:
        profile = _profile(db, tenant, agent_id)
        profile.setdefault("config", {})["status"] = "archived"
        db.execute(
            "UPDATE resources SET body=? WHERE id=? AND tenant=? AND kind='agents'",
            (json.dumps(profile), agent_id, tenant),
        )
    return profile


def resolve_provider(profile: dict[str, Any]) -> tuple[str, str, str]:
    """Resolve a profile's provider without ever returning credentials to callers."""
    config = profile.get("config", {})
    provider = str(config.get("model_provider") or "workspace_default").strip().casefold()
    model_override = str(config.get("model") or "").strip()
    if provider == "workspace_default":
        base_url = settings.studio_llm_base_url
        key = settings.studio_llm_api_key.get_secret_value()
        model = model_override or settings.studio_llm_model
        credential_name = "STUDIO_LLM_API_KEY"
    elif provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"
        key = settings.openrouter_api_key.get_secret_value()
        model = model_override or settings.openrouter_default_model
        credential_name = "OPENROUTER_API_KEY"
    elif provider in {"google", "gemini"}:
        base_url = settings.google_llm_base_url
        key = settings.google_api_key.get_secret_value()
        model = model_override or settings.google_llm_model
        credential_name = "GOOGLE_API_KEY"
    else:
        raise HTTPException(422, f"Unsupported agent model provider: {provider}")
    if not key:
        raise HTTPException(503, f"Configure {credential_name} in the platform backend environment to run this agent")
    if not model:
        raise HTTPException(503, f"No model is configured for provider '{provider}'; set a model in the agent profile or backend defaults")
    return base_url.rstrip("/"), key, model


async def request_model(messages: list[dict[str, Any]], tools: list[dict[str, Any]], profile: dict[str, Any]) -> dict[str, Any]:
    """Call the profile's OpenAI-compatible provider using server-side credentials."""
    base_url, key, model = resolve_provider(profile)
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            base_url + "/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": messages, "tools": tools, "tool_choice": "auto"},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]


def _delegate_tool(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    choices = [
        {"type": "string", "const": profile["id"], "description": profile["name"]}
        for profile in profiles
    ]
    return {
        "type": "function",
        "function": {
            "name": "delegate_to_agent",
            "description": "Ask one of the listed active specialist agents to complete a focused subtask. Use this when its expertise is relevant.",
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_id": {"type": "string", "enum": [item["const"] for item in choices]},
                    "task": {"type": "string", "minLength": 1, "maxLength": 10000},
                },
                "required": ["agent_id", "task"],
                "additionalProperties": False,
            },
        },
    }


async def _run_agent(
    db: sqlite3.Connection,
    tenant: str,
    profile: dict[str, Any],
    message: str,
    stack: tuple[str, ...],
    trace: list[dict[str, Any]],
    budget: dict[str, int],
) -> str:
    agent_id = profile["id"]
    if agent_id in stack:
        raise HTTPException(409, "Agent handoff cycle detected; this delegation path was stopped")
    if len(stack) >= MAX_HANDOFF_DEPTH:
        raise HTTPException(409, f"Agent handoff depth limit ({MAX_HANDOFF_DEPTH}) reached")

    available = [item for item in _active_profiles(db, tenant) if item["id"] not in (*stack, agent_id)]
    config = profile.get("config", {})
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": str(config.get("system_prompt", ""))},
        {"role": "user", "content": message},
    ]
    trace.append({"agent_id": agent_id, "agent_name": profile["name"], "input": message, "handoffs": []})
    entry = trace[-1]
    for _turn in range(MAX_MODEL_TURNS):
        try:
            model_message = await request_model(messages, [_delegate_tool(available)] if available else [], profile)
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Agent model request failed; check provider configuration") from exc
        tool_calls = model_message.get("tool_calls") or []
        if not tool_calls:
            output = str(model_message.get("content") or "")
            entry["output"] = output
            return output
        messages.append({"role": "assistant", "content": model_message.get("content"), "tool_calls": tool_calls})
        for tool_call in tool_calls:
            budget["handoffs"] += 1
            if budget["handoffs"] > MAX_HANDOFFS_PER_RUN:
                raise HTTPException(409, f"Agent handoff limit ({MAX_HANDOFFS_PER_RUN}) reached")
            function = tool_call.get("function", {})
            if function.get("name") != "delegate_to_agent":
                raise HTTPException(502, "The model requested an unsupported agent tool")
            try:
                arguments = json.loads(function.get("arguments", "{}"))
                child_id = arguments["agent_id"]
                task = str(arguments["task"]).strip()
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(502, "The model returned an invalid agent handoff") from exc
            child = next((item for item in available if item["id"] == child_id), None)
            if child is None or not task or len(task) > 10_000:
                raise HTTPException(403, "Agent handoff target is unavailable or not active")
            try:
                result = await _run_agent(db, tenant, child, task, (*stack, agent_id), trace, budget)
            except HTTPException as exc:
                result = f"Handoff failed ({exc.status_code}): {exc.detail}"
            entry["handoffs"].append({"agent_id": child_id, "agent_name": child["name"], "task": task, "result": result})
            messages.append({"role": "tool", "tool_call_id": tool_call.get("id", ""), "content": result})
    raise HTTPException(502, f"Agent exceeded the maximum of {MAX_MODEL_TURNS} model turns")


@router.post("/{agent_id}/runs", status_code=201)
async def run_agent(
    agent_id: str,
    request: AgentRunRequest,
    tenant: str = Depends(require_demo_tenant),
) -> dict[str, Any]:
    with database() as db:
        profile = _profile(db, tenant, agent_id)
        if profile.get("config", {}).get("status") != "active":
            raise HTTPException(409, "Activate this agent profile before running it")
        trace: list[dict[str, Any]] = []
        output = await _run_agent(db, tenant, profile, request.message, (), trace, {"handoffs": 0})
        run = {
            "id": str(uuid.uuid4()),
            "agent_id": agent_id,
            "status": "completed",
            "input": request.model_dump(),
            "output": output,
            "trace": trace,
            "created_at": datetime.now(UTC).isoformat(),
        }
        db.execute(
            "INSERT INTO agent_runs (id, tenant, agent_id, body, created_at) VALUES (?, ?, ?, ?, ?)",
            (run["id"], tenant, agent_id, json.dumps(run), run["created_at"]),
        )
    return run


@router.get("/{agent_id}/runs")
def list_agent_runs(agent_id: str, limit: int = 50, tenant: str = Depends(require_demo_tenant)) -> list[dict[str, Any]]:
    with database() as db:
        _profile(db, tenant, agent_id)
        rows = db.execute(
            "SELECT body FROM agent_runs WHERE tenant=? AND agent_id=? ORDER BY created_at DESC LIMIT ?",
            (tenant, agent_id, min(max(limit, 1), 100)),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


@router.get("/{agent_id}/runs/{run_id}")
def get_agent_run(agent_id: str, run_id: str, tenant: str = Depends(require_demo_tenant)) -> dict[str, Any]:
    with database() as db:
        _profile(db, tenant, agent_id)
        row = db.execute(
            "SELECT body FROM agent_runs WHERE id=? AND tenant=? AND agent_id=?",
            (run_id, tenant, agent_id),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Agent run not found")
    return json.loads(row[0])
