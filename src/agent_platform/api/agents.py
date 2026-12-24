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

from agent_platform.api.auth import require_demo_tenant, require_workflow_service_tenant
from agent_platform.api.gateway import call_custom_tool
from agent_platform.api.studio import _memory_call, qdrant, vectors
from agent_platform.config import settings

router = APIRouter(prefix="/api/v1/agents", tags=["agents"])
MAX_HANDOFF_DEPTH = 4
MAX_MODEL_TURNS = 8
MAX_HANDOFFS_PER_RUN = 8
MAX_TOOL_CALLS_PER_RUN = 12


class AgentRunRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    user_id: str | None = Field(default=None, min_length=1, max_length=256)
    session_id: str | None = Field(default=None, min_length=1, max_length=256)


class WorkflowModelRequest(BaseModel):
    system_prompt: str = Field(min_length=1, max_length=20_000)
    message: str = Field(min_length=1, max_length=20_000)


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


def _tool_definitions(selected: set[str], profiles: list[dict[str, Any]], custom_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    definitions = []
    if "delegate_to_agent" in selected and profiles:
        definitions.append({"type": "function", "function": {
            "name": "delegate_to_agent",
            "description": "Ask one of the listed active specialist agents to complete a focused subtask.",
            "parameters": {"type": "object", "properties": {
                "agent_id": {"type": "string", "enum": [profile["id"] for profile in profiles]},
                "task": {"type": "string", "minLength": 1, "maxLength": 10000},
            }, "required": ["agent_id", "task"], "additionalProperties": False},
        }})
    if "search_memory" in selected:
        definitions.append({"type": "function", "function": {
            "name": "search_memory",
            "description": "Search tenant-isolated Agentic Memory for useful context about this user or session.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000},
                "mode": {"type": "string", "enum": ["hybrid", "semantic", "lexical"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            }, "required": ["query"], "additionalProperties": False},
        }})
    if "search_knowledge" in selected:
        definitions.append({"type": "function", "function": {
            "name": "search_knowledge",
            "description": "Search this tenant's indexed knowledge base for relevant passages.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 4000},
            }, "required": ["query"], "additionalProperties": False},
        }})
    for tool in custom_tools:
        if tool["id"] in selected:
            definitions.append({"type": "function", "function": {
                "name": tool["id"],
                "description": tool["config"]["description"],
                "parameters": tool["config"]["input_schema"],
            }})
    return definitions


def _custom_tools(db: sqlite3.Connection, tenant: str) -> list[dict[str, Any]]:
    rows = db.execute(
        "SELECT body FROM resources WHERE tenant=? AND kind='gateway_tools' ORDER BY rowid",
        (tenant,),
    ).fetchall()
    return [json.loads(row[0]) for row in rows]


async def _dispatch_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    db: sqlite3.Connection,
    tenant: str,
    profile: dict[str, Any],
    request: AgentRunRequest,
    stack: tuple[str, ...],
    trace: list[dict[str, Any]],
    budget: dict[str, int],
) -> Any:
    if name == "delegate_to_agent":
        available = [item for item in _active_profiles(db, tenant) if item["id"] not in (*stack, profile["id"])]
        child_id = str(arguments.get("agent_id", ""))
        task = str(arguments.get("task", "")).strip()
        child = next((item for item in available if item["id"] == child_id), None)
        if child is None or not task or len(task) > 10_000:
            raise HTTPException(403, "Agent handoff target is unavailable or not active")
        return await _run_agent(db, tenant, child, task, (*stack, profile["id"]), trace, budget, request)
    if name == "search_memory":
        query = str(arguments.get("query", "")).strip()
        if not query or len(query) > 2000:
            raise HTTPException(422, "Memory search query must be 1 to 2000 characters")
        body = {
            "query": query,
            "scope": {key: value for key, value in {
                "user_id": request.user_id,
                "agent_id": profile["id"],
                "session_id": request.session_id,
            }.items() if value},
            "mode": arguments.get("mode", "hybrid"),
            "limit": min(max(int(arguments.get("limit", 5)), 1), 10),
        }
        return await _memory_call("POST", "/v1/memories/search", tenant=tenant, body=body)
    if name == "search_knowledge":
        query_text = str(arguments.get("query", "")).strip()
        if not query_text or len(query_text) > 4000:
            raise HTTPException(422, "Knowledge query must be 1 to 4000 characters")
        try:
            query_vector = (await vectors([query_text]))[0]
            found = await qdrant("POST", f"/collections/{settings.qdrant_collection}/points/query", {
                "query": query_vector,
                "limit": 5,
                "with_payload": True,
                "filter": {"must": [
                    {"key": "tenant", "match": {"value": tenant}},
                    {"key": "model", "match": {"value": settings.embedding_model}},
                ]},
            })
            return found.get("result", {}).get("points", [])
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise HTTPException(502, "Knowledge search failed; check Qdrant and embedding configuration") from exc
    custom_tool = next((tool for tool in _custom_tools(db, tenant) if tool["id"] == name), None)
    if custom_tool:
        return await call_custom_tool(custom_tool, arguments)
    raise HTTPException(403, "This tool is not enabled for the agent")


async def _run_agent(
    db: sqlite3.Connection,
    tenant: str,
    profile: dict[str, Any],
    message: str,
    stack: tuple[str, ...],
    trace: list[dict[str, Any]],
    budget: dict[str, int],
    request: AgentRunRequest,
) -> str:
    agent_id = profile["id"]
    if agent_id in stack:
        raise HTTPException(409, "Agent handoff cycle detected; this delegation path was stopped")
    if len(stack) >= MAX_HANDOFF_DEPTH:
        raise HTTPException(409, f"Agent handoff depth limit ({MAX_HANDOFF_DEPTH}) reached")

    active_profiles = [item for item in _active_profiles(db, tenant) if item["id"] not in (*stack, agent_id)]
    requested_tools = profile.get("config", {}).get("tools", [])
    custom_tools = _custom_tools(db, tenant)
    allowed_tools = {"delegate_to_agent", "search_memory", "search_knowledge", *(tool["id"] for tool in custom_tools)}
    selected = set(tool for tool in requested_tools if tool in allowed_tools) if isinstance(requested_tools, list) else set()
    available = active_profiles if "delegate_to_agent" in selected else []
    config = profile.get("config", {})
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": str(config.get("system_prompt", ""))},
        {"role": "user", "content": message},
    ]
    trace.append({"agent_id": agent_id, "agent_name": profile["name"], "input": message, "handoffs": [], "tool_calls": []})
    entry = trace[-1]
    for _turn in range(MAX_MODEL_TURNS):
        try:
            tools = _tool_definitions(selected, available, custom_tools)
            model_message = await request_model(messages, tools, profile)
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Agent model request failed; check provider configuration") from exc
        tool_calls = model_message.get("tool_calls") or []
        if not tool_calls:
            output = str(model_message.get("content") or "")
            entry["output"] = output
            return output
        messages.append({"role": "assistant", "content": model_message.get("content"), "tool_calls": tool_calls})
        for tool_call in tool_calls:
            budget["tool_calls"] += 1
            if budget["tool_calls"] > MAX_TOOL_CALLS_PER_RUN:
                raise HTTPException(409, f"Tool call limit ({MAX_TOOL_CALLS_PER_RUN}) reached")
            function = tool_call.get("function", {})
            name = str(function.get("name", ""))
            try:
                arguments = json.loads(function.get("arguments", "{}"))
                if not isinstance(arguments, dict):
                    raise ValueError("tool input must be an object")
            except (ValueError, TypeError) as exc:
                raise HTTPException(502, "The model returned invalid tool input") from exc
            if name not in selected:
                raise HTTPException(403, "The requested tool is not enabled for this agent")
            if name == "delegate_to_agent":
                budget["handoffs"] = budget.get("handoffs", 0) + 1
                if budget["handoffs"] > MAX_HANDOFFS_PER_RUN:
                    raise HTTPException(409, f"Agent handoff limit ({MAX_HANDOFFS_PER_RUN}) reached")
            try:
                result = await _dispatch_tool(name, arguments, db=db, tenant=tenant, profile=profile, request=request, stack=(*stack, agent_id), trace=trace, budget=budget)
            except HTTPException as exc:
                result = {"error": exc.detail}
            entry["tool_calls"].append({"tool": name, "input": arguments, "output": result})
            if name == "delegate_to_agent":
                child = _profile(db, tenant, str(arguments.get("agent_id", "")))
                entry["handoffs"].append({"agent_id": child["id"], "agent_name": child["name"], "task": str(arguments.get("task", "")), "result": result})
            messages.append({"role": "tool", "tool_call_id": tool_call.get("id", ""), "content": json.dumps(result) if not isinstance(result, str) else result})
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
        output = await _run_agent(db, tenant, profile, request.message, (), trace, {"handoffs": 0, "tool_calls": 0}, request)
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


@router.post("/internal/{agent_id}/runs", status_code=201, include_in_schema=False)
async def run_agent_from_workflow(
    agent_id: str,
    request: AgentRunRequest,
    tenant: str = Depends(require_workflow_service_tenant),
) -> dict[str, Any]:
    """Internal workflow activity entry point with tenant-scoped service auth."""
    with database() as db:
        profile = _profile(db, tenant, agent_id)
        if profile.get("config", {}).get("status") != "active":
            raise HTTPException(409, "The workflow's selected agent is not active")
        trace: list[dict[str, Any]] = []
        output = await _run_agent(db, tenant, profile, request.message, (), trace, {"handoffs": 0, "tool_calls": 0}, request)
        run = {
            "id": str(uuid.uuid4()), "agent_id": agent_id, "status": "completed",
            "input": request.model_dump(), "output": output, "trace": trace,
            "created_at": datetime.now(UTC).isoformat(),
        }
        db.execute(
            "INSERT INTO agent_runs (id, tenant, agent_id, body, created_at) VALUES (?, ?, ?, ?, ?)",
            (run["id"], tenant, agent_id, json.dumps(run), run["created_at"]),
        )
    return run


@router.post("/internal/llm", include_in_schema=False)
async def run_model_from_workflow(
    request: WorkflowModelRequest,
    tenant: str = Depends(require_workflow_service_tenant),
) -> dict[str, str]:
    """Run a single workspace-default model turn for a workflow activity."""
    profile = {"id": "workflow-model", "config": {"model_provider": "workspace_default"}}
    try:
        result = await request_model(
            [{"role": "system", "content": request.system_prompt}, {"role": "user", "content": request.message}],
            [],
            profile,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Workflow model request failed; check provider configuration") from exc
    return {"tenant_id": tenant, "output": str(result.get("content") or "")}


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
