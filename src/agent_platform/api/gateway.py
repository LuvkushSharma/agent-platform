"""Tenant-scoped built-in and configurable HTTP agent tools."""

import asyncio
import json
import os
import re
import socket
import ipaddress
import uuid
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from agent_platform.api.auth import require_demo_tenant
from agent_platform.api.credential_vault import encrypt_credential
from agent_platform.api.studio import _service_reachable
from agent_platform.api import vector_store
from agent_platform.config import settings
from agent_platform.persistence import platform_repository

router = APIRouter(prefix="/api/v1/gateway", tags=["tool gateway"])


def allowed_tool_secret_env() -> set[str]:
    """Return environment variables explicitly approved for outbound tool auth."""
    return {name.strip() for name in settings.platform_tool_secret_env_allowlist.split(",") if name.strip()}


class HttpToolCreate(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    description: str = Field(min_length=8, max_length=1000)
    method: str = Field(pattern="^(GET|POST|PUT|PATCH|DELETE)$")
    url: str = Field(min_length=8, max_length=2000)
    input_schema: dict[str, object] = Field(default_factory=lambda: {"type": "object", "properties": {}, "required": []})
    auth_header: str = Field(default="Authorization", min_length=1, max_length=100)
    auth_env_var: str | None = Field(default=None, max_length=100)
    auth_secret: str | None = Field(default=None, max_length=4096, repr=False)
    auth_prefix: str = Field(default="Bearer ", max_length=40)

    @field_validator("auth_env_var")
    @classmethod
    def valid_env_reference(cls, value: str | None) -> str | None:
        if value and not re.fullmatch(r"[A-Z][A-Z0-9_]{1,99}", value):
            raise ValueError("Use an uppercase environment variable name, such as INVENTORY_API_KEY")
        return value

    @field_validator("auth_prefix")
    @classmethod
    def valid_non_secret_prefix(cls, value: str) -> str:
        supported = {"": "", "bearer": "Bearer ", "token": "Token ", "apikey": "ApiKey ", "basic": "Basic "}
        normalized = value.strip().casefold()
        if normalized not in supported:
            raise ValueError("Use a standard prefix (Bearer, Token, ApiKey or Basic); store credentials in an approved environment variable")
        return supported[normalized]

    @field_validator("auth_secret")
    @classmethod
    def valid_secret_value(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if any(char in value for char in "\r\n\x00"):
            raise ValueError("Credential cannot contain line breaks or null characters")
        return value


class McpServerCreate(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    url: str = Field(min_length=8, max_length=2000)
    auth_header: str = Field(default="Authorization", min_length=1, max_length=100)
    auth_secret: str | None = Field(default=None, max_length=4096, repr=False)

    @field_validator("auth_secret")
    @classmethod
    def valid_secret(cls, value: str | None) -> str | None:
        if value is not None and any(char in value for char in "\r\n\x00"):
            raise ValueError("Credential cannot contain line breaks or null characters")
        return value.strip() if value else None


async def _public_endpoint(url: str) -> None:
    validate_endpoint(url)
    parsed = urlsplit(url)
    if parsed.scheme != "https":
        raise HTTPException(422, "MCP servers must use HTTPS")
    try:
        addresses = await asyncio.get_running_loop().getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise HTTPException(422, "MCP server hostname could not be resolved") from exc
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise HTTPException(403, "MCP server must resolve only to public IP addresses")


async def _mcp_post(client: httpx.AsyncClient, url: str, headers: dict[str, str], payload: dict[str, object], request_id: int | None) -> tuple[dict[str, object], str | None]:
    try:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        session_id = response.headers.get("mcp-session-id")
        if request_id is None and response.status_code in {202, 204}:
            return {}, session_id
        content_type = response.headers.get("content-type", "")
        if len(response.content) > 1_000_000:
            raise HTTPException(502, "MCP server response is too large")
        if "json" in content_type:
            body = response.json()
        elif "text/event-stream" in content_type:
            body = None
            for line in response.text.splitlines():
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("id") == request_id:
                    body = event
                    break
            if body is None:
                raise HTTPException(502, "MCP server did not return the requested JSON-RPC response")
        else:
            raise HTTPException(502, "MCP server returned an unsupported response type")
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, f"MCP server returned HTTP {exc.response.status_code}") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, "Could not communicate with the MCP server") from exc
    if request_id is None:
        return {}, session_id
    if not isinstance(body, dict) or body.get("jsonrpc") != "2.0" or body.get("id") != request_id:
        raise HTTPException(502, "MCP server returned an invalid JSON-RPC response")
    if body.get("error"):
        raise HTTPException(502, "MCP server rejected the request")
    result = body.get("result")
    return (result if isinstance(result, dict) else {}), session_id


async def _mcp_request(server: dict[str, object], method: str, params: dict[str, object] | None = None, request_id: int = 1) -> dict[str, object]:
    config = server["config"]
    url = str(config["url"])
    await _public_endpoint(url)
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": "2025-03-26"}
    encrypted = config.get("auth_secret_encrypted")
    if encrypted:
        from agent_platform.api.credential_vault import decrypt_credential
        headers[str(config.get("auth_header", "Authorization"))] = "Bearer " + decrypt_credential(str(encrypted))
    payload = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None: payload["params"] = params
    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
            if method != "initialize":
                init_payload = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "Northstar Studio", "version": "0.1.0"}}}
                initialized, session_id = await _mcp_post(client, url, headers, init_payload, 1)
                if not isinstance(initialized.get("protocolVersion"), str):
                    raise HTTPException(502, "MCP server did not complete protocol initialization")
                headers["MCP-Protocol-Version"] = str(initialized["protocolVersion"])
                if session_id: headers["MCP-Session-Id"] = session_id
                await _mcp_post(client, url, headers, {"jsonrpc": "2.0", "method": "notifications/initialized"}, None)
            result, _ = await _mcp_post(client, url, headers, payload, request_id)
    except HTTPException:
        raise
    return result


async def _discover_mcp_tools(server: dict[str, object]) -> list[dict[str, object]]:
    listed = await _mcp_request(server, "tools/list", {}, 2)
    remote = listed.get("tools", [])
    if not isinstance(remote, list) or len(remote) > 100:
        raise HTTPException(502, "MCP server returned an invalid or oversized tool list")
    tools = []
    for item in remote:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("inputSchema"), dict):
            continue
        try:
            if len(json.dumps(item["inputSchema"], default=str)) > 20_000:
                continue
            validate_input_schema(item["inputSchema"])
        except HTTPException:
            continue
        tools.append({"id": "mcp_" + uuid.uuid4().hex[:20], "name": str(item["name"])[:80], "description": str(item.get("description", "Remote MCP tool"))[:1000], "input_schema": item["inputSchema"], "remote_name": item["name"]})
    return tools


async def call_mcp_tool(server: dict[str, object], tool: dict[str, object], arguments: dict[str, object]) -> object:
    result = await _mcp_request(server, "tools/call", {"name": tool["remote_name"], "arguments": arguments}, 3)
    if len(json.dumps(result, default=str)) > 30_000:
        return {"truncated": True, "result": json.dumps(result, default=str)[:30_000]}
    return result

def validate_endpoint(url: str) -> None:
    parsed = urlsplit(url)
    local_http = settings.app_env == "local" and parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme != "https" and not local_http:
        raise HTTPException(422, "Tool endpoints must use HTTPS (HTTP is allowed for localhost in local development)")
    if not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise HTTPException(422, "Enter a valid HTTPS endpoint without embedded credentials or a fragment")


def validate_input_schema(schema: dict[str, object]) -> None:
    if schema.get("type") != "object" or not isinstance(schema.get("properties", {}), dict):
        raise HTTPException(422, "Input schema must be a JSON object schema with a properties object")
    properties = schema.get("properties", {})
    if len(properties) > 30:
        raise HTTPException(422, "A tool can have at most 30 inputs")
    for key, definition in properties.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", key) or not isinstance(definition, dict):
            raise HTTPException(422, "Input names must be simple identifiers with a JSON type")
        if definition.get("type") not in {"string", "integer", "number", "boolean", "array", "object"}:
            raise HTTPException(422, f"Input '{key}' has an unsupported JSON type")
    required = schema.get("required", [])
    if not isinstance(required, list) or any(key not in properties for key in required):
        raise HTTPException(422, "Required inputs must reference properties in the schema")


@router.get("/tools")
async def list_tools(tenant: str = Depends(require_demo_tenant)) -> list[dict[str, object]]:
    """List built-ins and whether this server can currently execute them."""
    memory_url = settings.memory_base_url.rstrip("/") + "/ready"
    memory_reachable = await _service_reachable(memory_url)
    memory_available = bool(settings.memory_api_key.get_secret_value()) and memory_reachable
    vector_config = vector_store.get_config(tenant)
    try:
        await vector_store.check_connection(vector_config) if vector_config else None
        vector_reachable = bool(vector_config)
    except HTTPException:
        vector_reachable = False
    integrated_embeddings = bool(vector_config and vector_store.uses_integrated_embeddings(vector_config))
    knowledge_available = vector_reachable and (integrated_embeddings or (bool(settings.embedding_api_key.get_secret_value()) and bool(settings.embedding_model)))
    builtins = [
        {
            "id": "delegate_to_agent",
            "name": "Delegate to agent",
            "description": "Ask an active specialist agent to complete a focused subtask.",
            "available": True,
            "reason": None,
        },
        {
            "id": "search_memory",
            "name": "Search agent memory",
            "description": "Retrieve memories for the run's user, agent, or session context.",
            "available": memory_available,
            "reason": None if memory_available else "Configure MEMORY_API_KEY and start the Agentic Memory API.",
        },
        {
            "id": "search_knowledge",
            "name": "Search knowledge base",
            "description": "Retrieve relevant tenant-scoped passages from indexed documents.",
            "available": knowledge_available,
            "reason": None if knowledge_available else "Configure embeddings and connect a Knowledge database in Settings.",
        },
    ]
    custom = []
    for tool in platform_repository().list_resources(tenant, "gateway_tools"):
        config = tool["config"]
        reference = config.get("auth_env_var")
        encrypted = config.get("auth_secret_encrypted")
        approved = not reference or reference in allowed_tool_secret_env()
        encryption_ready = not encrypted or bool(settings.platform_credential_encryption_key.get_secret_value())
        ready = approved and encryption_ready and (bool(encrypted) or not reference or bool(os.environ.get(reference)))
        if reference and not approved:
            reason = f"An operator must add {reference} to PLATFORM_TOOL_SECRET_ENV_ALLOWLIST."
        elif encrypted and not encryption_ready:
            reason = "Set PLATFORM_CREDENTIAL_ENCRYPTION_KEY in the platform environment."
        elif reference and not encrypted and not os.environ.get(reference):
            reason = f"Set {reference} in the platform backend environment and restart it."
        else:
            reason = None
        custom.append({
            "id": tool["id"], "name": tool["name"], "description": config["description"],
            "available": ready,
            "reason": reason,
            "custom": True, "method": config["method"], "url": config["url"],
            "credential_configured": bool(encrypted or (reference and os.environ.get(reference))),
        })
    for server in platform_repository().list_resources(tenant, "mcp_servers", newest_first=False):
        for tool in server.get("config", {}).get("tools", []):
            custom.append({"id": tool["id"], "name": tool["name"], "description": tool["description"], "available": True, "reason": None, "custom": True, "mcp": True, "server_name": server["name"], "credential_configured": bool(server["config"].get("auth_secret_encrypted"))})
    return [*builtins, *custom]


@router.get("/mcp-servers")
def list_mcp_servers(tenant: str = Depends(require_demo_tenant)) -> list[dict[str, object]]:
    result = []
    for server in platform_repository().list_resources(tenant, "mcp_servers"):
        config = server.get("config", {})
        result.append({"id": server["id"], "name": server["name"], "url": config.get("url"), "credential_configured": bool(config.get("auth_secret_encrypted")), "tools": [{key: value for key, value in tool.items() if key != "remote_name" and key != "input_schema"} for tool in config.get("tools", [])]})
    return result


@router.post("/mcp-servers", status_code=201)
async def create_mcp_server(body: McpServerCreate, tenant: str = Depends(require_demo_tenant)) -> dict[str, object]:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,99}", body.auth_header) or body.auth_header.casefold() in {"host", "content-length", "transfer-encoding", "connection", "cookie"}:
        raise HTTPException(422, "Auth header must be a valid HTTP header name")
    await _public_endpoint(body.url)
    config: dict[str, object] = {"url": body.url, "auth_header": body.auth_header}
    if body.auth_secret:
        from agent_platform.api.credential_vault import encrypt_credential
        config["auth_secret_encrypted"] = encrypt_credential(body.auth_secret)
    server_id = "mcpserver_" + uuid.uuid4().hex[:16]
    server: dict[str, object] = {"id": server_id, "name": body.name.strip(), "config": config}
    tools = await _discover_mcp_tools(server)
    config["tools"] = tools
    from agent_platform.api.studio import persist
    created = persist("mcp_servers", tenant, server)
    return {"id": created["id"], "name": created["name"], "url": body.url, "credential_configured": bool(body.auth_secret), "tools": [{key: value for key, value in tool.items() if key != "remote_name" and key != "input_schema"} for tool in tools]}


@router.post("/mcp-servers/{server_id}/refresh")
async def refresh_mcp_server(server_id: str, tenant: str = Depends(require_demo_tenant)) -> dict[str, object]:
    db = platform_repository()
    server = db.get_resource(tenant, "mcp_servers", server_id)
    if not server:
        raise HTTPException(404, "MCP server not found")
    server["config"]["tools"] = await _discover_mcp_tools(server)
    db.update_resource(tenant, "mcp_servers", server_id, server)
    return {"id": server_id, "name": server["name"], "url": server["config"]["url"], "tools": [{key: value for key, value in tool.items() if key != "remote_name" and key != "input_schema"} for tool in server["config"]["tools"]]}


@router.delete("/mcp-servers/{server_id}", status_code=204)
def delete_mcp_server(server_id: str, tenant: str = Depends(require_demo_tenant)) -> None:
    if not platform_repository().delete_resource(tenant, "mcp_servers", server_id):
        raise HTTPException(404, "MCP server not found")


@router.post("/tools", status_code=201)
def create_tool(body: HttpToolCreate, tenant: str = Depends(require_demo_tenant)) -> dict[str, object]:
    """Save an HTTP tool. Secret values are never accepted from the browser."""
    from agent_platform.api.studio import persist

    validate_endpoint(body.url)
    validate_input_schema(body.input_schema)
    if body.auth_env_var and body.auth_env_var not in allowed_tool_secret_env():
        raise HTTPException(
            422,
            f"{body.auth_env_var} is not approved. Add its name to PLATFORM_TOOL_SECRET_ENV_ALLOWLIST, then restart the platform API.",
        )
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,99}", body.auth_header) or body.auth_header.casefold() in {
        "host", "content-length", "transfer-encoding", "connection", "proxy-authorization", "cookie"
    }:
        raise HTTPException(422, "Auth header must be a valid HTTP header name")
    if body.auth_secret and body.auth_env_var:
        raise HTTPException(422, "Choose a saved credential or an environment reference, not both")
    config = body.model_dump(exclude={"auth_secret"})
    if body.auth_secret:
        config["auth_secret_encrypted"] = encrypt_credential(body.auth_secret)
    tool_id = "custom_" + uuid.uuid4().hex[:20]
    created = persist("gateway_tools", tenant, {"id": tool_id, "name": body.name, "config": config})
    created["config"].pop("auth_secret_encrypted", None)
    created["credential_configured"] = bool(body.auth_secret or body.auth_env_var)
    return created


@router.delete("/tools/{tool_id}", status_code=204)
def delete_tool(tool_id: str, tenant: str = Depends(require_demo_tenant)) -> None:
    if not platform_repository().delete_resource(tenant, "gateway_tools", tool_id):
        raise HTTPException(404, "Custom gateway tool not found")


async def call_custom_tool(tool: dict[str, object], arguments: dict[str, object]) -> object:
    config = tool["config"]
    schema = config["input_schema"]
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if set(arguments) - set(properties):
        raise HTTPException(422, "Custom tool received an input that is not in its configured schema")
    missing = [key for key in required if key not in arguments]
    if missing:
        raise HTTPException(422, "Custom tool is missing required input: " + ", ".join(missing))
    type_checks = {
        "string": lambda value: isinstance(value, str),
        "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
        "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": lambda value: isinstance(value, bool),
        "array": lambda value: isinstance(value, list),
        "object": lambda value: isinstance(value, dict),
    }
    for key, value in arguments.items():
        expected = properties[key].get("type")
        if not type_checks[expected](value):
            raise HTTPException(422, f"Custom tool input '{key}' must be {expected}")
    if len(json.dumps(arguments)) > 30_000:
        raise HTTPException(413, "Custom tool input is too large")
    url = str(config["url"])
    validate_endpoint(url)
    parsed = urlsplit(url)
    # Prevent tool definitions from turning the API into an SSRF proxy. Localhost
    # is intentionally available only in the local developer environment.
    if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        loop = asyncio.get_running_loop()
        try:
            addresses = await loop.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise HTTPException(502, "Tool host could not be resolved") from exc
        if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
            raise HTTPException(403, "Tool endpoint resolves to a non-public address")
    headers = {"Accept": "application/json"}
    reference = config.get("auth_env_var")
    encrypted = config.get("auth_secret_encrypted")
    if encrypted:
        from agent_platform.api.credential_vault import decrypt_credential

        secret = decrypt_credential(str(encrypted))
        headers[str(config["auth_header"])] = str(config.get("auth_prefix", "")) + secret
    elif reference:
        secret = os.environ.get(str(reference))
        if not secret:
            raise HTTPException(503, f"Set {reference} in the platform backend environment and restart it")
        headers[str(config["auth_header"])] = str(config.get("auth_prefix", "")) + secret
    query = arguments if config["method"] == "GET" else None
    payload = None if config["method"] == "GET" else arguments
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
            response = await client.request(str(config["method"]), url, params=query, json=payload, headers=headers)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            result = response.json() if "json" in content_type else response.text[:20_000]
            if len(json.dumps(result, default=str)) > 30_000:
                return {"truncated": True, "result": json.dumps(result, default=str)[:30_000]}
            return result
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, f"Custom tool endpoint returned HTTP {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Custom tool request failed") from exc
