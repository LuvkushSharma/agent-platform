"""Built-in agent tool catalog and configuration-based availability."""

import asyncio

from fastapi import APIRouter, Depends

from agent_platform.api.auth import require_demo_tenant
from agent_platform.api.studio import _service_reachable
from agent_platform.config import settings

router = APIRouter(prefix="/api/v1/gateway", tags=["tool gateway"])


@router.get("/tools")
async def list_tools(tenant: str = Depends(require_demo_tenant)) -> list[dict[str, object]]:
    """List built-ins and whether this server can currently execute them."""
    memory_url = settings.memory_base_url.rstrip("/") + "/ready"
    qdrant_url = settings.qdrant_url.rstrip("/") + "/"
    memory_reachable, qdrant_reachable = await asyncio.gather(
        _service_reachable(memory_url), _service_reachable(qdrant_url)
    )
    memory_available = bool(settings.memory_api_key.get_secret_value()) and memory_reachable
    knowledge_available = (
        bool(settings.embedding_api_key.get_secret_value())
        and bool(settings.embedding_model)
        and bool(settings.qdrant_url)
        and qdrant_reachable
    )
    return [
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
            "reason": None if knowledge_available else "Configure embedding credentials/model and start Qdrant.",
        },
    ]
