"""FastAPI entry point for the customer-facing platform API."""

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent_platform.api.workflows import router as workflows_router
from agent_platform.api.auth import router as auth_router
from agent_platform.api.agents import router as agents_router
from agent_platform.api.gateway import router as gateway_router
from agent_platform.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.workflow_client = httpx.AsyncClient(timeout=settings.workflow_management_timeout_seconds)
    try:
        yield
    finally:
        await app.state.workflow_client.aclose()


app = FastAPI(
    title=settings.app_name,
    description="Customer-facing control plane for agents and workflows.",
    version="0.1.0",
    lifespan=lifespan,
)
if settings.app_env == "local":
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )
app.include_router(workflows_router)
app.include_router(auth_router)
app.include_router(agents_router)
app.include_router(gateway_router)


@app.get("/health", tags=["operations"])
async def health():
    return {"status": "ok"}

from agent_platform.api.studio import router as studio_router
app.include_router(studio_router)
