"""FastAPI entry point for the customer-facing platform API."""

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agent_platform.api.workflows import router as workflows_router
from agent_platform.api.auth import router as auth_router
from agent_platform.api.agents import router as agents_router
from agent_platform.api.gateway import router as gateway_router
from agent_platform.api.auth_limits import auth_request_limited
from agent_platform.accounts import account_repository
from agent_platform.config import settings
from agent_platform.persistence import platform_repository


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.app_env != "local":
        if settings.platform_storage_provider.strip().casefold() != "mongodb":
            raise RuntimeError("Hosted Northstar requires PLATFORM_STORAGE_PROVIDER=mongodb")
        if len(settings.platform_session_signing_key.get_secret_value()) < 32:
            raise RuntimeError("Hosted Northstar requires a 32-character or longer PLATFORM_SESSION_SIGNING_KEY")
        if not settings.resend_api_key.get_secret_value().strip():
            raise RuntimeError("Hosted Northstar requires RESEND_API_KEY for account verification and password recovery")
        if not settings.resend_from_email.strip() or "@resend.dev" in settings.resend_from_email.casefold():
            raise RuntimeError("Hosted Northstar requires RESEND_FROM_EMAIL on a verified sending domain")
        if len(settings.platform_credential_encryption_key.get_secret_value()) < 32:
            raise RuntimeError("Hosted Northstar requires PLATFORM_CREDENTIAL_ENCRYPTION_KEY")
        account_repository().check_connection()
        platform_repository().check_connection()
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
    docs_url="/docs" if settings.app_env == "local" else None,
    redoc_url=None,
    openapi_url="/openapi.json" if settings.app_env == "local" else None,
)
if settings.app_env == "local":
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )
else:
    import os
    origins = [origin.strip() for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",") if origin.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )


@app.middleware("http")
async def security_headers_and_auth_throttle(request: Request, call_next):  # type: ignore[no-untyped-def]
    if request.url.path in {
        "/api/v1/auth/login", "/api/v1/auth/signup", "/api/v1/auth/google",
        "/api/v1/auth/verify-email", "/api/v1/auth/resend-verification",
        "/api/v1/auth/forgot-password", "/api/v1/auth/reset-password",
    }:
        client_id = request.client.host if request.client else "unknown"
        if auth_request_limited(client_id):
            response = JSONResponse({"detail": "Too many sign-in or sign-up attempts. Wait one minute and try again."}, status_code=429)
            response.headers["Retry-After"] = "60"
        else:
            response = await call_next(request)
    else:
        response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.url.path.startswith("/api/v1/"):
        response.headers["Cache-Control"] = "no-store"
    return response
app.include_router(workflows_router)
app.include_router(auth_router)
app.include_router(agents_router)
app.include_router(gateway_router)


@app.get("/health", tags=["operations"])
async def health():
    return {"status": "ok"}

from agent_platform.api.studio import router as studio_router
app.include_router(studio_router)
