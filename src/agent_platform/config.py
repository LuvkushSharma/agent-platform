"""Environment-backed settings for the platform API."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    studio_llm_base_url: str = "https://openrouter.ai/api/v1"
    studio_llm_api_key: SecretStr = SecretStr("")
    studio_llm_model: str = "openrouter/free"
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_default_model: str = "openrouter/free"
    google_api_key: SecretStr = SecretStr("")
    google_llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    google_llm_model: str = "gemini-3.5-flash-lite"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: SecretStr = SecretStr("")
    embedding_model: str = ""
    pinecone_api_key: SecretStr = SecretStr("")
    memory_base_url: str = "http://127.0.0.1:8002"
    memory_api_key: SecretStr = SecretStr("")
    memory_gateway_key: SecretStr = SecretStr("")
    memory_worker_metrics_url: str = "http://127.0.0.1:8003/metrics"
    memory_worker_metrics_token: SecretStr = SecretStr("")
    platform_credential_encryption_key: SecretStr = SecretStr("")
    platform_tool_secret_env_allowlist: str = ""
    app_env: str = "local"
    app_name: str = "Agent Platform API"
    platform_demo_tenant_id: str = "demo"
    platform_local_email: str = ""
    platform_local_password: SecretStr = SecretStr("")
    platform_session_signing_key: SecretStr = SecretStr("")
    platform_session_ttl_seconds: int = 43200
    platform_storage_provider: str = "sqlite"
    mongo_db_uri_template: str = ""
    mongo_db_user_name: str = ""
    mongo_db_user_password: SecretStr = SecretStr("")
    mongo_db_name: str = "northstar"
    google_oauth_client_id: str = ""
    resend_api_key: SecretStr = SecretStr("")
    resend_from_email: str = "Northstar <onboarding@resend.dev>"
    console_public_url: str = "http://127.0.0.1:5173"
    workflow_management_base_url: str = "http://127.0.0.1:8000"
    workflow_management_service_token: SecretStr = SecretStr("")
    workflow_management_timeout_seconds: float = 5.0


settings = Settings()
