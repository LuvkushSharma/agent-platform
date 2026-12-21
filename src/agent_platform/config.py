"""Environment-backed settings for the platform API."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "local"
    app_name: str = "Agent Platform API"
    platform_demo_api_key: SecretStr = SecretStr("")
    platform_demo_tenant_id: str = "demo"
    workflow_management_base_url: str = "http://127.0.0.1:8000"
    workflow_management_service_token: SecretStr = SecretStr("")
    workflow_management_timeout_seconds: float = 5.0


settings = Settings()
