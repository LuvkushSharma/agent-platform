"""Provider-neutral persistence ports for Northstar-owned application data.

Route handlers depend on these operations instead of SQL or Mongo query syntax.
The selected adapter is created from backend configuration and never exposed to
the browser.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from agent_platform.accounts import _mongo_uri
from agent_platform.config import settings


class PlatformRepository(Protocol):
    def check_connection(self) -> None: ...
    def list_resources(self, tenant: str, kind: str, *, newest_first: bool = True) -> list[dict[str, Any]]: ...
    def get_resource(self, tenant: str, kind: str, resource_id: str) -> dict[str, Any] | None: ...
    def get_resource_any_tenant(self, kind: str, resource_id: str) -> dict[str, Any] | None: ...
    def create_resource(self, tenant: str, kind: str, resource: dict[str, Any]) -> None: ...
    def update_resource(self, tenant: str, kind: str, resource_id: str, resource: dict[str, Any]) -> bool: ...
    def delete_resource(self, tenant: str, kind: str, resource_id: str) -> bool: ...
    def create_agent_run(self, tenant: str, agent_id: str, run: dict[str, Any]) -> None: ...
    def list_agent_runs(self, tenant: str, agent_id: str, limit: int) -> list[dict[str, Any]]: ...
    def get_agent_run(self, tenant: str, agent_id: str, run_id: str) -> dict[str, Any] | None: ...
    def get_vector_config(self, tenant: str) -> dict[str, str] | None: ...
    def save_vector_config(self, tenant: str, config: dict[str, str]) -> None: ...
    def delete_vector_config(self, tenant: str) -> None: ...


class SQLitePlatformRepository:
    """Local development adapter backed by a file on the developer machine."""

    def _connect(self) -> sqlite3.Connection:
        Path(".local").mkdir(exist_ok=True)
        db = sqlite3.connect(".local/studio.db")
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE IF NOT EXISTS resources (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS agent_runs (id TEXT PRIMARY KEY, tenant TEXT NOT NULL, agent_id TEXT NOT NULL, body TEXT NOT NULL, created_at TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS vector_store_configs (tenant TEXT PRIMARY KEY, provider TEXT NOT NULL, endpoint TEXT NOT NULL, index_name TEXT NOT NULL, api_key_encrypted TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
        return db

    def check_connection(self) -> None:
        with self._connect() as db:
            db.execute("SELECT 1")

    @staticmethod
    def _decode(raw: str) -> dict[str, Any]:
        return json.loads(raw)

    def list_resources(self, tenant: str, kind: str, *, newest_first: bool = True) -> list[dict[str, Any]]:
        order = "DESC" if newest_first else "ASC"
        with self._connect() as db:
            rows = db.execute(f"SELECT body FROM resources WHERE tenant=? AND kind=? ORDER BY rowid {order}", (tenant, kind)).fetchall()
        return [self._decode(row["body"]) for row in rows]

    def get_resource(self, tenant: str, kind: str, resource_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT body FROM resources WHERE tenant=? AND kind=? AND id=?", (tenant, kind, resource_id)).fetchone()
        return self._decode(row["body"]) if row else None

    def get_resource_any_tenant(self, kind: str, resource_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT body, tenant FROM resources WHERE kind=? AND id=?", (kind, resource_id)).fetchone()
        return {**self._decode(row["body"]), "tenant_id": row["tenant"]} if row else None

    def create_resource(self, tenant: str, kind: str, resource: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO resources (id, tenant, kind, body) VALUES (?, ?, ?, ?)", (resource["id"], tenant, kind, json.dumps(resource)))

    def update_resource(self, tenant: str, kind: str, resource_id: str, resource: dict[str, Any]) -> bool:
        with self._connect() as db:
            result = db.execute("UPDATE resources SET body=? WHERE id=? AND tenant=? AND kind=?", (json.dumps(resource), resource_id, tenant, kind))
            return result.rowcount == 1

    def delete_resource(self, tenant: str, kind: str, resource_id: str) -> bool:
        with self._connect() as db:
            result = db.execute("DELETE FROM resources WHERE id=? AND tenant=? AND kind=?", (resource_id, tenant, kind))
            return result.rowcount == 1

    def create_agent_run(self, tenant: str, agent_id: str, run: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO agent_runs (id, tenant, agent_id, body, created_at) VALUES (?, ?, ?, ?, ?)", (run["id"], tenant, agent_id, json.dumps(run), run["created_at"]))

    def list_agent_runs(self, tenant: str, agent_id: str, limit: int) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT body FROM agent_runs WHERE tenant=? AND agent_id=? ORDER BY created_at DESC LIMIT ?", (tenant, agent_id, limit)).fetchall()
        return [self._decode(row["body"]) for row in rows]

    def get_agent_run(self, tenant: str, agent_id: str, run_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT body FROM agent_runs WHERE id=? AND tenant=? AND agent_id=?", (run_id, tenant, agent_id)).fetchone()
        return self._decode(row["body"]) if row else None

    def get_vector_config(self, tenant: str) -> dict[str, str] | None:
        with self._connect() as db:
            row = db.execute("SELECT provider, endpoint, index_name, api_key_encrypted FROM vector_store_configs WHERE tenant=?", (tenant,)).fetchone()
        return {"provider": row["provider"], "endpoint": row["endpoint"], "index": row["index_name"], "api_key_encrypted": row["api_key_encrypted"]} if row else None

    def save_vector_config(self, tenant: str, config: dict[str, str]) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO vector_store_configs (tenant, provider, endpoint, index_name, api_key_encrypted) VALUES (?, ?, ?, ?, ?) ON CONFLICT(tenant) DO UPDATE SET provider=excluded.provider, endpoint=excluded.endpoint, index_name=excluded.index_name, api_key_encrypted=excluded.api_key_encrypted, updated_at=CURRENT_TIMESTAMP", (tenant, config["provider"], config["endpoint"], config["index"], config["api_key_encrypted"]))

    def delete_vector_config(self, tenant: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM vector_store_configs WHERE tenant=?", (tenant,))


class MongoPlatformRepository:
    """MongoDB Atlas adapter for platform-owned resources and agent runs."""

    def __init__(self) -> None:
        try:
            from pymongo import MongoClient
            from pymongo.server_api import ServerApi
        except ImportError as exc:  # pragma: no cover - deployment dependency guard
            raise RuntimeError("Install pymongo to use MongoDB platform persistence") from exc
        self.client = MongoClient(_mongo_uri(), server_api=ServerApi("1"), serverSelectionTimeoutMS=5000, appname="Northstar")
        database = self.client[settings.mongo_db_name.strip() or "northstar"]
        self.resources = database["platform_resources"]
        self.agent_runs = database["agent_runs"]
        self.vector_configs = database["vector_store_configs"]
        self.resources.create_index([("tenant", 1), ("kind", 1), ("id", 1)], unique=True)
        self.resources.create_index([("tenant", 1), ("kind", 1), ("created_at", -1)])
        self.agent_runs.create_index([("tenant", 1), ("agent_id", 1), ("created_at", -1)])
        self.agent_runs.create_index("id", unique=True)
        self.vector_configs.create_index("tenant", unique=True)

    def check_connection(self) -> None:
        self.client.admin.command("ping")

    def list_resources(self, tenant: str, kind: str, *, newest_first: bool = True) -> list[dict[str, Any]]:
        direction = -1 if newest_first else 1
        return [doc["body"] for doc in self.resources.find({"tenant": tenant, "kind": kind}, {"_id": 0, "body": 1}).sort("created_at", direction)]

    def get_resource(self, tenant: str, kind: str, resource_id: str) -> dict[str, Any] | None:
        doc = self.resources.find_one({"tenant": tenant, "kind": kind, "id": resource_id}, {"_id": 0, "body": 1})
        return doc["body"] if doc else None

    def get_resource_any_tenant(self, kind: str, resource_id: str) -> dict[str, Any] | None:
        doc = self.resources.find_one({"kind": kind, "id": resource_id}, {"_id": 0, "body": 1, "tenant": 1})
        return {**doc["body"], "tenant_id": doc["tenant"]} if doc else None

    def create_resource(self, tenant: str, kind: str, resource: dict[str, Any]) -> None:
        self.resources.insert_one({"id": resource["id"], "tenant": tenant, "kind": kind, "body": resource, "created_at": datetime.now(UTC)})

    def update_resource(self, tenant: str, kind: str, resource_id: str, resource: dict[str, Any]) -> bool:
        result = self.resources.update_one({"tenant": tenant, "kind": kind, "id": resource_id}, {"$set": {"body": resource, "updated_at": datetime.now(UTC)}})
        return result.matched_count == 1

    def delete_resource(self, tenant: str, kind: str, resource_id: str) -> bool:
        return self.resources.delete_one({"tenant": tenant, "kind": kind, "id": resource_id}).deleted_count == 1

    def create_agent_run(self, tenant: str, agent_id: str, run: dict[str, Any]) -> None:
        self.agent_runs.insert_one({"id": run["id"], "tenant": tenant, "agent_id": agent_id, "body": run, "created_at": run["created_at"]})

    def list_agent_runs(self, tenant: str, agent_id: str, limit: int) -> list[dict[str, Any]]:
        return [doc["body"] for doc in self.agent_runs.find({"tenant": tenant, "agent_id": agent_id}, {"_id": 0, "body": 1}).sort("created_at", -1).limit(limit)]

    def get_agent_run(self, tenant: str, agent_id: str, run_id: str) -> dict[str, Any] | None:
        doc = self.agent_runs.find_one({"tenant": tenant, "agent_id": agent_id, "id": run_id}, {"_id": 0, "body": 1})
        return doc["body"] if doc else None

    def get_vector_config(self, tenant: str) -> dict[str, str] | None:
        doc = self.vector_configs.find_one({"tenant": tenant}, {"_id": 0, "provider": 1, "endpoint": 1, "index": 1, "api_key_encrypted": 1})
        return {key: str(value) for key, value in doc.items() if key != "tenant"} if doc else None

    def save_vector_config(self, tenant: str, config: dict[str, str]) -> None:
        self.vector_configs.update_one({"tenant": tenant}, {"$set": {**config, "tenant": tenant, "updated_at": datetime.now(UTC)}}, upsert=True)

    def delete_vector_config(self, tenant: str) -> None:
        self.vector_configs.delete_one({"tenant": tenant})


@lru_cache(maxsize=1)
def platform_repository() -> PlatformRepository:
    provider = settings.platform_storage_provider.strip().casefold()
    if provider == "sqlite":
        return SQLitePlatformRepository()
    if provider == "mongodb":
        return MongoPlatformRepository()
    raise RuntimeError("PLATFORM_STORAGE_PROVIDER must be 'sqlite' or 'mongodb'")
