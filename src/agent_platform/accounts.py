"""Account persistence adapters selected by application configuration."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urlsplit

from agent_platform.config import settings


class AccountConflict(Exception):
    """An account already exists or an identity is linked elsewhere."""


class AccountRepository(Protocol):
    """Persistence boundary for identities and their private workspace IDs."""

    def find_by_email(self, email: str) -> dict[str, Any] | None: ...
    def create_password_account(self, email: str, tenant_id: str, password_hash: str) -> None: ...
    def get_or_create_google_account(self, email: str, google_subject: str) -> str: ...


class SQLiteAccountRepository:
    """Local development adapter. SQLite files are not durable on free Render."""

    def _connect(self) -> sqlite3.Connection:
        Path(".local").mkdir(exist_ok=True)
        db = sqlite3.connect(".local/studio.db")
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE IF NOT EXISTS local_accounts (email TEXT PRIMARY KEY, tenant_id TEXT NOT NULL UNIQUE, password_hash TEXT, google_subject TEXT UNIQUE, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
        columns = {str(row[1]) for row in db.execute("PRAGMA table_info(local_accounts)")}
        if "google_subject" not in columns:
            db.execute("ALTER TABLE local_accounts ADD COLUMN google_subject TEXT")
        return db

    def find_by_email(self, email: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT email, tenant_id, password_hash, google_subject FROM local_accounts WHERE email=?", (email,)).fetchone()
        return dict(row) if row else None

    def create_password_account(self, email: str, tenant_id: str, password_hash: str) -> None:
        try:
            with self._connect() as db:
                db.execute("INSERT INTO local_accounts (email, tenant_id, password_hash) VALUES (?, ?, ?)", (email, tenant_id, password_hash))
        except sqlite3.IntegrityError as exc:
            raise AccountConflict from exc

    def get_or_create_google_account(self, email: str, google_subject: str) -> str:
        with self._connect() as db:
            by_subject = db.execute("SELECT tenant_id, email FROM local_accounts WHERE google_subject=?", (google_subject,)).fetchone()
            if by_subject:
                return str(by_subject["tenant_id"])
            existing = db.execute("SELECT tenant_id, google_subject FROM local_accounts WHERE email=?", (email,)).fetchone()
            if existing:
                if existing["google_subject"] not in (None, google_subject):
                    raise AccountConflict("This email is already linked to a different Google account")
                db.execute("UPDATE local_accounts SET google_subject=? WHERE email=?", (google_subject, email))
                return str(existing["tenant_id"])
            tenant_id = "tenant-" + uuid.uuid4().hex
            db.execute("INSERT INTO local_accounts (email, tenant_id, password_hash, google_subject) VALUES (?, ?, '', ?)", (email, tenant_id, google_subject))
            return tenant_id


def _mongo_uri() -> str:
    template = settings.mongo_db_uri_template.strip()
    username = settings.mongo_db_user_name.strip()
    password = settings.mongo_db_user_password.get_secret_value()
    if not template or not username or not password:
        raise RuntimeError("MongoDB persistence needs MONGO_DB_URI_TEMPLATE, MONGO_DB_USER_NAME, and MONGO_DB_USER_PASSWORD")
    parsed = urlsplit(template)
    if parsed.scheme not in {"mongodb", "mongodb+srv"} or not parsed.hostname:
        raise RuntimeError("MONGO_DB_URI_TEMPLATE must be a MongoDB Atlas connection URI")
    host = parsed.netloc.rsplit("@", 1)[-1]
    database = quote(settings.mongo_db_name.strip() or "northstar", safe="")
    options = parsed.query or "retryWrites=true&w=majority&appName=Northstar"
    return f"{parsed.scheme}://{quote(username, safe='')}:{quote(password, safe='')}@{host}/{database}?{options}"


class MongoAccountRepository:
    """Atlas adapter. Collections and indexes are created by MongoDB on first use."""

    def __init__(self) -> None:
        try:
            from pymongo import MongoClient
            from pymongo.server_api import ServerApi
        except ImportError as exc:  # pragma: no cover - deployment dependency guard
            raise RuntimeError("Install the platform 'mongodb' dependency to use Atlas persistence") from exc
        self.client = MongoClient(_mongo_uri(), server_api=ServerApi("1"), serverSelectionTimeoutMS=5000, appname="Northstar")
        self.accounts = self.client[settings.mongo_db_name.strip() or "northstar"]["accounts"]
        self.accounts.create_index("email", unique=True)
        self.accounts.create_index("tenant_id", unique=True)
        self.accounts.create_index("google_subject", unique=True, sparse=True)

    def find_by_email(self, email: str) -> dict[str, Any] | None:
        return self.accounts.find_one({"email": email}, {"_id": 0})

    def create_password_account(self, email: str, tenant_id: str, password_hash: str) -> None:
        from pymongo.errors import DuplicateKeyError
        try:
            self.accounts.insert_one({
                "email": email,
                "tenant_id": tenant_id,
                "password_hash": password_hash,
                "created_at": datetime.now(UTC),
            })
        except DuplicateKeyError as exc:
            raise AccountConflict from exc

    def get_or_create_google_account(self, email: str, google_subject: str) -> str:
        by_subject = self.accounts.find_one({"google_subject": google_subject})
        if by_subject:
            if by_subject["email"] != email:
                self.accounts.update_one({"_id": by_subject["_id"]}, {"$set": {"email": email}})
            return str(by_subject["tenant_id"])
        existing = self.accounts.find_one({"email": email})
        if existing:
            if existing.get("google_subject") not in (None, google_subject):
                raise AccountConflict("This email is already linked to a different Google account")
            self.accounts.update_one({"_id": existing["_id"]}, {"$set": {"google_subject": google_subject}})
            return str(existing["tenant_id"])
        tenant_id = "tenant-" + uuid.uuid4().hex
        self.accounts.insert_one({
            "email": email,
            "tenant_id": tenant_id,
            "google_subject": google_subject,
            "created_at": datetime.now(UTC),
        })
        return tenant_id


@lru_cache(maxsize=1)
def account_repository() -> AccountRepository:
    provider = settings.platform_storage_provider.strip().casefold()
    if provider == "sqlite":
        return SQLiteAccountRepository()
    if provider == "mongodb":
        return MongoAccountRepository()
    raise RuntimeError("PLATFORM_STORAGE_PROVIDER must be 'sqlite' or 'mongodb'")
