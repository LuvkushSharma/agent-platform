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
    def check_connection(self) -> None: ...
    def create_password_account(self, email: str, tenant_id: str, password_hash: str, *, email_verified: bool, verification_token_hash: str | None, verification_expires_at: datetime | None) -> None: ...
    def get_or_create_google_account(self, email: str, google_subject: str) -> str: ...
    def consume_email_verification(self, token_hash: str, now: datetime) -> dict[str, Any] | None: ...
    def set_verification_token(self, email: str, token_hash: str, expires_at: datetime) -> bool: ...
    def set_password_reset_token(self, email: str, token_hash: str, expires_at: datetime) -> bool: ...
    def reset_password(self, token_hash: str, password_hash: str, now: datetime) -> bool: ...


class SQLiteAccountRepository:
    """Local development adapter. SQLite files are not durable on free Render."""

    def _connect(self) -> sqlite3.Connection:
        Path(".local").mkdir(exist_ok=True)
        db = sqlite3.connect(".local/studio.db")
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE IF NOT EXISTS local_accounts (email TEXT PRIMARY KEY, tenant_id TEXT NOT NULL UNIQUE, password_hash TEXT, google_subject TEXT UNIQUE, email_verified INTEGER NOT NULL DEFAULT 1, verification_token_hash TEXT, verification_expires_at TEXT, password_reset_token_hash TEXT, password_reset_expires_at TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
        columns = {str(row[1]) for row in db.execute("PRAGMA table_info(local_accounts)")}
        if "google_subject" not in columns:
            db.execute("ALTER TABLE local_accounts ADD COLUMN google_subject TEXT")
        for column, declaration in (("email_verified", "INTEGER NOT NULL DEFAULT 1"), ("verification_token_hash", "TEXT"), ("verification_expires_at", "TEXT"), ("password_reset_token_hash", "TEXT"), ("password_reset_expires_at", "TEXT")):
            if column not in columns:
                db.execute(f"ALTER TABLE local_accounts ADD COLUMN {column} {declaration}")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_local_accounts_verification_token ON local_accounts(verification_token_hash) WHERE verification_token_hash IS NOT NULL")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_local_accounts_reset_token ON local_accounts(password_reset_token_hash) WHERE password_reset_token_hash IS NOT NULL")
        return db

    def find_by_email(self, email: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT email, tenant_id, password_hash, google_subject, email_verified FROM local_accounts WHERE email=?", (email,)).fetchone()
        return dict(row) if row else None

    def check_connection(self) -> None:
        with self._connect() as db:
            db.execute("SELECT 1").fetchone()

    def create_password_account(self, email: str, tenant_id: str, password_hash: str, *, email_verified: bool, verification_token_hash: str | None, verification_expires_at: datetime | None) -> None:
        try:
            with self._connect() as db:
                db.execute("INSERT INTO local_accounts (email, tenant_id, password_hash, email_verified, verification_token_hash, verification_expires_at) VALUES (?, ?, ?, ?, ?, ?)", (email, tenant_id, password_hash, int(email_verified), verification_token_hash, verification_expires_at.isoformat() if verification_expires_at else None))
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
                db.execute("UPDATE local_accounts SET google_subject=?, email_verified=1, verification_token_hash=NULL, verification_expires_at=NULL WHERE email=?", (google_subject, email))
                return str(existing["tenant_id"])
            tenant_id = "tenant-" + uuid.uuid4().hex
            db.execute("INSERT INTO local_accounts (email, tenant_id, password_hash, google_subject, email_verified) VALUES (?, ?, '', ?, 1)", (email, tenant_id, google_subject))
            return tenant_id

    def consume_email_verification(self, token_hash: str, now: datetime) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT email, tenant_id FROM local_accounts WHERE verification_token_hash=? AND verification_expires_at>?", (token_hash, now.isoformat())).fetchone()
            if row is None: return None
            db.execute("UPDATE local_accounts SET email_verified=1, verification_token_hash=NULL, verification_expires_at=NULL WHERE email=?", (row["email"],))
            return dict(row)

    def set_verification_token(self, email: str, token_hash: str, expires_at: datetime) -> bool:
        with self._connect() as db:
            result = db.execute("UPDATE local_accounts SET verification_token_hash=?, verification_expires_at=? WHERE email=? AND COALESCE(email_verified, 1)=0 AND password_hash IS NOT NULL AND password_hash!=''", (token_hash, expires_at.isoformat(), email))
            return result.rowcount == 1

    def set_password_reset_token(self, email: str, token_hash: str, expires_at: datetime) -> bool:
        with self._connect() as db:
            result = db.execute("UPDATE local_accounts SET password_reset_token_hash=?, password_reset_expires_at=? WHERE email=? AND COALESCE(email_verified, 1)=1 AND password_hash IS NOT NULL AND password_hash!=''", (token_hash, expires_at.isoformat(), email))
            return result.rowcount == 1

    def reset_password(self, token_hash: str, password_hash: str, now: datetime) -> bool:
        with self._connect() as db:
            result = db.execute("UPDATE local_accounts SET password_hash=?, password_reset_token_hash=NULL, password_reset_expires_at=NULL WHERE password_reset_token_hash=? AND password_reset_expires_at>? AND COALESCE(email_verified, 1)=1", (password_hash, token_hash, now.isoformat()))
            return result.rowcount == 1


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
        self.accounts.create_index("verification_token_hash", unique=True, partialFilterExpression={"verification_token_hash": {"$type": "string"}})
        self.accounts.create_index("password_reset_token_hash", unique=True, partialFilterExpression={"password_reset_token_hash": {"$type": "string"}})

    def find_by_email(self, email: str) -> dict[str, Any] | None:
        return self.accounts.find_one({"email": email}, {"_id": 0})

    def check_connection(self) -> None:
        self.client.admin.command("ping")

    def create_password_account(self, email: str, tenant_id: str, password_hash: str, *, email_verified: bool, verification_token_hash: str | None, verification_expires_at: datetime | None) -> None:
        from pymongo.errors import DuplicateKeyError
        try:
            self.accounts.insert_one({
                "email": email,
                "tenant_id": tenant_id,
                "password_hash": password_hash,
                "email_verified": email_verified,
                "verification_token_hash": verification_token_hash,
                "verification_expires_at": verification_expires_at,
                "created_at": datetime.now(UTC),
            })
        except DuplicateKeyError as exc:
            raise AccountConflict from exc

    def get_or_create_google_account(self, email: str, google_subject: str) -> str:
        by_subject = self.accounts.find_one({"google_subject": google_subject})
        if by_subject:
            if by_subject["email"] != email:
                self.accounts.update_one({"_id": by_subject["_id"]}, {"$set": {"email": email, "email_verified": True}})
            return str(by_subject["tenant_id"])
        existing = self.accounts.find_one({"email": email})
        if existing:
            if existing.get("google_subject") not in (None, google_subject):
                raise AccountConflict("This email is already linked to a different Google account")
            self.accounts.update_one({"_id": existing["_id"]}, {"$set": {"google_subject": google_subject, "email_verified": True, "verification_token_hash": None, "verification_expires_at": None}})
            return str(existing["tenant_id"])
        tenant_id = "tenant-" + uuid.uuid4().hex
        self.accounts.insert_one({
            "email": email,
            "tenant_id": tenant_id,
            "google_subject": google_subject,
            "email_verified": True,
            "created_at": datetime.now(UTC),
        })
        return tenant_id

    def consume_email_verification(self, token_hash: str, now: datetime) -> dict[str, Any] | None:
        from pymongo import ReturnDocument
        doc = self.accounts.find_one_and_update({"verification_token_hash": token_hash, "verification_expires_at": {"$gt": now}}, {"$set": {"email_verified": True, "verification_token_hash": None, "verification_expires_at": None}}, return_document=ReturnDocument.AFTER)
        return {"email": doc["email"], "tenant_id": doc["tenant_id"]} if doc else None

    def set_verification_token(self, email: str, token_hash: str, expires_at: datetime) -> bool:
        result = self.accounts.update_one({"email": email, "email_verified": {"$ne": True}, "password_hash": {"$nin": [None, ""]}}, {"$set": {"verification_token_hash": token_hash, "verification_expires_at": expires_at}})
        return result.modified_count == 1 or result.matched_count == 1

    def set_password_reset_token(self, email: str, token_hash: str, expires_at: datetime) -> bool:
        result = self.accounts.update_one({"email": email, "email_verified": True, "password_hash": {"$nin": [None, ""]}}, {"$set": {"password_reset_token_hash": token_hash, "password_reset_expires_at": expires_at}})
        return result.modified_count == 1 or result.matched_count == 1

    def reset_password(self, token_hash: str, password_hash: str, now: datetime) -> bool:
        result = self.accounts.update_one({"password_reset_token_hash": token_hash, "password_reset_expires_at": {"$gt": now}, "email_verified": True}, {"$set": {"password_hash": password_hash, "password_reset_token_hash": None, "password_reset_expires_at": None}})
        return result.modified_count == 1


@lru_cache(maxsize=1)
def account_repository() -> AccountRepository:
    provider = settings.platform_storage_provider.strip().casefold()
    if provider == "sqlite":
        return SQLiteAccountRepository()
    if provider == "mongodb":
        return MongoAccountRepository()
    raise RuntimeError("PLATFORM_STORAGE_PROVIDER must be 'sqlite' or 'mongodb'")
