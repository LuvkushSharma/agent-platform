"""Local sign-in and bearer-session contract tests."""

from fastapi.testclient import TestClient
from fastapi import HTTPException
from pydantic import SecretStr
import pytest
import re
from urllib.parse import parse_qs, urlsplit

from agent_platform.api.auth import issue_session, verify_session
from agent_platform.config import settings
from agent_platform.main import app


def configure_login(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "local")
    monkeypatch.setattr(settings, "platform_local_email", "dev@example.local")
    monkeypatch.setattr(settings, "platform_local_password", SecretStr("correct horse battery staple"))
    monkeypatch.setattr(settings, "platform_session_signing_key", SecretStr("s" * 48))
    monkeypatch.setattr(settings, "platform_session_ttl_seconds", 3600)
    monkeypatch.setattr(settings, "platform_demo_tenant_id", "workspace-one")
    monkeypatch.setattr(settings, "resend_api_key", SecretStr(""))


class CapturingEmailSender:
    def __init__(self):
        self.messages = []

    def send(self, **message):
        self.messages.append(message)


def test_login_issues_bearer_and_me_returns_server_tenant(monkeypatch):
    configure_login(monkeypatch)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/auth/login",
            json={"email": "DEV@example.local", "password": "correct horse battery staple"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["token_type"] == "bearer"
        assert data["expires_in"] == 3600
        assert data["user"] == {"email": "dev@example.local", "tenant_id": "workspace-one"}
        me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {data['access_token']}"})
    assert me.status_code == 200
    assert me.json() == {"email": "dev@example.local", "tenant_id": "workspace-one"}


def test_login_rejects_wrong_password(monkeypatch):
    configure_login(monkeypatch)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/auth/login",
            json={"email": "dev@example.local", "password": "wrong"},
        )
    assert response.status_code == 401


def test_signed_session_rejects_expired_token(monkeypatch):
    configure_login(monkeypatch)
    monkeypatch.setattr(settings, "platform_session_ttl_seconds", 60)
    token = issue_session("dev@example.local", "workspace-one", now=100)
    with pytest.raises(HTTPException) as error:
        verify_session(token, now=161)
    assert error.value.status_code == 401


def test_signup_creates_persistent_account_and_private_tenant(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    configure_login(monkeypatch)
    with TestClient(app) as client:
        response = client.post("/api/v1/auth/signup", json={"email": "New@Example.local", "password": "a-long-local-password"})
        assert response.status_code == 201
        data = response.json()
        assert data["user"]["email"] == "new@example.local"
        assert data["user"]["tenant_id"] != "workspace-one"
        assert data["access_token"]
        db = __import__("sqlite3").connect(".local/studio.db")
        saved = db.execute("SELECT password_hash FROM local_accounts WHERE email=?", ("new@example.local",)).fetchone()[0]
        assert "a-long-local-password" not in saved
        login = client.post("/api/v1/auth/login", json={"email": "new@example.local", "password": "a-long-local-password"})
        assert login.status_code == 200
        me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {login.json()['access_token']}"})
        assert me.json() == data["user"]


def test_signup_rejects_duplicate_email_and_short_password(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    configure_login(monkeypatch)
    with TestClient(app) as client:
        first = client.post("/api/v1/auth/signup", json={"email": "same@example.local", "password": "a-long-local-password"})
        duplicate = client.post("/api/v1/auth/signup", json={"email": "SAME@example.local", "password": "a-long-local-password"})
        short = client.post("/api/v1/auth/signup", json={"email": "short@example.local", "password": "tiny"})
    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert short.status_code == 422


def test_signup_verification_and_password_recovery(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    configure_login(monkeypatch)
    from agent_platform.api import auth_limits
    auth_limits._attempts.clear()
    monkeypatch.setattr(settings, "resend_api_key", SecretStr("re_test_key"))
    from agent_platform.api import auth
    sender = CapturingEmailSender()
    monkeypatch.setattr(auth, "get_email_sender", lambda: sender)
    with TestClient(app) as client:
        pending = client.post("/api/v1/auth/signup", json={"email": "pending@example.local", "password": "a-long-local-password"})
        assert pending.status_code == 202
        first_pending_url = re.search(r'href="([^"]+)"', sender.messages[-1]["html"]).group(1)
        first_pending_token = parse_qs(urlsplit(first_pending_url).query)["verify_email"][0]
        retried_pending = client.post("/api/v1/auth/signup", json={"email": "pending@example.local", "password": "a-long-local-password"})
        assert retried_pending.status_code == 202
        assert "fresh verification" in retried_pending.json()["message"].casefold()
        assert client.post("/api/v1/auth/verify-email", json={"token": first_pending_token}).status_code == 400
        latest_pending_url = re.search(r'href="([^"]+)"', sender.messages[-1]["html"]).group(1)
        latest_pending_token = parse_qs(urlsplit(latest_pending_url).query)["verify_email"][0]
        assert client.post("/api/v1/auth/verify-email", json={"token": latest_pending_token}).status_code == 200
        auth_limits._attempts.clear()

        signup = client.post("/api/v1/auth/signup", json={"email": "verify@example.local", "password": "a-long-local-password"})
        assert signup.status_code == 202
        assert "workspace" in sender.messages[-1]["subject"].casefold()
        verify_url = re.search(r'href="([^"]+)"', sender.messages[-1]["html"]).group(1)
        verify_token = parse_qs(urlsplit(verify_url).query)["verify_email"][0]
        verified = client.post("/api/v1/auth/verify-email", json={"token": verify_token})
        assert verified.status_code == 200
        assert client.post("/api/v1/auth/verify-email", json={"token": verify_token}).status_code == 400
        assert client.post("/api/v1/auth/login", json={"email": "verify@example.local", "password": "a-long-local-password"}).status_code == 200

        forgot = client.post("/api/v1/auth/forgot-password", json={"email": "verify@example.local"})
        assert forgot.status_code == 200
        reset_url = re.search(r'href="([^"]+)"', sender.messages[-1]["html"]).group(1)
        reset_token = parse_qs(urlsplit(reset_url).query)["reset_password"][0]
        reset = client.post("/api/v1/auth/reset-password", json={"token": reset_token, "new_password": "a-different-long-password"})
        assert reset.status_code == 200
        assert client.post("/api/v1/auth/reset-password", json={"token": reset_token, "new_password": "another-long-password"}).status_code == 400
        assert client.post("/api/v1/auth/login", json={"email": "verify@example.local", "password": "a-different-long-password"}).status_code == 200
