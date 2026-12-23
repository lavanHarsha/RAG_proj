import hashlib
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

from backend.api import auth
from backend.config import Settings, load_settings
from backend.main import create_app

ORIGIN = "https://testserver"
PASSWORD = "a test-only long passphrase"
ORIGIN_HEADER = {"Origin": ORIGIN}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_folder=tmp_path, public_origin=ORIGIN)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings), base_url=ORIGIN) as client:
        yield client


def credentials(username: str) -> dict[str, str]:
    return {"username": username, "password": PASSWORD}


def signup_and_login(client: TestClient, username: str) -> dict[str, str]:
    signup = client.post("/api/auth/signup", json=credentials(username), headers=ORIGIN_HEADER)
    assert signup.status_code == 201
    login = client.post("/api/auth/login", json=credentials(username), headers=ORIGIN_HEADER)
    assert login.status_code == 200
    return {**ORIGIN_HEADER, "X-CSRF-Token": login.json()["csrf_token"]}


def create_collection(client: TestClient, headers: dict[str, str], name: str) -> dict[str, str]:
    response = client.post("/api/collections", json={"name": name}, headers=headers)
    assert response.status_code == 201
    return response.json()


def test_health_and_docs(client: TestClient) -> None:
    for path in ("/health", "/api/health"):
        assert client.get(path).json() == {"status": "ok"}
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "Swagger UI" in docs.text
    openapi = client.get("/openapi.json").json()
    assert "/api/collections" in openapi["paths"]
    assert "/api/auth/login" in openapi["paths"]


def test_settings_read_dotenv_without_exposing_keys(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    key = "fixture-api-key-${UNCOPIED_VALUE}"
    env_file.write_text(
        f"LLM_PROVIDER=nvidia\nNVIDIA_MODEL=chosen-model\nNVIDIA_API_KEY={key}\n"
        "CHUNK_SIZE=200\nTOP_K=8\nDATA_FOLDER=private-data\n",
        encoding="utf-8",
    )
    settings = load_settings(env_file)
    assert (settings.llm_provider, settings.nvidia_model) == ("nvidia", "chosen-model")
    assert settings.nvidia_api_key.get_secret_value() == key
    assert key not in repr(settings)
    assert (settings.chunk_size, settings.top_k) == (200, 8)
    assert settings.database_path.parent.name == "private-data"


def test_password_and_session_storage(client: TestClient) -> None:
    headers = signup_and_login(client, "  Reader  ")
    me = client.get("/api/auth/me").json()
    assert me["username"] == "reader"
    assert me["csrf_token"] == headers["X-CSRF-Token"]
    assert client.post("/api/auth/signup", json=credentials("READER"),
                       headers=ORIGIN_HEADER).status_code == 409
    assert client.post("/api/auth/signup", json=credentials("OtherReader"),
                       headers=ORIGIN_HEADER).status_code == 201

    token = client.cookies[auth.SESSION_COOKIE]
    with client.app.state.database.connect() as connection:
        users = connection.execute("SELECT password_hash FROM users").fetchall()
        session = connection.execute("SELECT token_digest FROM sessions").fetchone()
    hashes = [row["password_hash"] for row in users]
    assert len(set(hashes)) == 2
    for password_hash in hashes:
        assert password_hash.startswith("$argon2id$")
        assert PasswordHasher().verify(password_hash, PASSWORD)
    assert session["token_digest"] == hashlib.sha256(token.encode("ascii")).hexdigest()
    assert token not in str(me)


def test_cookie_rotation_and_logout(client: TestClient) -> None:
    signup_and_login(client, "reader")
    first_token = client.cookies[auth.SESSION_COOKIE]
    login = client.post("/api/auth/login", json=credentials("reader"), headers=ORIGIN_HEADER)
    assert login.status_code == 200
    cookie = login.headers["set-cookie"].lower()
    for attribute in ("__host-session=", "httponly", "secure", "samesite=lax", "path=/", "max-age=43200"):
        assert attribute in cookie
    assert "domain=" not in cookie
    second_token = client.cookies[auth.SESSION_COOKIE]
    assert second_token != first_token
    with closing(TestClient(client.app, base_url=ORIGIN)) as replay:
        replay.cookies.set(auth.SESSION_COOKIE, first_token)
        assert replay.get("/api/auth/me").status_code == 401

    logout = client.post("/api/auth/logout", headers={**ORIGIN_HEADER, "X-CSRF-Token": login.json()["csrf_token"]})
    assert logout.status_code == 204
    assert "max-age=0" in logout.headers["set-cookie"].lower()
    assert auth.SESSION_COOKIE not in client.cookies
    client.cookies.set(auth.SESSION_COOKIE, second_token)
    assert client.get("/api/auth/me").status_code == 401


@pytest.mark.parametrize("absolute", [False, True])
def test_session_expiry(client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch, absolute: bool) -> None:
    now = 10_000
    monkeypatch.setattr(auth, "time", lambda: now)
    signup_and_login(client, "reader")
    if absolute:
        deadline = now + settings.session_absolute_seconds
        while now + settings.session_idle_seconds - 1 < deadline:
            now += settings.session_idle_seconds - 1
            assert client.get("/api/auth/me").status_code == 200
        now = deadline
    else:
        now += settings.session_idle_seconds
    assert client.get("/api/auth/me").status_code == 401


def test_origin_csrf_and_generic_login_failure(client: TestClient) -> None:
    assert client.post("/api/auth/signup", json=credentials("reader")).status_code == 403
    headers = signup_and_login(client, "reader")
    assert client.post("/api/auth/login", json=credentials("reader"),
                       headers={"Origin": "https://other.example"}).status_code == 403
    unknown = client.post("/api/auth/login", json=credentials("unknown"), headers=ORIGIN_HEADER)
    wrong = client.post("/api/auth/login", json={"username": "reader", "password": "wrong"},
                        headers=ORIGIN_HEADER)
    assert (unknown.status_code, unknown.json()) == (wrong.status_code, wrong.json())
    assert wrong.status_code == 401
    no_csrf = client.post("/api/collections", json={"name": "Blocked"}, headers=ORIGIN_HEADER)
    assert no_csrf.status_code == 403
    assert no_csrf.json()["error"]["code"] == "invalid_csrf"
    assert client.post("/api/auth/logout", headers={**headers, "Origin": "null"}).status_code == 403
    assert client.get("/api/collections").json() == []


def test_auth_rate_limit(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    now = 12_300
    monkeypatch.setattr(auth, "time", lambda: now)
    for _ in range(10):
        assert client.post("/api/auth/login", json=credentials("unknown"),
                           headers=ORIGIN_HEADER).status_code == 401
    blocked = client.post("/api/auth/login", json=credentials("UNKNOWN"), headers=ORIGIN_HEADER)
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"] == "300"
    now += 300
    assert client.post("/api/auth/login", json=credentials("unknown"),
                       headers=ORIGIN_HEADER).status_code == 401


def test_collection_isolation(client: TestClient) -> None:
    with closing(TestClient(client.app, base_url=ORIGIN)) as other:
        assert other.get("/api/collections").status_code == 401
        assert other.post("/api/collections", json={"name": "Anonymous"}).status_code == 401
        owner_headers = signup_and_login(client, "owner")
        other_headers = signup_and_login(other, "other")
        private = create_collection(client, owner_headers, "Owner collection")
        other_private = create_collection(other, other_headers, "Other collection")
        assert client.get("/api/collections").json() == [private]
        assert other.get("/api/collections").json() == [other_private]

        private_url = f"/api/collections/{private['id']}"
        assert other.delete(private_url, headers={**other_headers, "X-CSRF-Token": owner_headers["X-CSRF-Token"]}).status_code == 403
        foreign = other.delete(private_url, headers=other_headers)
        missing = other.delete(f"/api/collections/{uuid4()}", headers=other_headers)
        assert foreign.status_code == missing.status_code == 404
        assert foreign.json() == missing.json()
        assert client.get("/api/collections").json() == [private]
        assert client.delete(private_url, headers=owner_headers).status_code == 204
        assert client.get("/api/collections").json() == []
        assert other.get("/api/collections").json() == [other_private]

        owner_id = client.get("/api/auth/me").json()["id"]
        with client.app.state.database.connect() as connection:
            with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
                connection.execute(
                    "INSERT INTO upload_reservations (id, user_id, collection_id, reserved_bytes) "
                    "VALUES (?, ?, ?, ?)",
                    (str(uuid4()), owner_id, other_private["id"], 10),
                )


def test_collection_and_session_survive_restart(settings: Settings) -> None:
    with TestClient(create_app(settings), base_url=ORIGIN) as first:
        headers = signup_and_login(first, "reader")
        collection = create_collection(first, headers, "Kept on disk")
        token = first.cookies[auth.SESSION_COOKIE]

    with TestClient(create_app(settings), base_url=ORIGIN) as restarted:
        restarted.cookies.set(auth.SESSION_COOKIE, token)
        assert restarted.get("/api/collections").json() == [collection]
        assert restarted.delete(f"/api/collections/{collection['id']}", headers=headers).status_code == 204


def test_safe_error_responses_and_logs(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    key = "test-provider-key-never-logged"

    @client.app.get("/api/test-error")
    def fail() -> None:
        raise RuntimeError(key)

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        invalid = client.post("/api/auth/signup", json={"username": {}, "password": key}, headers=ORIGIN_HEADER)
        missing = client.get(f"/api/{key}?query={key}")
        failed = client.get(f"/api/test-error?query={key}")
    for response, status, code in (
        (invalid, 422, "validation_error"),
        (missing, 404, "not_found"),
        (failed, 500, "internal_error"),
    ):
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert response.headers["Cache-Control"] == "private, no-store"
        assert key not in response.text
    assert "Route /api/test-error returned 500" in caplog.text
    assert key not in caplog.text
