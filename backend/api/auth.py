import hashlib
import re
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore
from time import time
from typing import Annotated
from uuid import uuid4

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.security import APIKeyCookie

from .auth_limits import check_auth_rate
from .errors import ApiError
from .schemas import LoginRequest, SessionResponse, SignupRequest, UserResponse

router = APIRouter(prefix="/auth", tags=["auth"])
SESSION_COOKIE = "__Host-session"
COOKIE_ATTRIBUTES = {"path": "/", "secure": True, "httponly": True, "samesite": "lax"}
session_cookie = APIKeyCookie(name=SESSION_COOKIE, auto_error=False)
SessionCookie = Annotated[str | None, Depends(session_cookie)]
CsrfHeader = Annotated[str | None, Header(alias="X-CSRF-Token")]
password_hasher = PasswordHasher()
password_slots = BoundedSemaphore(2)
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")


@contextmanager
def password_slot() -> Iterator[None]:
    if not password_slots.acquire(blocking=False):
        raise ApiError(
            503, "auth_busy", "Authentication is busy. Try again shortly.", {"Retry-After": "1"}
        )
    try:
        yield
    finally:
        password_slots.release()


def token_digest(token: str | None) -> str | None:
    if token and TOKEN_PATTERN.fullmatch(token):
        return hashlib.sha256(token.encode("ascii")).hexdigest()
    return None


def require_origin(request: Request) -> None:
    if request.headers.getlist("origin") != [request.app.state.settings.public_origin]:
        raise ApiError(403, "invalid_origin", "Request origin is not allowed.")


def current_session(
    request: Request, token: SessionCookie, csrf_token: CsrfHeader = None
) -> SessionResponse:
    failure = ApiError(401, "authentication_required", "Sign in to continue.")
    digest = token_digest(token)
    if digest is None:
        raise failure

    settings = request.app.state.settings
    with request.app.state.database.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        now = int(time())
        row = connection.execute(
            """SELECT users.id, users.username_norm AS username, sessions.csrf_binding
               FROM sessions JOIN users ON users.id = sessions.user_id
               WHERE token_digest = ? AND expires_at > ? AND last_seen_at > ?""",
            (digest, now, now - settings.session_idle_seconds),
        ).fetchone()
        if row is None:
            raise failure
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            require_origin(request)
            if (
                csrf_token is None
                or len(csrf_token) != 43
                or not csrf_token.isascii()
                or not secrets.compare_digest(csrf_token, row["csrf_binding"])
            ):
                raise ApiError(403, "invalid_csrf", "A valid CSRF token is required.")
        connection.execute(
            "UPDATE sessions SET last_seen_at = max(last_seen_at, ?) WHERE token_digest = ?",
            (now, digest),
        )
    return SessionResponse(id=row["id"], username=row["username"], csrf_token=row["csrf_binding"])


CurrentSession = Annotated[SessionResponse, Depends(current_session)]


@router.post("/signup", status_code=201, dependencies=[Depends(require_origin)])
def signup(payload: SignupRequest, request: Request) -> UserResponse:
    check_auth_rate(request, "signup", int(time()))
    username = payload.username.lower()
    with password_slot():
        password_hash = password_hasher.hash(payload.password.get_secret_value())
    with request.app.state.database.connect() as connection:
        user = connection.execute(
            """INSERT INTO users (id, username_norm, password_hash) VALUES (?, ?, ?)
               ON CONFLICT (username_norm) DO NOTHING RETURNING id""",
            (str(uuid4()), username, password_hash),
        ).fetchone()
    if user is None:
        raise ApiError(409, "username_taken", "Username is already in use.")
    return UserResponse(id=user["id"], username=username)


@router.post("/login", dependencies=[Depends(require_origin)])
def login(request: Request, payload: LoginRequest, response: Response) -> SessionResponse:
    username = payload.username.lower()
    check_auth_rate(request, "login", int(time()), username)
    database = request.app.state.database
    with database.connect() as connection:
        user = connection.execute(
            "SELECT id, password_hash FROM users WHERE username_norm = ?", (username,)
        ).fetchone()
    stored_hash = user["password_hash"] if user else request.app.state.dummy_password_hash
    with password_slot():
        try:
            password_hasher.verify(stored_hash, payload.password.get_secret_value())
        except VerifyMismatchError:
            raise ApiError(401, "invalid_credentials", "Invalid username or password.") from None
    if user is None:
        raise ApiError(401, "invalid_credentials", "Invalid username or password.")

    now = int(time())
    settings = request.app.state.settings
    token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)
    old_digest = token_digest(request.cookies.get(SESSION_COOKIE))
    with database.connect() as connection:
        connection.execute(
            "DELETE FROM sessions WHERE expires_at <= ? OR last_seen_at <= ? OR token_digest = ?",
            (now, now - settings.session_idle_seconds, old_digest),
        )
        connection.execute(
            """INSERT INTO sessions (token_digest, user_id, csrf_binding, created_at,
                                     last_seen_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (token_digest(token), user["id"], csrf_token, now, now, now + settings.session_absolute_seconds),
        )
    response.set_cookie(SESSION_COOKIE, token, max_age=settings.session_absolute_seconds, **COOKIE_ATTRIBUTES)
    return SessionResponse(id=user["id"], username=username, csrf_token=csrf_token)


@router.get("/me")
def me(session: CurrentSession) -> SessionResponse:
    return session


@router.post("/logout", status_code=204)
def logout(request: Request, token: SessionCookie, session: CurrentSession) -> Response:
    with request.app.state.database.connect() as connection:
        connection.execute(
            "DELETE FROM sessions WHERE token_digest = ? AND user_id = ?",
            (token_digest(token), session.id),
        )
    response = Response(status_code=204)
    response.delete_cookie(SESSION_COOKIE, **COOKIE_ATTRIBUTES)
    return response
