import asyncio
import logging
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock
from starlette.exceptions import HTTPException

from .api import ask, auth, collections, documents, search, workspace
from .api.errors import ErrorResponse, error_response, http_error, validation_error
from .config import PROJECT_ROOT, Settings, load_settings
from .ingestion.worker import ExtractionWorker
from .storage.db import Database
from .storage.documents import DocumentError, DocumentStore

logger = logging.getLogger("uvicorn.error")


def health() -> dict[str, str]:
    return {"status": "ok"}


async def document_error(_request: Request, exc: DocumentError) -> Response:
    return error_response(exc.status, exc.code, str(exc))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else load_settings()
    database = Database(settings.database_path)
    store = DocumentStore(database, settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        database.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(database.path.parent / "worker.lock", timeout=0):
            database.initialize()
            app.state.rate_key = secrets.token_bytes(32)
            app.state.dummy_password_hash = auth.password_hasher.hash(secrets.token_urlsafe(32))
            worker = ExtractionWorker(store)
            worker.start()
            app.state.extraction = worker
            try:
                yield
            finally:
                await asyncio.to_thread(worker.stop)

    app = FastAPI(title="Multi-Document RAG", lifespan=lifespan)
    app.state.settings = settings
    app.state.database = database
    app.state.documents = store
    app.add_exception_handler(HTTPException, http_error)
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(DocumentError, document_error)

    @app.middleware("http")
    async def log_response(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        try:
            response = await call_next(request)
        except Exception:
            logger.error("Unhandled request error")
            response = error_response(500, "internal_error", "An unexpected server error occurred.")
        response.headers["Cache-Control"] = "private, no-store"
        route = getattr(request.scope.get("route"), "path", "(unmatched)")
        logger.info("Route %s returned %s", route, response.status_code)
        return response

    api = APIRouter(prefix="/api", responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
        507: {"model": ErrorResponse},
    })
    api.include_router(auth.router)
    api.include_router(collections.router)
    api.include_router(documents.router)
    api.include_router(search.router)
    api.include_router(ask.router)
    api.include_router(workspace.router)
    api.add_api_route("/health", health, methods=["GET"])
    app.include_router(api)
    app.add_api_route("/health", health, methods=["GET"], include_in_schema=False)
    frontend = PROJECT_ROOT / "frontend" / "dist"
    if (frontend / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="frontend-assets")

        @app.get("/", include_in_schema=False)
        def dashboard() -> FileResponse:
            return FileResponse(frontend / "index.html")

    return app


app = create_app()
