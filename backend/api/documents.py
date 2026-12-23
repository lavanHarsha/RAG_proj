from time import time
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ..ingestion.upload import UploadBatch
from ..storage.documents import DocumentError, DocumentStore
from .auth import CurrentSession
from .errors import ApiError, ErrorDetail

router = APIRouter(tags=["documents"])


class DocumentResponse(BaseModel):
    id: str
    collection_id: str
    filename: str
    type: Literal["pdf", "docx", "txt"]
    stored_bytes: int
    status: Literal["uploaded", "extracting", "indexing", "ready", "failed"]
    error: str | None
    processed_units: int
    total_units: int | None
    indexed_chunks: int
    total_chunks: int | None
    can_retry: bool
    created_at: str


class UploadResult(BaseModel):
    filename: str
    document: DocumentResponse | None = None
    duplicate: bool = False
    error: ErrorDetail | None = None


class UploadResponse(BaseModel):
    files: list[UploadResult]
    error: ErrorDetail | None = None


def check_upload(store: DocumentStore, user_id: str, collection_id: str) -> None:
    now = int(time())
    start = now - now % 60
    with store.db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        store.require_collection(connection, user_id, collection_id)
        result = connection.execute(
            """INSERT INTO rate_counters (operation, subject_key, window_start, count)
               VALUES ('upload', ?, ?, 1)
               ON CONFLICT (operation, subject_key, window_start) DO UPDATE SET count = count + 1
               RETURNING count""",
            (user_id, start),
        ).fetchone()
        if result["count"] > 10:
            raise ApiError(429, "rate_limited", "Too many uploads. Try again shortly.",
                           {"Retry-After": str(start + 60 - now)})
        connection.execute(
            "DELETE FROM rate_counters WHERE operation = 'upload' AND window_start < ?", (start,)
        )


@router.post(
    "/collections/{collection_id}/documents",
    status_code=202,
    openapi_extra={"requestBody": {
        "required": True, "content": {"multipart/form-data": {"schema": {
            "type": "object", "required": ["files"], "properties": {
                "files": {"type": "array", "items": {"type": "string", "format": "binary"}}
            },
        }}},
    }},
)
async def upload_documents(collection_id: str, request: Request, session: CurrentSession) -> UploadResponse:
    store = request.app.state.documents
    worker = request.app.state.extraction
    await run_in_threadpool(check_upload, store, session.id, collection_id)
    batch = UploadBatch(store, session.id, collection_id, worker.wake.set)
    result = await batch.parse(request.headers.get("content-type", ""), request.stream())
    return UploadResponse.model_validate(result)


@router.get("/collections/{collection_id}/documents")
def list_documents(collection_id: str, request: Request, session: CurrentSession) -> list[DocumentResponse]:
    rows = request.app.state.documents.list(session.id, collection_id)
    return [DocumentResponse(**dict(row)) for row in rows]


@router.get("/documents/{document_id}/status")
def document_status(document_id: str, request: Request, session: CurrentSession) -> DocumentResponse:
    row = request.app.state.documents.status(session.id, document_id)
    return DocumentResponse(**dict(row))


@router.post("/documents/{document_id}/retry", status_code=202)
def retry_document(document_id: str, request: Request, session: CurrentSession) -> DocumentResponse:
    row = request.app.state.documents.retry_index(session.id, document_id)
    request.app.state.extraction.wake.set()
    return DocumentResponse(**dict(row))


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, request: Request, session: CurrentSession) -> Response:
    request.app.state.documents.delete(session.id, document_id)
    request.app.state.extraction.wake.set()
    return Response(status_code=204)


@router.get("/usage")
def usage(request: Request, session: CurrentSession) -> dict[str, int]:
    settings = request.app.state.settings
    with request.app.state.database.connect() as connection:
        count = connection.execute(
            "SELECT count(*) FROM documents WHERE user_id = ?", (session.id,)
        ).fetchone()[0]
    return {
        "max_file_mb": settings.max_file_mb,
        "max_files_per_upload": settings.max_files_per_upload,
        "max_docs_per_collection": settings.max_docs_per_collection,
        "max_docs_per_user": settings.max_docs_per_user,
        "documents_used": count,
    }
