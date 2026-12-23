from fastapi import APIRouter, Request

from ..generation.ollama import ModelStatus
from ..retrieval.scope import SearchScope
from ..storage.documents import DocumentError
from .auth import CurrentSession
from .schemas import SourceChunk

router = APIRouter(tags=["workspace"])


class Passage(SourceChunk):
    before: str
    after: str


@router.get("/model/status")
def model_status(request: Request, _session: CurrentSession) -> ModelStatus:
    return request.app.state.extraction.ask.generator.status()


@router.get("/chunks/{chunk_id}")
def open_passage(chunk_id: str, request: Request, session: CurrentSession) -> Passage:
    with request.app.state.database.connect() as connection:
        connection.execute("BEGIN")
        context = connection.execute(
            """SELECT c.collection_id, c.document_id,
                      substr(s.text, max(1, c.char_start - s.char_start - 400 + 1),
                                     min(400, c.char_start - s.char_start)) AS before,
                      substr(e.text, c.char_end - e.char_start + 1, 400) AS after
               FROM chunks AS c
               JOIN documents AS d ON d.id = c.document_id AND d.user_id = c.user_id
                  AND d.collection_id = c.collection_id
               JOIN segments AS s ON s.id = c.segment_id AND s.user_id = c.user_id
                  AND s.document_id = c.document_id
               JOIN segments AS e ON e.id = coalesce(c.segment_end_id, c.segment_id)
                  AND e.user_id = c.user_id AND e.document_id = c.document_id
               WHERE c.id = ? AND c.user_id = ? AND d.status = 'ready'""",
            (chunk_id, session.id),
        ).fetchone()
        if context is None:
            raise DocumentError(404, "not_found", "Passage not found.")
        scope = SearchScope(session.id, context["collection_id"], (context["document_id"],))
        source = scope.chunks(connection, [chunk_id])[chunk_id]
        return Passage(**dict(source), before=context["before"], after=context["after"])
