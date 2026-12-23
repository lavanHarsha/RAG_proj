import json
from collections.abc import Sequence
from dataclasses import dataclass
from sqlite3 import Connection, Row

from ..storage.documents import DocumentError, DocumentStore


@dataclass(frozen=True)
class SearchScope:
    owner: str
    collection: str
    documents: tuple[str, ...]

    @classmethod
    def freeze(
        cls, connection: Connection, owner: str, collection: str, requested: Sequence[str] | None,
    ) -> "SearchScope":
        DocumentStore.require_collection(connection, owner, collection)
        sql = "SELECT id, status FROM documents WHERE user_id = ? AND collection_id = ?"
        parameters = (owner, collection)
        if requested is not None:
            sql += " AND id IN (SELECT value FROM json_each(?))"
            parameters += (json.dumps(list(requested)),)
        rows = connection.execute(sql + " ORDER BY id", parameters).fetchall()
        if requested is not None and len(rows) != len(set(requested)):
            raise DocumentError(404, "not_found", "Document not found.")
        return cls(owner, collection, tuple(row["id"] for row in rows if row["status"] == "ready"))

    def chunks(self, connection: Connection, candidates: Sequence[str]) -> dict[str, Row]:
        if not candidates or not self.documents:
            return {}
        rows = connection.execute(
            """SELECT chunks.id AS chunk_id, chunks.document_id, chunks.text, documents.filename,
                      COALESCE(chunks.page_start, chunks.page) AS page_start,
                      COALESCE(chunks.page_end, chunks.page) AS page_end,
                      chunks.line_start, chunks.line_end, chunks.heading, chunks.paragraph_no,
                      chunks.paragraph_end, chunks.char_start, chunks.char_end
               FROM chunks JOIN documents
                 ON documents.id = chunks.document_id AND documents.user_id = chunks.user_id
                 AND documents.collection_id = chunks.collection_id
               WHERE chunks.user_id = ? AND chunks.collection_id = ? AND documents.status = 'ready'
                 AND chunks.document_id IN (SELECT value FROM json_each(?))
                 AND chunks.id IN (SELECT value FROM json_each(?))""",
            (self.owner, self.collection, json.dumps(self.documents), json.dumps(list(candidates))),
        )
        return {row["chunk_id"]: row for row in rows}
