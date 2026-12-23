from collections.abc import Iterator
from sqlite3 import Connection, Row
from threading import Event
from uuid import UUID, uuid5

from ..storage.documents import DocumentStore
from .bm25 import BM25Index, save_bm25_batch
from .chunks import Chunk, Segment, make_chunks
from .embeddings import MODEL_REVISION, BgeEmbedder, model_directory
from .vectors import VectorIndex

CHUNK_BATCH = 32


class JobCancelled(Exception):
    pass


def check_job(connection: Connection, job: Row) -> None:
    if not connection.execute(
        "SELECT 1 FROM jobs WHERE id = ? AND user_id = ? AND state = 'running'",
        (job["job_id"], job["user_id"]),
    ).fetchone():
        raise JobCancelled


class DocumentIndex:
    def __init__(self, store: DocumentStore):
        self.store = store
        self.db = store.db
        settings = store.settings
        self.vectors = VectorIndex(self.db.path.parent / "chroma")
        self.bm25 = BM25Index(self.db)
        self.embedder = BgeEmbedder(model_directory(settings))
        self.version = f"bge:{MODEL_REVISION}:1:{settings.chunk_size}:{settings.chunk_overlap}"

    def recover(self) -> None:
        with self.db.connect() as connection:
            documents = connection.execute(
                """SELECT id, user_id, collection_id, status, indexed_chunks, total_chunks, index_version
                   FROM documents WHERE status IN ('ready', 'indexing')"""
            ).fetchall()
        for document in documents:
            owner, doc_id = document["user_id"], document["id"]
            current = document["index_version"] == self.version and bool(document["total_chunks"])
            confirmed = document["total_chunks"] if document["status"] == "ready" else document["indexed_chunks"]
            canonical = self.store.full_text_path(owner, doc_id)
            if current and canonical.is_file() and self.has_vectors(document, confirmed):
                continue
            with self.db.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """UPDATE documents SET status = ?, error = NULL, indexed_chunks = 0,
                                            total_chunks = ?
                       WHERE id = ? AND user_id = ?""",
                    ("indexing" if canonical.is_file() else "uploaded",
                     document["total_chunks"] if current and canonical.is_file() else None, doc_id, owner),
                )
                self.store.queue_index(connection, owner, document["collection_id"], doc_id)
        self.bm25.rebuild()

    def has_vectors(self, document: Row, confirmed: int) -> bool:
        after = 0
        while after < confirmed:
            limit = min(CHUNK_BATCH, confirmed - after)
            rows = self.chunk_page(document["user_id"], document["id"], after, limit)
            if [row["chunk_index"] for row in rows] != list(range(after, after + limit)):
                return False
            if not self.vectors.contains([row["id"] for row in rows]):
                return False
            after += len(rows)
        return after == confirmed

    def segments(self, owner: str, doc_id: str) -> Iterator[Segment]:
        after = -1
        while True:
            with self.db.connect() as connection:
                batch = connection.execute(
                    """SELECT id, text, char_start, page, heading, paragraph_no, line_start
                       FROM segments WHERE user_id = ? AND document_id = ? AND char_start > ?
                       ORDER BY char_start LIMIT 16""",
                    (owner, doc_id, after),
                ).fetchall()
            if not batch:
                return
            for row in batch:
                yield Segment(**dict(row))
            after = batch[-1]["char_start"]

    def save_chunks(self, job: Row, chunks: list[tuple[str, int, Chunk]]) -> None:
        owner, doc_id, collection = job["user_id"], job["id"], job["collection_id"]
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            check_job(connection, job)
            connection.executemany(
                """INSERT INTO chunks (id, user_id, document_id, collection_id, segment_id, segment_end_id,
                                       text, chunk_index, token_count, page, page_start, page_end, heading,
                                       paragraph_no, paragraph_end, line_start, line_end, char_start, char_end)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [(chunk_id, owner, doc_id, collection, chunk.segment_id, chunk.segment_end_id,
                  chunk.text, index, chunk.token_count, chunk.page_start, chunk.page_start, chunk.page_end,
                  chunk.heading, chunk.paragraph_no, chunk.paragraph_end, chunk.line_start, chunk.line_end,
                  chunk.char_start, chunk.char_end)
                 for chunk_id, index, chunk in chunks],
            )
            save_bm25_batch(connection, [(chunk_id, owner, chunk.text) for chunk_id, _, chunk in chunks])

    def prepare(self, job: Row, stopping: Event) -> tuple[int, int]:
        owner, doc_id = job["user_id"], job["id"]
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            check_job(connection, job)
            document = connection.execute(
                "SELECT total_chunks, indexed_chunks, index_version FROM documents WHERE user_id = ? AND id = ?",
                (owner, doc_id),
            ).fetchone()
            if document["total_chunks"] and document["index_version"] == self.version:
                return document["total_chunks"], document["indexed_chunks"]
            connection.execute("DELETE FROM chunks WHERE user_id = ? AND document_id = ?", (owner, doc_id))
            connection.execute(
                """UPDATE documents SET total_chunks = NULL, indexed_chunks = 0, index_version = ?
                   WHERE user_id = ? AND id = ?""",
                (self.version, owner, doc_id),
            )
        self.vectors.delete_document(owner, doc_id)

        namespace = UUID(doc_id)
        settings = self.store.settings
        pending = []
        count = 0
        source_path = self.store.full_text_path(owner, doc_id)
        with source_path.open("r", encoding="utf-8", newline="") as source:
            chunks = make_chunks(
                source, self.segments(owner, doc_id), self.embedder.tokenizer,
                settings.chunk_size, settings.chunk_overlap,
            )
            for count, chunk in enumerate(chunks, 1):
                if stopping.is_set():
                    raise JobCancelled
                chunk_id = str(uuid5(namespace, f"{self.version}:{count}:{chunk.char_start}:{chunk.char_end}"))
                pending.append((chunk_id, count - 1, chunk))
                if len(pending) == CHUNK_BATCH:
                    self.save_chunks(job, pending)
                    pending.clear()
        if not count:
            raise ValueError("Document has no tokens to index")
        if pending:
            self.save_chunks(job, pending)
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            check_job(connection, job)
            connection.execute(
                "UPDATE documents SET total_chunks = ? WHERE user_id = ? AND id = ?",
                (count, owner, doc_id),
            )
        return count, 0

    def chunk_page(self, owner: str, doc_id: str, start: int, limit: int) -> list[Row]:
        with self.db.connect() as connection:
            return connection.execute(
                """SELECT id, user_id, collection_id, document_id, text, chunk_index
                   FROM chunks WHERE user_id = ? AND document_id = ? AND chunk_index >= ?
                   ORDER BY chunk_index LIMIT ?""",
                (owner, doc_id, start, limit),
            ).fetchall()

    def index(self, job: Row, stopping: Event) -> None:
        total, indexed = self.prepare(job, stopping)
        owner, doc_id = job["user_id"], job["id"]
        while indexed < total:
            if stopping.is_set():
                raise JobCancelled
            with self.db.connect() as connection:
                check_job(connection, job)
            batch = self.chunk_page(owner, doc_id, indexed, self.store.settings.embedding_batch_size)
            if [row["chunk_index"] for row in batch] != list(
                range(indexed, min(total, indexed + self.store.settings.embedding_batch_size))
            ):
                raise ValueError("Indexing manifest is incomplete")
            vectors = self.embedder.embed_passages([row["text"] for row in batch])
            with self.db.connect() as connection:
                check_job(connection, job)
            self.vectors.upsert(batch, vectors)
            if not self.vectors.contains([row["id"] for row in batch]):
                raise RuntimeError("Chroma did not persist the embedding batch")
            indexed += len(batch)
            with self.db.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                check_job(connection, job)
                connection.execute(
                    "UPDATE documents SET indexed_chunks = ? WHERE user_id = ? AND id = ?",
                    (indexed, owner, doc_id),
                )
