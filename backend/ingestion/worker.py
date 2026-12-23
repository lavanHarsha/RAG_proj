import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

from ..generation.jobs import AskJobs
from ..indexing.embeddings import ModelUnavailable
from ..indexing.service import DocumentIndex, JobCancelled, check_job
from ..retrieval.jobs import SearchJobs
from ..storage.documents import DocumentStore
from .extract import ExtractionError, extract_batches, normalize_newlines

logger = logging.getLogger("uvicorn.error")
MAX_EXTRACTED_CHARS = 25_000_000


class ExtractionWorker:
    def __init__(self, store: DocumentStore):
        self.store = store
        self.indices = DocumentIndex(store)
        self.search = SearchJobs(self.indices)
        self.ask = AskJobs(self.search.retriever)
        self.wake = Event()
        self.stopping = Event()
        self.thread = Thread(target=self.run, name="document-extraction", daemon=True)

    def start(self) -> None:
        self.store.recover()
        self.indices.recover()
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        self.wake.set()
        self.thread.join()

    def claim(self) -> sqlite3.Row | None:
        with self.store.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            job = connection.execute(
                """SELECT jobs.id AS job_id, jobs.user_id, jobs.kind, jobs.request_json, jobs.document_ids,
                          documents.id, documents.type, jobs.collection_id, documents.status
                   FROM jobs LEFT JOIN documents ON jobs.kind = 'index'
                       AND documents.id = json_extract(jobs.document_ids, '$[0]')
                       AND documents.user_id = jobs.user_id
                       AND documents.collection_id = jobs.collection_id
                   WHERE jobs.state = 'queued'
                       AND (jobs.kind IN ('search', 'ask')
                            OR (jobs.kind = 'index' AND documents.status IN ('uploaded', 'indexing')))
                   ORDER BY jobs.created_at, jobs.rowid LIMIT 1"""
            ).fetchone()
            if job is not None:
                connection.execute(
                    """UPDATE jobs SET state = 'running', started_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                       WHERE id = ? AND user_id = ?""",
                    (job["job_id"], job["user_id"]),
                )
                if job["status"] == "uploaded":
                    connection.execute(
                        """UPDATE documents SET status = 'extracting', indexed_chunks = 0, total_chunks = NULL,
                                                index_version = NULL
                           WHERE id = ? AND user_id = ?""",
                        (job["id"], job["user_id"]),
                    )
                    connection.execute(
                        "DELETE FROM segments WHERE document_id = ? AND user_id = ?",
                        (job["id"], job["user_id"]),
                    )
        return job

    def run(self) -> None:
        while not self.stopping.is_set():
            self.wake.clear()
            try:
                self.store.cleanup(self.indices.vectors.delete_document)
                job = self.claim()
                if job is not None:
                    if job["kind"] == "search":
                        self.search.process(job)
                    elif job["kind"] == "ask":
                        self.ask.process(job)
                    else:
                        self.process(job)
                    continue
            except (OSError, sqlite3.Error):
                logger.error("Document queue operation failed; queued work will be retried")
            self.wake.wait(0.5)

    def save_batch(self, job: sqlite3.Row, rows: list[tuple], processed: int, total: int | None) -> None:
        with self.store.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            check_job(connection, job)
            connection.executemany(
                """INSERT INTO segments (id, user_id, document_id, text, page, heading, paragraph_no,
                                         line_start, line_end, char_start, char_end)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
            connection.execute(
                "UPDATE documents SET processed_units = ?, total_units = ? WHERE id = ? AND user_id = ?",
                (processed, total, job["id"], job["user_id"]),
            )

    def finish(self, job: sqlite3.Row, error: str | None) -> None:
        with self.store.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            check_job(connection, job)
            if error is None:
                progress = connection.execute(
                    "SELECT indexed_chunks, total_chunks FROM documents WHERE id = ? AND user_id = ?",
                    (job["id"], job["user_id"]),
                ).fetchone()
                if not progress["total_chunks"] or progress["indexed_chunks"] != progress["total_chunks"]:
                    raise RuntimeError("The document does not have a complete index")
            connection.execute(
                "UPDATE documents SET status = ?, error = ? WHERE id = ? AND user_id = ?",
                ("failed" if error else "ready", error, job["id"], job["user_id"]),
            )
            connection.execute(
                """UPDATE jobs SET state = ?, error = ?, finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE id = ? AND user_id = ?""",
                ("failed" if error else "succeeded", error, job["job_id"], job["user_id"]),
            )

    def process(self, job: sqlite3.Row) -> None:
        try:
            if job["status"] == "uploaded" and not self.extract(job):
                return
            try:
                self.indices.index(job, self.stopping)
                self.finish(job, None)
            except JobCancelled:
                return
            except ModelUnavailable as exc:
                self.finish(job, str(exc))
            except Exception:
                logger.warning("A document could not be indexed")
                self.finish(job, "Indexing failed. Retry to continue from the last saved batch.")
        except JobCancelled:
            return

    def extract(self, job: sqlite3.Row) -> bool:
        folder = self.store.directory(job["user_id"], job["id"])
        partial = folder / "full.part"
        error = None
        try:
            try:
                self.write_segments(job, folder, partial)
            except JobCancelled:
                raise
            except ExtractionError as exc:
                error = str(exc)
            except Exception:
                logger.warning("A document could not be extracted")
                error = f"The {job['type'].upper()} could not be read. Check the file and upload a readable copy."
            with self.store.db.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                check_job(connection, job)
                if error is None:
                    partial.replace(folder / "full.txt")
                    connection.execute(
                        "UPDATE documents SET status = 'indexing' WHERE id = ? AND user_id = ?",
                        (job["id"], job["user_id"]),
                    )
                else:
                    connection.execute(
                        "DELETE FROM segments WHERE document_id = ? AND user_id = ?",
                        (job["id"], job["user_id"]),
                    )
                    (folder / "full.txt").unlink(missing_ok=True)
            if error:
                self.finish(job, error)
            return error is None
        finally:
            partial.unlink(missing_ok=True)

    def write_segments(self, job: sqlite3.Row, folder: Path, partial: Path) -> None:
        encoding = json.loads(job["request_json"]).get("encoding")
        kind = job["type"]
        separator = "" if kind == "txt" else "\n"
        offset = 0
        has_text = False
        rows = []
        batch_chars = 0
        processed = 0
        total = None
        batches_since_save = 0
        reader = extract_batches(folder / "original", kind, encoding)
        with partial.open("w", encoding="utf-8", newline="") as output, closing(reader):
            for batch in reader:
                if self.stopping.is_set():
                    raise JobCancelled
                processed, total = batch.processed, batch.total
                for segment in batch.segments:
                    if offset:
                        output.write(separator)
                        offset += len(separator)
                    text = normalize_newlines(segment.text)
                    end = offset + len(text)
                    if kind != "txt" and end > MAX_EXTRACTED_CHARS:
                        raise ExtractionError("The extracted text exceeds 25 million characters. Split the file and retry.")
                    output.write(text)
                    has_text = has_text or bool(text.strip())
                    rows.append((str(uuid4()), job["user_id"], job["id"], text, segment.page,
                                 segment.heading, segment.paragraph_no, segment.line_start,
                                 segment.line_end, offset, end))
                    offset = end
                    batch_chars += len(text)
                batches_since_save += 1
                if processed == 1 or batches_since_save >= 16 or batch_chars >= 256 * 1024:
                    self.save_batch(job, rows, processed, total)
                    rows.clear()
                    batch_chars = 0
                    batches_since_save = 0
            if not has_text:
                if kind == "pdf":
                    raise ExtractionError("This PDF has no selectable text. It may be a scan. Upload a text-based copy.")
                raise ExtractionError("This document contains no readable text.")
            self.save_batch(job, rows, processed, total if total is not None else processed)
