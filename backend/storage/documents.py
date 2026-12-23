import json
import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path
from uuid import UUID, uuid4

from ..config import Settings
from .db import Database

logger = logging.getLogger("uvicorn.error")
METADATA = (
    "id, collection_id, filename, type, stored_bytes, status, error, "
    "processed_units, total_units, indexed_chunks, total_chunks, created_at, "
    "(status = 'failed' AND index_version IS NOT NULL) AS can_retry"
)


class DocumentError(ValueError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class DocumentStore:
    def __init__(self, database: Database, settings: Settings):
        self.db = database
        self.settings = settings
        self.originals = database.path.parent / "originals"
        self.staging = database.path.parent / "staging"

    @staticmethod
    def require_collection(connection: sqlite3.Connection, user_id: str, collection_id: str) -> None:
        if not connection.execute(
            "SELECT 1 FROM collections WHERE user_id = ? AND id = ?", (user_id, collection_id)
        ).fetchone():
            raise DocumentError(404, "not_found", "Collection not found.")

    def directory(self, user_id: str, document_id: str) -> Path:
        return self.originals / str(UUID(user_id)) / str(UUID(document_id))

    def full_text_path(self, user_id: str, document_id: str) -> Path:
        return self.directory(user_id, document_id) / "full.txt"

    def admit(
        self, user_id: str, collection_id: str, staged: Path, filename: str,
        kind: str, encoding: str | None, size: int, digest: str,
    ) -> tuple[sqlite3.Row, bool]:
        folder = None
        try:
            with self.db.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                self.require_collection(connection, user_id, collection_id)
                existing = connection.execute(
                    f"SELECT {METADATA} FROM documents WHERE user_id = ? AND collection_id = ? AND file_hash = ?",
                    (user_id, collection_id, digest),
                ).fetchone()
                if existing:
                    return existing, True
                limits = connection.execute(
                    "SELECT count(*), count(CASE WHEN collection_id = ? THEN 1 END) "
                    "FROM documents WHERE user_id = ?",
                    (collection_id, user_id),
                ).fetchone()
                if limits[0] >= self.settings.max_docs_per_user:
                    raise DocumentError(409, "user_document_limit", "Your account has reached its document limit.")
                if limits[1] >= self.settings.max_docs_per_collection:
                    raise DocumentError(409, "collection_document_limit", "This collection has reached its document limit.")
                document_id = str(uuid4())
                folder = self.directory(user_id, document_id)
                folder.mkdir(parents=True)
                staged.replace(folder / "original")
                row = connection.execute(
                    f"""INSERT INTO documents (id, user_id, collection_id, filename, type,
                                                file_hash, stored_bytes, status)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded') RETURNING {METADATA}""",
                    (document_id, user_id, collection_id, filename, kind, digest, size),
                ).fetchone()
                connection.execute(
                    """INSERT INTO jobs (id, user_id, collection_id, kind, document_ids, request_json)
                       VALUES (?, ?, ?, 'index', ?, ?)""",
                    (str(uuid4()), user_id, collection_id, json.dumps([document_id]),
                     json.dumps({"encoding": encoding})),
                )
            return row, False
        except BaseException:
            if folder is not None and folder.exists():
                self.remove_files(folder)
            raise

    def list(self, user_id: str, collection_id: str) -> list[sqlite3.Row]:
        with self.db.connect() as connection:
            connection.execute("BEGIN")
            self.require_collection(connection, user_id, collection_id)
            return connection.execute(
                f"SELECT {METADATA} FROM documents WHERE user_id = ? AND collection_id = ? ORDER BY created_at, id",
                (user_id, collection_id),
            ).fetchall()

    def status(self, user_id: str, document_id: str) -> sqlite3.Row:
        with self.db.connect() as connection:
            row = connection.execute(
                f"SELECT {METADATA} FROM documents WHERE user_id = ? AND id = ?",
                (user_id, document_id),
            ).fetchone()
        if row is None:
            raise DocumentError(404, "not_found", "Document not found.")
        return row

    @staticmethod
    def queue_index(connection: sqlite3.Connection, user_id: str, collection_id: str, document_id: str) -> None:
        row = connection.execute(
            """SELECT id FROM jobs WHERE user_id = ? AND collection_id = ? AND kind = 'index'
               AND json_extract(document_ids, '$[0]') = ? ORDER BY rowid DESC LIMIT 1""",
            (user_id, collection_id, document_id),
        ).fetchone()
        if row:
            connection.execute(
                """UPDATE jobs SET state = 'queued', started_at = NULL, finished_at = NULL, error = NULL
                   WHERE user_id = ? AND id = ?""",
                (user_id, row["id"]),
            )
        else:
            connection.execute(
                """INSERT INTO jobs (id, user_id, collection_id, kind, document_ids, request_json)
                   VALUES (?, ?, ?, 'index', ?, '{}')""",
                (str(uuid4()), user_id, collection_id, json.dumps([document_id])),
            )

    def retry_index(self, user_id: str, document_id: str) -> sqlite3.Row:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT collection_id, status FROM documents WHERE user_id = ? AND id = ?",
                (user_id, document_id),
            ).fetchone()
            if row is None:
                raise DocumentError(404, "not_found", "Document not found.")
            if row["status"] != "failed" or not self.full_text_path(user_id, document_id).is_file():
                raise DocumentError(409, "retry_unavailable", "Only failed indexing jobs can be retried.")
            self.queue_index(connection, user_id, row["collection_id"], document_id)
            return connection.execute(
                f"""UPDATE documents SET status = 'indexing', error = NULL
                    WHERE user_id = ? AND id = ? RETURNING {METADATA}""",
                (user_id, document_id),
            ).fetchone()

    def mark_for_cleanup(self, connection: sqlite3.Connection, user_id: str, documents) -> None:
        connection.executemany(
            """INSERT INTO pending_cleanup (id, user_id, document_id, private_path, stored_bytes)
               VALUES (?, ?, ?, ?, ?)""",
            [
                (str(uuid4()), user_id, row["id"], f"{user_id}/{row['id']}", row["stored_bytes"])
                for row in documents
            ],
        )

    def delete(self, user_id: str, document_id: str) -> None:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """DELETE FROM documents WHERE user_id = ? AND id = ?
                   RETURNING id, collection_id, stored_bytes""",
                (user_id, document_id),
            ).fetchone()
            if row is None:
                raise DocumentError(404, "not_found", "Document not found.")
            self.mark_for_cleanup(connection, user_id, [row])
            scope = (user_id, row["collection_id"], document_id)
            for table in ("jobs", "answers"):
                connection.execute(
                    f"""DELETE FROM {table} WHERE user_id = ? AND collection_id = ?
                        AND EXISTS (SELECT 1 FROM json_each(document_ids) WHERE value = ?)""",
                    scope,
                )

    def delete_collection(self, user_id: str, collection_id: str) -> None:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.require_collection(connection, user_id, collection_id)
            documents = connection.execute(
                "SELECT id, stored_bytes FROM documents WHERE user_id = ? AND collection_id = ?",
                (user_id, collection_id),
            ).fetchall()
            self.mark_for_cleanup(connection, user_id, documents)
            connection.execute(
                "DELETE FROM collections WHERE user_id = ? AND id = ?", (user_id, collection_id)
            )

    def remove_files(self, folder: Path) -> bool:
        try:
            for name in ("original", "full.txt", "full.part"):
                (folder / name).unlink(missing_ok=True)
            if folder.exists():
                folder.rmdir()
        except OSError:
            logger.warning("Private document cleanup will be retried")
            return False
        return True

    def cleanup(self, delete_vectors: Callable[[str, str], None]) -> None:
        with self.db.connect() as connection:
            rows = connection.execute("SELECT id, user_id, document_id FROM pending_cleanup").fetchall()
        for row in rows:
            owner, document = row["user_id"], row["document_id"]
            if not self.remove_files(self.directory(owner, document)):
                continue
            try:
                delete_vectors(owner, document)
            except Exception:
                logger.warning("Document vector cleanup will be retried")
                continue
            with self.db.connect() as connection:
                connection.execute(
                    "DELETE FROM pending_cleanup WHERE id = ? AND user_id = ?",
                    (row["id"], owner),
                )

    def recover(self) -> None:
        self.staging.mkdir(parents=True, exist_ok=True)
        for file in self.staging.glob("*.part"):
            file.unlink(missing_ok=True)
        with self.db.connect() as connection:
            connection.execute(
                """UPDATE documents SET status = 'uploaded', processed_units = 0, total_units = NULL
                   WHERE status = 'extracting'"""
            )
            connection.execute(
                """UPDATE jobs SET state = 'queued', started_at = NULL
                   WHERE kind IN ('index', 'search') AND state = 'running'"""
            )
            interrupted = "Answer generation was interrupted. Retry the question."
            connection.execute(
                """UPDATE jobs SET state = 'failed', error = ?, result_json = ?,
                                   finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE kind = 'ask' AND state = 'running'""",
                (interrupted, json.dumps([503, "ask_interrupted", interrupted])),
            )
            active = {
                (row["user_id"], row["id"])
                for row in connection.execute("SELECT id, user_id FROM documents")
            }
        if self.originals.exists():
            for owner_folder in self.originals.iterdir():
                if not owner_folder.is_dir() or owner_folder.is_symlink():
                    continue
                for folder in owner_folder.iterdir():
                    if not folder.is_dir() or folder.is_symlink():
                        continue
                    try:
                        expected = self.directory(owner_folder.name, folder.name)
                    except ValueError:
                        continue
                    if folder == expected and (owner_folder.name, folder.name) not in active:
                        self.remove_files(folder)
