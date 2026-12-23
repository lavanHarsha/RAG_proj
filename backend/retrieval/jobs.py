import json
import logging
from collections.abc import Sequence
from sqlite3 import Connection, Row
from time import perf_counter
from uuid import uuid4

from ..indexing.embeddings import ModelInputTooLong, ModelUnavailable
from ..indexing.service import DocumentIndex, JobCancelled, check_job
from ..storage.db import Database
from ..storage.documents import DocumentError
from .scope import SearchScope
from .search import Retriever, SearchMode

logger = logging.getLogger("uvicorn.error")
USER_QUEUE_LIMIT = 4
SERVER_QUEUE_LIMIT = 32


def enqueue_retrieval(connection: Connection, scope: SearchScope, kind: str, request: dict) -> str:
    counts = connection.execute(
        """SELECT count(*), count(CASE WHEN user_id = ? THEN 1 END)
           FROM jobs WHERE kind IN ('search', 'ask') AND state = 'queued'""",
        (scope.owner,),
    ).fetchone()
    if counts[1] >= USER_QUEUE_LIMIT:
        raise DocumentError(429, f"{kind}_queue_full", "Your retrieval queue is full. Retry shortly.")
    if counts[0] >= SERVER_QUEUE_LIMIT:
        raise DocumentError(503, f"{kind}_queue_full", "The server retrieval queue is full. Retry shortly.")
    job_id = str(uuid4())
    connection.execute(
        """INSERT INTO jobs (id, user_id, kind, collection_id, document_ids, request_json)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (job_id, scope.owner, kind, scope.collection, json.dumps(scope.documents), json.dumps(request)),
    )
    return job_id


def read_completed_job(connection: Connection, owner: str, job_id: str, kind: str) -> Row | None:
    job = connection.execute(
        """SELECT state, collection_id, document_ids, result_json, answer_id FROM jobs
           WHERE id = ? AND user_id = ? AND kind = ?""",
        (job_id, owner, kind),
    ).fetchone()
    label = "Answer" if kind == "ask" else "Search result"
    if job is None:
        raise DocumentError(404, "not_found", f"{label} not found.")
    if job["state"] in {"queued", "running"}:
        return None
    if job["state"] == "cancelled":
        raise DocumentError(503, f"{kind}_cancelled", f"{label} was cancelled. Retry the request.")
    if job["state"] == "failed":
        raise DocumentError(*json.loads(job["result_json"]))
    return job


def cancel_retrieval_job(db: Database, owner: str, job_id: str, kind: str) -> None:
    with db.connect() as connection:
        connection.execute(
            """UPDATE jobs SET state = 'cancelled', finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
               WHERE id = ? AND user_id = ? AND kind = ? AND state IN ('queued', 'running')""",
            (job_id, owner, kind),
        )


class SearchJobs:
    def __init__(self, indices: DocumentIndex):
        self.db = indices.db
        self.retriever = Retriever(indices)

    def submit(
        self, owner: str, collection: str, documents: Sequence[str] | None,
        query: str, mode: SearchMode, top_k: int,
    ) -> str | None:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            scope = SearchScope.freeze(connection, owner, collection, documents)
            if not scope.documents:
                return None
            return enqueue_retrieval(connection, scope, "search", {"query": query, "mode": mode, "top_k": top_k})

    def process(self, job: Row) -> None:
        owner = job["user_id"]
        scope = SearchScope(owner, job["collection_id"], tuple(json.loads(job["document_ids"])))
        request = json.loads(job["request_json"])
        failure = None
        encoded_result = None
        try:
            with self.db.connect() as connection:
                check_job(connection, job)
            started = perf_counter()
            hits = self.retriever.rank(scope, request["query"], request["mode"], request["top_k"])
            encoded_result = json.dumps(
                {"hits": hits, "time_ms": round((perf_counter() - started) * 1000, 3)}, allow_nan=False,
            )
        except JobCancelled:
            return
        except ModelInputTooLong:
            failure = (422, "query_too_long", "The query exceeds the model token limit. Shorten it and retry.")
        except ModelUnavailable as exc:
            failure = (503, "search_model_unavailable", str(exc))
        except Exception:
            logger.warning("A search job failed")
            failure = (500, "search_failed", "Search failed. Retry the request.")
        with self.db.connect() as connection:
            connection.execute(
                """UPDATE jobs SET state = ?, error = ?, result_json = ?,
                                   finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE id = ? AND user_id = ? AND state = 'running'""",
                ("failed" if failure else "succeeded", failure[2] if failure else None,
                 json.dumps(failure) if failure else encoded_result, job["job_id"], owner),
            )

    def result(self, owner: str, job_id: str) -> dict | None:
        with self.db.connect() as connection:
            connection.execute("BEGIN")
            job = read_completed_job(connection, owner, job_id, "search")
            if job is None:
                return None
            result = json.loads(job["result_json"])
            scope = SearchScope(owner, job["collection_id"], tuple(json.loads(job["document_ids"])))
            rows = scope.chunks(connection, [chunk_id for chunk_id, _ in result["hits"]])
            available = [(chunk_id, score) for chunk_id, score in result["hits"] if chunk_id in rows]
            return {
                "time_ms": result["time_ms"],
                "results": [
                    {**dict(rows[chunk_id]), "score": score, "rank": rank}
                    for rank, (chunk_id, score) in enumerate(available, start=1)
                ],
            }

    def cancel(self, owner: str, job_id: str) -> None:
        cancel_retrieval_job(self.db, owner, job_id, "search")
