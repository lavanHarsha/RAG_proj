import json
import logging
from collections.abc import Sequence
from sqlite3 import Row
from time import perf_counter
from uuid import uuid4

from ..indexing.embeddings import ModelInputTooLong, ModelUnavailable
from ..indexing.service import JobCancelled, check_job
from ..retrieval.jobs import cancel_retrieval_job, enqueue_retrieval, read_completed_job
from ..retrieval.scope import SearchScope
from ..retrieval.search import Retriever, SearchMode
from ..storage.documents import DocumentError
from ..verification.claims import atomic_claims, evidence_windows
from ..verification.nli import MODEL_REVISION, NliUnavailable
from ..verification.verify import ClaimVerifier
from .answer import ABSTENTION, SYSTEM_PROMPT, evidence_prompt, parse_citations
from .document_tasks import DocumentTask, DocumentTasks
from .ollama import GenerationError, OllamaGenerator

MAX_PASSAGES = 5
logger = logging.getLogger("uvicorn.error")


def elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 3)


class AskJobs:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        self.db = retriever.indices.db
        self.settings = retriever.indices.store.settings
        self.generator = OllamaGenerator(self.settings)
        self.verifier = ClaimVerifier(self.settings, retriever.reranker)
        self.document_tasks = DocumentTasks(retriever, self.generator, self.verifier)

    def submit(
        self, owner: str, collection: str, documents: Sequence[str] | None, question: str, mode: SearchMode,
    ) -> str:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            scope = SearchScope.freeze(connection, owner, collection, documents)
            return enqueue_retrieval(connection, scope, "ask", {"question": question, "mode": mode})

    def process(self, job: Row) -> None:
        scope = SearchScope(job["user_id"], job["collection_id"], tuple(json.loads(job["document_ids"])))
        request = json.loads(job["request_json"])
        try:
            if "task" in request:
                self.process_task(job, scope, request)
            else:
                question, mode = request["question"], request["mode"]
                draft = self.make_answer(job, scope, question, mode)
                self.save(job, scope, question, mode, draft)
            return
        except JobCancelled:
            return
        except ModelInputTooLong:
            failure = (422, "question_too_long", "The question exceeds the retrieval model token limit. Shorten it and retry.")
        except NliUnavailable as exc:
            failure = (503, "verification_model_unavailable", str(exc))
        except ModelUnavailable as exc:
            failure = (503, "retrieval_model_unavailable", str(exc))
        except GenerationError as exc:
            status = 504 if exc.code == "ollama_timeout" else 503
            failure = (status, exc.code, str(exc))
        except DocumentError as exc:
            failure = (exc.status, exc.code, str(exc))
        except Exception:
            logger.warning("An answer job failed")
            failure = (500, "ask_failed", "The question could not be answered. Retry the request.")
        with self.db.connect() as connection:
            connection.execute(
                """UPDATE jobs SET state = 'failed', error = ?, result_json = ?,
                                   finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE id = ? AND user_id = ? AND state = 'running'""",
                (failure[2], json.dumps(failure), job["job_id"], scope.owner),
            )

    def submit_task(self, owner: str, collection: str, documents: Sequence[str],
                    task: DocumentTask, aspects: Sequence[str]) -> str:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            scope = SearchScope.freeze(connection, owner, collection, documents)
            if set(documents) != set(scope.documents):
                raise DocumentError(409, "documents_not_ready", "Wait until the selected documents are ready.")
            return enqueue_retrieval(connection, scope, "ask", {"task": task, "documents": documents, "aspects": aspects})

    def process_task(self, job: Row, scope: SearchScope, request: dict) -> None:
        with self.db.connect() as connection:
            check_job(connection, job)
            rows = connection.execute(
                """SELECT id, filename, total_chunks, (SELECT max(char_end) FROM chunks WHERE document_id = documents.id
                           AND user_id = documents.user_id) AS indexed_end
                   FROM documents WHERE user_id = ? AND collection_id = ? AND status = 'ready'
                     AND id IN (SELECT value FROM json_each(?))""",
                (scope.owner, scope.collection, json.dumps(scope.documents)),
            ).fetchall()
        by_id = {row["id"]: row for row in rows}
        if set(by_id) != set(scope.documents):
            raise DocumentError(404, "not_found", "Document not found.")
        documents = [by_id[key] for key in request["documents"]]
        task = request["task"]
        if task == "summary":
            draft = self.document_tasks.summary(job, scope, documents[0])
            sentences = draft["sentences"]
        else:
            draft = self.document_tasks.compare(job, scope, documents, request["aspects"])
            sentences = [cell for row in draft["rows"] for cell in row["cells"] if cell]
        cited_ids = list(dict.fromkeys(key for sentence in sentences for key in sentence["chunk_ids"]))
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            check_job(connection, job)
            sources = scope.chunks(connection, cited_ids)
            if set(sources) != set(cited_ids):
                raise DocumentError(404, "not_found", "Answer evidence is no longer available.")
            draft["sources"] = [dict(sources[key]) for key in cited_ids]
            draft["verification_model"] = self.settings.nli_model
            answer_id = str(uuid4())
            details = {key: value for key, value in draft.items() if key != "answer"}
            connection.execute(
                """INSERT INTO answers (id, user_id, collection_id, document_ids, question, text, provider,
                                        retrieval_mode, task, comparison_json, response_json)
                   VALUES (?, ?, ?, ?, ?, ?, 'ollama', 'hybrid_rerank', ?, ?, ?)""",
                (answer_id, scope.owner, scope.collection, json.dumps(scope.documents),
                 "Summarise document" if task == "summary" else ", ".join(request["aspects"]), draft["answer"], task,
                 json.dumps(draft["rows"], ensure_ascii=False, allow_nan=False) if task == "comparison" else None,
                 json.dumps(details, ensure_ascii=False, allow_nan=False)),
            )
            connection.execute(
                """UPDATE jobs SET state = 'succeeded', answer_id = ?,
                                   finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE id = ? AND user_id = ? AND state = 'running'""",
                (answer_id, job["job_id"], scope.owner),
            )

    def make_answer(self, job: Row, scope: SearchScope, question: str, mode: SearchMode) -> dict:
        started = perf_counter()
        with self.db.connect() as connection:
            check_job(connection, job)
        hits = self.retriever.rank(scope, question, mode, min(MAX_PASSAGES, self.settings.top_k))
        with self.db.connect() as connection:
            check_job(connection, job)
            rows = scope.chunks(connection, [chunk_id for chunk_id, _ in hits])
        hits = [(chunk_id, score) for chunk_id, score in hits if chunk_id in rows]
        retrieval_ms = elapsed_ms(started)

        evidence_started = perf_counter()
        candidates = [rows[chunk_id] for chunk_id, _ in hits]
        if mode == "hybrid_rerank":
            relevance = [score for _, score in hits]
        elif candidates:
            relevance = self.retriever.reranker.score(question, [row["text"] for row in candidates])
        else:
            relevance = []
        passages = [row for row, score in zip(candidates, relevance, strict=True)
                    if score >= self.settings.ask_min_relevance]
        evidence_ms = elapsed_ms(evidence_started)

        generation_ms = 0.0
        model = None
        evidence_ids = [row["chunk_id"] for row in passages]
        sentences = []
        if passages:
            with self.db.connect() as connection:
                check_job(connection, job)
            generation_started = perf_counter()
            generated = self.generator.generate(SYSTEM_PROMPT, evidence_prompt(question, passages))
            generation_ms = elapsed_ms(generation_started)
            model = generated.model
            sentences = parse_citations(generated.text, set(evidence_ids))
            if len(sentences) == 1 and sentences[0].text.casefold().rstrip(".") == ABSTENTION.casefold().rstrip("."):
                sentences = []

        verification_started = perf_counter()
        claims = []
        if sentences:
            windows = evidence_windows(candidates)
            for claim in atomic_claims(sentences):
                with self.db.connect() as connection:
                    check_job(connection, job)
                claims.append(self.verifier.verify(claim, windows))

        return {
            "answer": " ".join(sentence.render() for sentence in sentences) if sentences else ABSTENTION,
            "sentences": [
                {"text": sentence.text, "chunk_ids": sentence.chunk_ids, "missing_citation": sentence.missing_citation}
                for sentence in sentences
            ],
            "evidence_chunk_ids": evidence_ids,
            "claims": claims,
            "verification_model": self.settings.nli_model if claims else None,
            "abstained": not sentences,
            "model": model,
            "timings": {
                "retrieval_ms": retrieval_ms,
                "evidence_ms": evidence_ms,
                "generation_ms": generation_ms,
                "verification_ms": elapsed_ms(verification_started) if claims else 0.0,
                "total_ms": elapsed_ms(started),
            },
        }

    def save(self, job: Row, scope: SearchScope, question: str, mode: SearchMode, draft: dict) -> None:
        with self.db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            check_job(connection, job)
            claims = draft["claims"]
            checked_ids = [item["chunk_id"] for claim in claims for item in claim["scores"]]
            evidence_ids = list(dict.fromkeys([*draft["evidence_chunk_ids"], *checked_ids]))
            rows = scope.chunks(connection, evidence_ids)
            if set(rows) != set(evidence_ids):
                raise DocumentError(404, "not_found", "Answer evidence is no longer available.")

            cited_ids = dict.fromkeys(chunk_id for sentence in draft["sentences"] for chunk_id in sentence["chunk_ids"])
            shown_ids = [item["chunk_id"] for claim in claims for item in claim["evidence"]]
            details = {key: value for key, value in draft.items() if key not in {"answer", "claims"}}
            details["sources"] = [dict(rows[chunk_id]) for chunk_id in dict.fromkeys([*cited_ids, *shown_ids])]
            details["claims"] = []
            claim_records = []
            for claim in claims:
                claim_id = str(uuid4())
                details["claims"].append({"id": claim_id, **{key: value for key, value in claim.items() if key != "scores"}})
                claim_records.append((claim_id, claim, json.dumps({
                    "model": self.settings.nli_model,
                    "revision": MODEL_REVISION,
                    "windows": claim["scores"],
                    "mixed_evidence": claim["mixed_evidence"],
                    "sources_disagree": claim["sources_disagree"],
                }, ensure_ascii=False, allow_nan=False)))
            answer_id = str(uuid4())
            connection.execute(
                """INSERT INTO answers (id, user_id, collection_id, document_ids, question,
                                        text, provider, retrieval_mode, response_json)
                   VALUES (?, ?, ?, ?, ?, ?, 'ollama', ?, ?)""",
                (answer_id, scope.owner, scope.collection, json.dumps(scope.documents), question,
                 draft["answer"], mode, json.dumps(details, ensure_ascii=False, allow_nan=False)),
            )
            connection.executemany(
                """INSERT INTO claims (id, user_id, answer_id, text, cited_chunk_ids, label, scores, evidence_sentence)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [(claim_id, scope.owner, answer_id, claim["text"], json.dumps(claim["cited_chunk_ids"]),
                  claim["label"], scores, claim["evidence_sentence"]) for claim_id, claim, scores in claim_records],
            )
            connection.execute(
                """UPDATE jobs SET state = 'succeeded', answer_id = ?,
                                   finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE id = ? AND user_id = ? AND state = 'running'""",
                (answer_id, job["job_id"], scope.owner),
            )

    def result(self, owner: str, job_id: str) -> dict | None:
        with self.db.connect() as connection:
            connection.execute("BEGIN")
            job = read_completed_job(connection, owner, job_id, "ask")
            if job is None:
                return None
            row = connection.execute(
                """SELECT id AS answer_id, text AS answer, provider, retrieval_mode AS mode, response_json
                   FROM answers WHERE id = ? AND user_id = ? AND collection_id = ?""",
                (job["answer_id"], owner, job["collection_id"]),
            ).fetchone()
            if row is None:
                raise DocumentError(404, "not_found", "Answer not found.")
            result = dict(row)
            result.update(json.loads(result.pop("response_json")))
            return result

    def cancel(self, owner: str, job_id: str) -> None:
        cancel_retrieval_job(self.db, owner, job_id, "ask")

    def task_result(self, owner: str, job_id: str) -> dict | None:
        with self.db.connect() as connection:
            task = connection.execute(
                """SELECT 1 FROM jobs WHERE id = ? AND user_id = ? AND kind = 'ask'
                   AND json_extract(request_json, '$.task') IN ('summary', 'comparison')""",
                (job_id, owner),
            ).fetchone()
        if not task:
            raise DocumentError(404, "not_found", "Answer not found.")
        return self.result(owner, job_id)
