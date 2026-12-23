import heapq
import json
import math
import re
from collections.abc import Iterator, Sequence
from sqlite3 import Connection

from rank_bm25 import BM25Okapi

from ..storage.db import Database

WORDS = re.compile(r"[^\W_]+", re.UNICODE)
REBUILD_BATCH = 64
SCOPE = """
    FROM bm25_chunks AS lexical JOIN chunks
        ON chunks.id = lexical.chunk_id AND chunks.user_id = lexical.user_id
    JOIN documents ON documents.id = chunks.document_id AND documents.user_id = chunks.user_id
    WHERE chunks.user_id = ? AND chunks.collection_id = ? AND documents.status = 'ready'
"""


def words(text: str) -> list[str]:
    return WORDS.findall(text.casefold())


def save_bm25_batch(connection: Connection, rows: list[tuple[str, str, str]]) -> None:
    corpus = [words(text) for _, _, text in rows]
    if not rows:
        return
    if any(corpus):
        bm25 = BM25Okapi(corpus)
        lengths, frequencies = bm25.doc_len, bm25.doc_freqs
    else:
        lengths = [0] * len(rows)
        frequencies = [{} for _ in rows]
    connection.executemany(
        """INSERT INTO bm25_chunks (chunk_id, user_id, word_count, term_counts) VALUES (?, ?, ?, ?)
           ON CONFLICT (chunk_id) DO UPDATE SET word_count = excluded.word_count,
                                               term_counts = excluded.term_counts""",
        [(chunk_id, owner, length, json.dumps(counts, ensure_ascii=False, separators=(",", ":")))
         for (chunk_id, owner, _), length, counts in zip(rows, lengths, frequencies, strict=True)],
    )


class BM25Index:
    """Keep the corpus on disk and score bounded batches using statistics from the allowed documents."""

    def __init__(self, db: Database):
        self.db = db

    def rebuild(self) -> None:
        after = 0
        while True:
            with self.db.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                rows = connection.execute(
                    """SELECT rowid, id, user_id, text FROM chunks
                       WHERE rowid > ? ORDER BY rowid LIMIT ?""",
                    (after, REBUILD_BATCH),
                ).fetchall()
                if not rows:
                    return
                save_bm25_batch(connection, [(row["id"], row["user_id"], row["text"]) for row in rows])
                after = rows[-1]["rowid"]

    def rank(
        self, owner: str, collection: str, query: str, limit: int = 10,
        *, document_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        terms = words(query)
        if not terms or limit < 1 or (document_ids is not None and not document_ids):
            return []
        sql = SCOPE
        parameters = (owner, collection)
        if document_ids is not None:
            sql += " AND chunks.document_id IN (SELECT value FROM json_each(?))"
            parameters += (json.dumps(list(document_ids)),)
        with self.db.connect() as connection:
            connection.execute("BEGIN")
            count, average_length = connection.execute(
                "SELECT count(*), avg(lexical.word_count) " + sql, parameters,
            ).fetchone()
            if not count or not average_length:
                return []
            frequencies = connection.execute(
                """SELECT word.key, count(*) FROM (
                       SELECT lexical.term_counts """ + sql + """
                   ) AS selected JOIN json_each(selected.term_counts) AS word GROUP BY word.key""",
                parameters,
            )
            scorer = BM25Okapi([[""]])
            scorer.avgdl = average_length
            idf_sum = vocabulary_size = 0
            wanted = set(terms)
            for term, frequency in frequencies:
                idf = math.log(count - frequency + 0.5) - math.log(frequency + 0.5)
                idf_sum += idf
                vocabulary_size += 1
                if term in wanted:
                    scorer.idf[term] = idf
            if not vocabulary_size:
                return []
            floor = scorer.epsilon * idf_sum / vocabulary_size
            scorer.idf = {term: (floor if idf < 0 else idf) for term, idf in scorer.idf.items()}
            rows = connection.execute("SELECT lexical.* " + sql + " ORDER BY lexical.chunk_id", parameters)
            return heapq.nlargest(limit, self.batch_scores(rows, scorer, terms), key=lambda item: item[1])

    @staticmethod
    def batch_scores(rows, scorer: BM25Okapi, terms: list[str]) -> Iterator[tuple[str, float]]:
        while batch := rows.fetchmany(REBUILD_BATCH):
            scorer.doc_freqs = [json.loads(row["term_counts"]) for row in batch]
            scorer.doc_len = [row["word_count"] for row in batch]
            scorer.corpus_size = len(batch)
            for row, counts, score in zip(batch, scorer.doc_freqs, scorer.get_scores(terms), strict=True):
                if counts.keys() & terms:
                    yield row["chunk_id"], float(score)
