from collections.abc import Sequence
from typing import Literal

from ..indexing.service import DocumentIndex
from .reranker import CrossEncoder, model_directory
from .scope import SearchScope

CANDIDATE_LIMIT = 20
RRF_CONSTANT = 60
SearchMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
Ranked = list[tuple[str, float]]


def reciprocal_rank_fusion(*rankings: Sequence[str]) -> Ranked:
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen = set()
        # Each list starts at rank 1. Only lists containing a chunk contribute to its score.
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_CONSTANT + rank)
    # Stable tie-breaking keeps repeated runs comparable when contributions are equal.
    return sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))


class Retriever:
    def __init__(self, indices: DocumentIndex):
        self.indices = indices
        self.reranker = CrossEncoder(model_directory(indices.store.settings))

    def rank(self, scope: SearchScope, query: str, mode: SearchMode, top_k: int) -> Ranked:
        if not scope.documents:
            return []
        methods = {
            "dense": self.dense,
            "bm25": self.bm25,
            "hybrid": self.hybrid,
            "hybrid_rerank": self.hybrid_rerank,
        }
        return methods[mode](scope, query)[:top_k]

    def dense(self, scope: SearchScope, query: str) -> Ranked:
        embedding = self.indices.embedder.embed_query(query)
        candidates = self.indices.vectors.rank(scope.owner, scope.collection, scope.documents, embedding, CANDIDATE_LIMIT)
        return self.validate(scope, candidates)

    def bm25(self, scope: SearchScope, query: str) -> Ranked:
        candidates = self.indices.bm25.rank(
            scope.owner, scope.collection, query, CANDIDATE_LIMIT, document_ids=scope.documents,
        )
        return self.validate(scope, candidates)

    def hybrid(self, scope: SearchScope, query: str) -> Ranked:
        dense = [chunk_id for chunk_id, _ in self.dense(scope, query)]
        keyword = [chunk_id for chunk_id, _ in self.bm25(scope, query)]
        return reciprocal_rank_fusion(dense, keyword)

    def hybrid_rerank(self, scope: SearchScope, query: str) -> Ranked:
        fused = self.hybrid(scope, query)[:CANDIDATE_LIMIT]
        with self.indices.db.connect() as connection:
            rows = scope.chunks(connection, [chunk_id for chunk_id, _ in fused])
        candidate_ids = [chunk_id for chunk_id, _ in fused if chunk_id in rows]
        if not candidate_ids:
            return []
        scores = self.reranker.score(query, [rows[chunk_id]["text"] for chunk_id in candidate_ids])
        # Keep the fused order when the cross-encoder assigns identical logits.
        return sorted(zip(candidate_ids, scores, strict=True), key=lambda hit: -hit[1])

    def validate(self, scope: SearchScope, candidates: Ranked) -> Ranked:
        with self.indices.db.connect() as connection:
            rows = scope.chunks(connection, [chunk_id for chunk_id, _ in candidates])
        return [hit for hit in candidates if hit[0] in rows]
