from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from sqlite3 import Row

import numpy as np


class VectorIndex:
    def __init__(self, directory: Path, *, hnsw_threads: int = 2):
        self.directory = directory
        self.hnsw_threads = hnsw_threads

    @cached_property
    def client(self):
        import chromadb
        from chromadb.config import Settings

        return chromadb.PersistentClient(
            path=str(self.directory), settings=Settings(anonymized_telemetry=False),
        )

    @cached_property
    def collection(self):
        return self.client.get_or_create_collection(
            "bge-small-en-v15-passages",
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine", "num_threads": self.hnsw_threads}},
        )

    def upsert(self, rows: list[Row], embeddings: np.ndarray) -> None:
        self.collection.upsert(
            ids=[row["id"] for row in rows],
            embeddings=embeddings,
            metadatas=[
                {key: row[key] for key in ("user_id", "collection_id", "document_id")}
                for row in rows
            ],
        )

    def contains(self, ids: list[str]) -> bool:
        return set(self.collection.get(ids=ids, include=[])["ids"]) == set(ids)

    def rank(
        self, owner: str, collection: str, document_ids: Sequence[str], embedding: np.ndarray, limit: int,
    ) -> list[tuple[str, float]]:
        if not document_ids:
            return []
        filters = {"$and": [
            {"user_id": owner}, {"collection_id": collection},
            {"document_id": {"$in": list(document_ids)}},
        ]}
        result = self.collection.query(
            query_embeddings=[embedding.tolist()], where=filters, n_results=limit,
            include=["distances"],
        )
        # Chroma reports cosine distance. Expose similarity so higher scores rank first.
        hits = [
            (chunk_id, 1.0 - float(distance))
            for chunk_id, distance in zip(result["ids"][0], result["distances"][0], strict=True)
        ]
        return sorted(hits, key=lambda hit: (-hit[1], hit[0]))

    def delete_document(self, owner: str, document: str) -> None:
        scope = {"$and": [{"user_id": owner}, {"document_id": document}]}
        while ids := self.collection.get(where=scope, limit=256, include=[])["ids"]:
            self.collection.delete(ids=ids, where=scope)
