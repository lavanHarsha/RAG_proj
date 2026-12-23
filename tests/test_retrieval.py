from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from math import isfinite
from threading import Event

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, load_settings
from backend.indexing.vectors import VectorIndex
from backend.main import create_app
from backend.retrieval import search
from backend.retrieval.reranker import CrossEncoder, model_directory
from test_backend import ORIGIN, create_collection, signup_and_login
from test_ingestion import make_pdf, upload, wait_for_status

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


@pytest.fixture
def ranked_passages(monkeypatch):
    batches = []

    def score(_model, query, passages):
        batches.append((query, passages))
        return [float(index) for index in range(len(passages))]

    monkeypatch.setattr(search.CrossEncoder, "score", score)
    return batches


@pytest.fixture
def client(tmp_path, fake_embedder):
    settings = Settings(data_folder=tmp_path, public_origin=ORIGIN)
    with TestClient(create_app(settings), base_url=ORIGIN) as client:
        yield client


def ready_documents(client, collection, headers, *files):
    results = upload(client, collection, headers, *files)["files"]
    documents = [result["document"]["id"] for result in results]
    for document in documents:
        assert wait_for_status(client, document)["status"] == "ready"
    return documents


def test_rrf_matches_hand_worked_ranks():
    # A: dense 1 and BM25 3. B: dense 2 and BM25 1. C and D are present in one list each.
    scores = search.reciprocal_rank_fusion(["A", "B", "C"], ["B", "D", "A"])
    assert [document for document, _ in scores] == ["B", "A", "D", "C"]
    assert dict(scores) == pytest.approx({
        "A": 1 / 61 + 1 / 63,
        "B": 1 / 62 + 1 / 61,
        "C": 1 / 63,
        "D": 1 / 62,
    })
    assert [document for document, _ in search.reciprocal_rank_fusion(["B", "A"], ["A", "B"])] == ["A", "B"]
    assert search.reciprocal_rank_fusion([], []) == []


def test_all_modes_filter_before_ranking(client, ranked_passages):
    headers = signup_and_login(client, "reader")
    primary = create_collection(client, headers, "Primary")["id"]
    archive = create_collection(client, headers, "Archive")["id"]
    keep, omit = ready_documents(
        client, primary, headers,
        ("scope.txt", b"Policy deadline in the selected source."),
        ("omit.txt", b"Policy deadline in an unselected source."),
    )
    (archived,) = ready_documents(
        client, archive, headers, ("archive.txt", b"Policy deadline in a separate collection."),
    )
    with closing(TestClient(client.app, base_url=ORIGIN)) as other:
        other_headers = signup_and_login(other, "other")
        other_collection = create_collection(other, other_headers, "Private")["id"]
        (foreign,) = ready_documents(
            other, other_collection, other_headers, ("private.txt", b"Policy deadline in another account."),
        )

        for mode in MODES:
            payload = {"query": "Policy deadline", "mode": mode, "collection_id": primary}
            response = client.post("/api/search", json=payload, headers=headers)
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["mode"] == mode and result["top_k"] == 5
            assert result["time_ms"] >= 0
            assert {hit["document_id"] for hit in result["results"]} == {keep, omit}
            assert [hit["rank"] for hit in result["results"]] == [1, 2]
            assert all(isfinite(hit["score"]) for hit in result["results"])

            subset = client.post("/api/search", json={**payload, "document_ids": [keep], "top_k": 1}, headers=headers)
            assert subset.status_code == 200, subset.text
            (hit,) = subset.json()["results"]
            assert (hit["document_id"], hit["filename"], hit["line_start"], hit["line_end"]) == (
                keep, "scope.txt", 1, 1,
            )
            assert hit["text"] == "Policy deadline in the selected source."
            assert hit["chunk_id"] and hit["rank"] == 1
            if mode == "hybrid_rerank":
                assert ranked_passages[-1] == ("Policy deadline", [hit["text"]])

            empty = client.post("/api/search", json={**payload, "document_ids": []}, headers=headers)
            assert empty.json()["results"] == []
            missing = client.post("/api/search", json={**payload, "document_ids": ["missing"]}, headers=headers)
            for forbidden in (archived, foreign):
                mixed = client.post(
                    "/api/search", json={**payload, "document_ids": [keep, forbidden]}, headers=headers,
                )
                assert mixed.status_code == missing.status_code == 404
                assert mixed.json() == missing.json()

        payload = {"query": "deadline", "mode": "dense", "collection_id": other_collection}
        forbidden = client.post("/api/search", json=payload, headers=headers)
        missing = client.post("/api/search", json={**payload, "collection_id": "missing"}, headers=headers)
        assert forbidden.status_code == missing.status_code == 404
        assert forbidden.json() == missing.json()


def test_candidate_depth_reranking_and_pdf_source(client, ranked_passages):
    headers = signup_and_login(client, "reader")
    collection = create_collection(client, headers, "Candidate depth")["id"]
    text = b"Policy deadline. " * 2500
    (document, pdf) = ready_documents(
        client, collection, headers, ("long.txt", text), ("pages.pdf", make_pdf()),
    )
    payload = {"query": "Policy deadline", "collection_id": collection, "document_ids": [document], "top_k": 20}
    for mode in MODES:
        result = client.post("/api/search", json={**payload, "mode": mode}, headers=headers)
        assert result.status_code == 200, result.text
        hits = result.json()["results"]
        assert len(hits) == 20
        assert all(hit["document_id"] == document for hit in hits)
    assert len(ranked_passages[-1][1]) == 20
    assert hits[0]["score"] == 19 and hits[-1]["score"] == 0

    response = client.post(
        "/api/search", json={**payload, "query": "page two", "mode": "bm25", "document_ids": [pdf]},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    (hit,) = response.json()["results"]
    assert hit["filename"] == "pages.pdf"
    assert (hit["page_start"], hit["page_end"], hit["line_start"]) == (1, 2, None)


def test_stale_vector_id_cannot_reach_reranker(client, ranked_passages, monkeypatch):
    headers = signup_and_login(client, "reader")
    allowed = create_collection(client, headers, "Allowed")["id"]
    forbidden = create_collection(client, headers, "Forbidden")["id"]
    ready_documents(client, allowed, headers, ("allowed.txt", b"Policy deadline in scope."))
    (outside,) = ready_documents(client, forbidden, headers, ("forbidden.txt", b"Secret policy deadline."))
    user = client.get("/api/auth/me").json()["id"]
    indices = client.app.state.extraction.indices
    outside_chunk = indices.chunk_page(user, outside, 0, 1)[0]["id"]
    original = VectorIndex.rank

    def faulty_index(vectors, *args, **kwargs):
        return [(outside_chunk, 1.0), *original(vectors, *args, **kwargs)]

    monkeypatch.setattr(VectorIndex, "rank", faulty_index)
    response = client.post(
        "/api/search", json={"query": "Policy deadline", "collection_id": allowed, "mode": "hybrid_rerank"},
        headers=headers,
    )
    assert response.status_code == 200
    assert [hit["filename"] for hit in response.json()["results"]] == ["allowed.txt"]
    assert ranked_passages == [("Policy deadline", ["Policy deadline in scope."])]


def test_deletion_invalidates_a_running_search(client, monkeypatch):
    entered, release = Event(), Event()

    def hold_rerank(_model, _query, passages):
        entered.set()
        assert release.wait(10)
        return [1.0] * len(passages)

    monkeypatch.setattr(search.CrossEncoder, "score", hold_rerank)
    headers = signup_and_login(client, "reader")
    collection = create_collection(client, headers, "Active search")["id"]
    (document,) = ready_documents(client, collection, headers, ("delete.txt", b"Deadline for removal."))
    payload = {"query": "deadline", "collection_id": collection, "mode": "hybrid_rerank"}
    with closing(TestClient(client.app, base_url=ORIGIN, cookies=client.cookies)) as reader:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(reader.post, "/api/search", json=payload, headers=headers)
            try:
                assert entered.wait(8)
                assert client.delete(f"/api/documents/{document}", headers=headers).status_code == 204
            finally:
                release.set()
            assert pending.result(timeout=10).status_code == 404
    assert client.post("/api/search", json=payload, headers=headers).json()["results"] == []


def test_real_cross_encoder_prefers_the_relevant_passage():
    directory = model_directory(load_settings())
    if not (directory / "onnx/model.onnx").is_file():
        pytest.skip("Run python -m backend.retrieval.reranker to verify the real cross-encoder.")
    reranker = CrossEncoder(directory)
    relevant, unrelated = reranker.score(
        "How many people live in Berlin?",
        ["Berlin has a population of 3,520,031 registered inhabitants.",
         "New York City is famous for the Metropolitan Museum of Art."],
    )
    assert reranker.session.get_providers() == ["CPUExecutionProvider"]
    assert relevant > unrelated
