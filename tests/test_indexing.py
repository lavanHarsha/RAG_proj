import json
import subprocess
import sys
from io import StringIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest
from fastapi.testclient import TestClient
from rank_bm25 import BM25Okapi

from backend.config import Settings, load_settings
from backend.indexing.bm25 import words
from backend.indexing.chunks import Segment, make_chunks
from backend.indexing.embeddings import QUERY_INSTRUCTION, BgeEmbedder, model_directory
from backend.indexing.service import JobCancelled
from backend.indexing.vectors import VectorIndex
from backend.main import create_app
from test_backend import ORIGIN, create_collection, signup_and_login
from test_ingestion import upload, wait_for_status


def test_chunks_keep_overlap_caps_and_page_ranges(test_tokenizer):
    page_one = "word " * 200 + "First."
    page_two = "word " * 600 + "Second."
    source = page_one + "\n" + page_two
    segments = [
        Segment("one", page_one, 0, 1, None, None, None),
        Segment("two", page_two, len(page_one) + 1, 2, None, None, None),
    ]
    chunks = list(make_chunks(StringIO(source), segments, test_tokenizer, 350, 50))
    assert len(chunks) >= 3
    first, second = chunks[:2]
    assert (first.page_start, first.page_end, first.segment_id, first.segment_end_id) == (1, 2, "one", "two")
    assert first.token_count == 350
    assert len(test_tokenizer.encode(source[second.char_start:first.char_end], add_special_tokens=False).ids) == 50
    for chunk in chunks:
        assert chunk.text == source[chunk.char_start:chunk.char_end]
        assert chunk.token_count == len(test_tokenizer.encode(chunk.text).ids) <= 512
    maximum = list(make_chunks(StringIO(source), segments, test_tokenizer, 512, 50))
    assert max(chunk.token_count for chunk in maximum) == 512


def test_chunks_prefer_paragraphs_then_sentences_and_keep_headings(test_tokenizer):
    heading = "Policy heading"
    p1 = "word " * 285 + "First."
    p2 = "word " * 281 + "Second. " + "word " * 450 + "Third."
    p3 = "Second heading"
    p4 = "After the new heading."
    parts = [heading, p1, p2, p3, p4]
    offsets = [sum(len(part) + 1 for part in parts[:index]) for index in range(len(parts))]
    source = "\n".join(parts)
    segments = [
        Segment(str(index), part, offset, None, heading if index < 3 else p3, index + 1, None)
        for index, (part, offset) in enumerate(zip(parts, offsets, strict=True))
    ]
    chunks = list(make_chunks(StringIO(source), segments, test_tokenizer, 350, 50))
    first, second = chunks[:2]
    assert first.text.endswith("First.")
    assert (first.heading, first.paragraph_no, first.paragraph_end) == (heading, 1, 2)
    assert second.text.endswith("Second.")
    assert chunks[-1].heading == p3
    assert chunks[-1].text == p3 + "\n" + p4
    assert chunks[-1].paragraph_no == 4
    assert all(chunk.page_start is None and chunk.line_start is None for chunk in chunks)
    assert all(chunk.text == source[chunk.char_start:chunk.char_end] for chunk in chunks)


def test_txt_chunks_narrow_the_source_lines(test_tokenizer):
    text = "Café one.\n" + "First second third word.\n" * 120
    segment = Segment("txt", text, 0, None, None, None, 42)
    chunks = list(make_chunks(StringIO(text), [segment], test_tokenizer, 350, 50))
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.line_start == 42 + text.count("\n", 0, chunk.char_start)
        assert chunk.line_end == 42 + text.count("\n", 0, chunk.char_end)
        assert text[chunk.char_start:chunk.char_end] == chunk.text


def test_real_bge_cpu_tokenizer_and_embeddings():
    directory = model_directory(load_settings())
    if not (directory / "onnx/model.onnx").is_file():
        pytest.skip("Run python -m backend.indexing.embeddings to verify the real BGE model.")
    model = BgeEmbedder(directory)
    text = "Café policy 📄. The relevant passage gives the deadline. " * 140
    segment = Segment("real", text, 0, None, None, None, 1)
    chunks = list(make_chunks(StringIO(text), [segment], model.tokenizer, 350, 50))
    assert len(chunks) > 2
    assert all(chunk.text == text[chunk.char_start:chunk.char_end] for chunk in chunks)
    assert all(chunk.token_count == len(model.tokenizer.encode(chunk.text).ids) <= 512 for chunk in chunks)
    first = model.embed_passages([chunks[0].text, chunks[1].text])
    query = model.embed_query("What is the deadline?")
    prefixed = model.embed_passages([QUERY_INSTRUCTION + "What is the deadline?"])[0]
    assert model.session.get_providers() == ["CPUExecutionProvider"]
    assert first.shape == (2, 384)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
    assert np.allclose(query, prefixed)


def test_indexes_persist_and_delete_with_their_document(tmp_path, fake_embedder):
    settings = Settings(data_folder=tmp_path, public_origin=ORIGIN)
    with TestClient(create_app(settings), base_url=ORIGIN) as first:
        headers = signup_and_login(first, "reader")
        owner = first.get("/api/auth/me").json()["id"]
        collection = create_collection(first, headers, "Policies")["id"]
        results = upload(
            first, collection, headers, ("deadline.txt", b"Deadline and procedure"),
            ("other.txt", b"Other procedure"),
        )["files"]
        target, keep = [result["document"]["id"] for result in results]
        assert wait_for_status(first, target)["status"] == "ready"
        assert wait_for_status(first, keep)["status"] == "ready"
        worker = first.app.state.extraction
        database = first.app.state.database
        cookies = first.cookies
        ids = {
            doc_id: worker.indices.chunk_page(owner, doc_id, 0, 32)[0]["id"]
            for doc_id in (target, keep)
        }
        with database.connect() as connection:
            rows = connection.execute(
                "SELECT id, text FROM chunks WHERE user_id = ? ORDER BY id", (owner,)
            ).fetchall()
        direct = BM25Okapi([words(row["text"]) for row in rows]).get_scores(["deadline", "procedure"])
        scores = dict(worker.indices.bm25.rank(owner, collection, "deadline procedure"))
        assert scores == pytest.approx({row["id"]: score for row, score in zip(rows, direct, strict=True)})
        assert worker.indices.bm25.rank("different-owner", collection, "deadline") == []
        assert worker.indices.vectors.collection.configuration["hnsw"]["space"] == "cosine"

    result = subprocess.run(
        [sys.executable, "-c",
         "import json, sys; from pathlib import Path; from backend.indexing.vectors import VectorIndex; "
         "index = VectorIndex(Path(sys.argv[1])); "
         "data = index.collection.get(ids=json.loads(sys.argv[2]), include=['embeddings']); "
         "print(json.dumps([data['ids'], data['embeddings'].tolist()]))",
         str(tmp_path / "chroma"), json.dumps(list(ids.values()))],
        capture_output=True, text=True, timeout=30, check=True,
    )
    persisted_ids, persisted_vectors = json.loads(result.stdout)
    assert set(persisted_ids) == set(ids.values())
    assert np.allclose(np.linalg.norm(persisted_vectors, axis=1), 1)

    with database.connect() as connection:
        connection.execute("DELETE FROM bm25_chunks")
    with TestClient(create_app(settings), base_url=ORIGIN, cookies=cookies) as restarted:
        worker = restarted.app.state.extraction
        assert restarted.get(f"/api/documents/{target}/status").json()["indexed_chunks"] == 1
        assert worker.indices.bm25.rank(owner, collection, "deadline")[0][0] == ids[target]
        assert restarted.delete(f"/api/documents/{target}", headers=headers).status_code == 204
        deadline = monotonic() + 5
        while worker.indices.vectors.contains([ids[target]]) and monotonic() < deadline:
            sleep(.03)
        assert not worker.indices.vectors.contains([ids[target]])
        assert worker.indices.vectors.contains([ids[keep]])
        assert worker.indices.bm25.rank(owner, collection, "deadline") == []
        with database.connect() as connection:
            assert connection.execute("SELECT 1 FROM chunks WHERE id = ?", (ids[target],)).fetchone() is None
            assert connection.execute("SELECT 1 FROM bm25_chunks WHERE chunk_id = ?", (ids[target],)).fetchone() is None
        assert restarted.delete(f"/api/collections/{collection}", headers=headers).status_code == 204
        deadline = monotonic() + 5
        while worker.indices.vectors.contains([ids[keep]]) and monotonic() < deadline:
            sleep(.03)
        assert not worker.indices.vectors.contains([ids[keep]])


def test_interrupted_batch_resumes_without_duplicate_vectors(tmp_path, fake_embedder, monkeypatch):
    settings = Settings(
        data_folder=tmp_path, public_origin=ORIGIN, embedding_batch_size=1,
        chunk_size=64, chunk_overlap=8,
    )
    interrupted = Event()
    original_upsert = VectorIndex.upsert
    calls = []

    def stop_after_write(index, rows, embeddings):
        calls.extend(row["id"] for row in rows)
        original_upsert(index, rows, embeddings)
        if len(calls) == 2:
            interrupted.set()
            raise JobCancelled

    monkeypatch.setattr(VectorIndex, "upsert", stop_after_write)
    with TestClient(create_app(settings), base_url=ORIGIN) as first:
        headers = signup_and_login(first, "reader")
        collection = create_collection(first, headers, "Queue")["id"]
        doc = upload(first, collection, headers, ("long.txt", b"word " * 230))["files"][0]["document"]["id"]
        assert interrupted.wait(10)
        status = first.get(f"/api/documents/{doc}/status").json()
        assert status["status"] == "indexing"
        assert status["indexed_chunks"] == 1
        assert status["total_chunks"] > 2
        cookies = first.cookies
    first_id, second_id = calls
    with TestClient(create_app(settings), base_url=ORIGIN, cookies=cookies) as resumed:
        status = wait_for_status(resumed, doc)
        assert status["status"] == "ready"
        assert status["indexed_chunks"] == status["total_chunks"]
        index = resumed.app.state.extraction.indices.vectors.collection
        assert index.count() == status["total_chunks"]
    assert calls.count(first_id) == 1
    assert calls.count(second_id) == 2


def test_failed_index_can_retry_from_its_checkpoint(tmp_path, fake_embedder, monkeypatch):
    settings = Settings(
        data_folder=tmp_path, public_origin=ORIGIN, embedding_batch_size=1,
        chunk_size=64, chunk_overlap=8,
    )
    embed = fake_embedder.embed_passages
    attempts = []

    def fail_second(model, passages):
        attempts.append(passages)
        if len(attempts) == 2:
            raise RuntimeError("Simulated model failure")
        return embed(model, passages)

    monkeypatch.setattr(fake_embedder, "embed_passages", fail_second)
    with TestClient(create_app(settings), base_url=ORIGIN) as client:
        headers = signup_and_login(client, "reader")
        collection = create_collection(client, headers, "Retry")["id"]
        result = upload(client, collection, headers, ("long.txt", b"word " * 230))["files"][0]
        doc = result["document"]["id"]
        failed = wait_for_status(client, doc)
        assert failed["status"] == "failed" and failed["can_retry"]
        assert failed["indexed_chunks"] == 1
        retry = client.post(f"/api/documents/{doc}/retry", headers=headers)
        assert retry.status_code == 202
        ready = wait_for_status(client, doc)
        assert ready["status"] == "ready" and not ready["can_retry"]
        assert len(attempts) == ready["total_chunks"] + 1
