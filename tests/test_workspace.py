from contextlib import closing

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from test_backend import ORIGIN, create_collection, signup_and_login
from test_retrieval import ready_documents


def test_passage_context_preserves_exact_owned_text(tmp_path, fake_embedder):
    settings = Settings(data_folder=tmp_path, public_origin=ORIGIN)
    text = "Policy café. " * 250
    with TestClient(create_app(settings), base_url=ORIGIN) as client:
        headers = signup_and_login(client, "reader")
        collection = create_collection(client, headers, "Policy")["id"]
        (document,) = ready_documents(client, collection, headers, ("policy.txt", text.encode("utf-8")))
        owner = client.get("/api/auth/me").json()["id"]
        chunk = client.app.state.extraction.indices.chunk_page(owner, document, 1, 1)[0]
        path = f"/api/chunks/{chunk['id']}"
        response = client.get(path)
        assert response.status_code == 200
        passage = response.json()
        first, last = passage["char_start"], passage["char_end"]
        assert passage["text"] == text[first:last]
        assert passage["before"] == text[max(0, first - 400):first]
        assert passage["after"] == text[last:last + 400]
        assert (passage["filename"], passage["line_start"], passage["line_end"]) == ("policy.txt", 1, 1)
        with closing(TestClient(client.app, base_url=ORIGIN)) as other:
            assert other.get(path).status_code == 401
            signup_and_login(other, "other")
            assert other.get(path).status_code == 404
            assert other.get(path).json() == other.get("/api/chunks/missing").json()
        assert client.delete(f"/api/documents/{document}", headers=headers).status_code == 204
        assert client.get(path).status_code == 404
