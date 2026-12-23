from contextlib import closing
from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.ingestion import worker
from backend.ingestion.extract import ExtractionBatch, SourceSegment
from backend.main import create_app
from test_backend import ORIGIN, create_collection, signup_and_login

pytestmark = pytest.mark.usefixtures("fake_embedder")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_folder=tmp_path, public_origin=ORIGIN)


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings), base_url=ORIGIN) as client:
        yield client


def make_pdf(mode: str = "text") -> bytes:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=612, height=720)
        if mode == "scan":
            image = pymupdf.Pixmap(pymupdf.csRGB, 10, 10, bytes([64, 128, 192] * 100), False)
            page.insert_image(pymupdf.Rect(40, 40, 560, 660), pixmap=image)
        else:
            page.insert_text((210, 40), "A full page heading across the gutter")
            for y, left, right in (
                (90, "Left first", "Right first"),
                (118, "Left second", "Right second"),
            ):
                page.insert_text((45, y), left)
                page.insert_text((345, y), right)
            next_page = pdf.new_page()
            next_page.insert_text((45, 75), "Page two")
        if mode == "encrypted":
            return pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="fixture", owner_pw="fixture-owner"
            )
        return pdf.tobytes()


def make_docx() -> bytes:
    doc = Document()
    doc.add_heading("Policy", level=1)
    doc.add_paragraph("Before the table — résumé 📄")
    table = doc.add_table(rows=1, cols=3)
    cell = table.cell(0, 0).merge(table.cell(0, 1))
    cell.text = "Merged once"
    cell.add_paragraph("Second cell paragraph")
    table.cell(0, 2).text = "Last cell"
    doc.add_heading("Exception", level=2)
    doc.add_paragraph("After the table\nSecond line")
    stream = BytesIO()
    doc.save(stream)
    return stream.getvalue()


def upload(client, collection, headers, *files):
    response = client.post(
        f"/api/collections/{collection}/documents",
        headers=headers,
        files=[("files", (name, content, "application/octet-stream")) for name, content in files],
    )
    assert response.status_code == 202, response.text
    return response.json()


def wait_for_status(client, document_id):
    deadline = monotonic() + 10
    while monotonic() < deadline:
        response = client.get(f"/api/documents/{document_id}/status")
        assert response.status_code == 200
        document = response.json()
        if document["status"] in {"ready", "failed"}:
            return document
        sleep(.03)
    pytest.fail("The extraction job did not finish.")


def offsets(client, owner, document_id):
    store = client.app.state.documents
    full_text = store.full_text_path(owner, document_id).read_text(encoding="utf-8")
    with store.db.connect() as connection:
        rows = connection.execute(
            "SELECT * FROM segments WHERE user_id = ? AND document_id = ? ORDER BY char_start",
            (owner, document_id),
        ).fetchall()
    assert rows
    for row in rows:
        assert full_text[row["char_start"]:row["char_end"]] == row["text"]
    return full_text, rows


def test_batch_offsets_and_source_locations(client):
    pdf = make_pdf()
    docx = make_docx()
    utf8 = ("Café 📄\r\n" + "Same text\r\n" * 130 + "\r\nLast line\r").encode("utf-8-sig")
    headers = signup_and_login(client, "reader")
    owner = client.get("/api/auth/me").json()["id"]
    collection = create_collection(client, headers, "All formats")["id"]
    batch = upload(
        client, collection, headers, ("Policy.pdf", pdf), ("Policy.docx", docx),
        ("Notes.txt", utf8), ("Legacy.txt", b"Line one\r\nSmart \x93quotes\x94."),
    )
    documents = [file["document"] for file in batch["files"]]
    for document in documents:
        assert wait_for_status(client, document["id"])["status"] == "ready"
    assert len(client.get(f"/api/collections/{collection}/documents").json()) == 4

    full, rows = offsets(client, owner, documents[0]["id"])
    assert [row["page"] for row in rows] == [1, 2]
    assert all(row["paragraph_no"] is None and row["line_start"] is None for row in rows)
    assert full.splitlines() == [
        "A full page heading across the gutter", "Left first", "Left second",
        "Right first", "Right second", "Page two",
    ]

    _, rows = offsets(client, owner, documents[1]["id"])
    assert [row["text"] for row in rows] == [
        "Policy", "Before the table — résumé 📄", "Merged once", "Second cell paragraph",
        "Last cell", "Exception", "After the table\nSecond line",
    ]
    assert [row["paragraph_no"] for row in rows] == list(range(1, 8))
    assert [row["heading"] for row in rows] == ["Policy"] * 5 + ["Exception"] * 2
    assert all(row["page"] is None for row in rows)

    full, rows = offsets(client, owner, documents[2]["id"])
    assert full == "Café 📄\n" + "Same text\n" * 130 + "\nLast line\n"
    assert [(row["line_start"], row["line_end"]) for row in rows] == [(1, 128), (129, 133)]
    full, rows = offsets(client, owner, documents[3]["id"])
    assert full == "Line one\nSmart “quotes”."
    assert (rows[0]["line_start"], rows[0]["line_end"]) == (1, 2)


def test_mixed_rejections_and_unextractable_pdfs(client):
    scan = make_pdf("scan")
    encrypted = make_pdf("encrypted")
    headers = signup_and_login(client, "reader")
    collection = create_collection(client, headers, "Failures")["id"]
    results = upload(
        client, collection, headers, ("scan.pdf", scan), ("encrypted.pdf", encrypted),
        ("renamed.pdf", b"Plain text is not a PDF."), ("binary.txt", b"\x00\x01"),
        ("valid.txt", b"Another file can still finish."),
    )["files"]
    assert wait_for_status(client, results[4]["document"]["id"])["status"] == "ready"
    for result, message in zip(results[:2], ("no selectable text", "encrypted"), strict=True):
        document = wait_for_status(client, result["document"]["id"])
        assert document["status"] == "failed" and message in document["error"]
    assert all(result["error"]["code"] == "unsupported_file" for result in results[2:4])


def test_size_file_count_and_document_limits(tmp_path):
    settings = Settings(
        data_folder=tmp_path, public_origin=ORIGIN, max_file_mb=1, max_files_per_upload=3,
        max_docs_per_collection=1, max_docs_per_user=2,
    )
    with TestClient(create_app(settings), base_url=ORIGIN) as client:
        headers = signup_and_login(client, "reader")
        collections = [create_collection(client, headers, label)["id"] for label in ("A", "B", "C")]
        first = upload(
            client, collections[0], headers, ("too-large.txt", b"x" * 1_000_001),
            ("accepted.txt", b"First"), ("quota.txt", b"Second"), ("excess.txt", b"Last"),
        )
        assert first["error"]["code"] == "too_many_files"
        assert first["files"][0]["error"]["code"] == "file_too_large"
        assert first["files"][1]["document"]["id"]
        assert first["files"][2]["error"]["code"] == "collection_document_limit"
        second = upload(client, collections[0], headers, ("same.txt", b"First"))["files"][0]
        assert second["duplicate"]
        assert second["document"]["id"] == first["files"][1]["document"]["id"]
        assert upload(client, collections[1], headers, ("same.txt", b"First"))["files"][0]["document"]
        assert upload(client, collections[2], headers, ("quota.txt", b"Third"))["files"][0]["error"]["code"] == "user_document_limit"
        usage = client.get("/api/usage").json()
        assert usage == {
            "max_file_mb": 1, "max_files_per_upload": 3, "max_docs_per_collection": 1,
            "max_docs_per_user": 2, "documents_used": 2,
        }


def test_private_documents_and_cleanup(client):
    headers = signup_and_login(client, "owner")
    owner = client.get("/api/auth/me").json()["id"]
    collection = create_collection(client, headers, "Private")["id"]
    result = upload(client, collection, headers, ("../hidden.txt", b"Personal text"))["files"][0]
    assert result["filename"] == "hidden.txt"
    document = result["document"]["id"]
    assert wait_for_status(client, document)["status"] == "ready"
    files = client.app.state.documents.directory(owner, document)
    assert (files / "original").read_bytes() == b"Personal text"

    with closing(TestClient(client.app, base_url=ORIGIN)) as other:
        other_headers = signup_and_login(other, "other")
        other_collection = create_collection(other, other_headers, "Other")["id"]
        distinct = upload(other, other_collection, other_headers, ("hidden.txt", b"Personal text"))["files"][0]
        assert not distinct["duplicate"]
        assert other.get(f"/api/collections/{collection}/documents").status_code == 404
        assert other.post(
            f"/api/collections/{collection}/documents", headers=other_headers,
            files={"files": ("not-allowed.txt", b"data")},
        ).status_code == 404
        for method in ("GET", "DELETE"):
            path = "/status" if method == "GET" else ""
            foreign = other.request(method, f"/api/documents/{document}{path}", headers=other_headers)
            missing = other.request(method, f"/api/documents/{uuid4()}{path}", headers=other_headers)
            assert foreign.status_code == missing.status_code == 404
            assert foreign.json() == missing.json()
        assert client.delete(f"/api/documents/{document}", headers=headers).status_code == 204
        assert client.get(f"/api/documents/{document}/status").status_code == 404
        assert wait_for_status(other, distinct["document"]["id"])["status"] == "ready"

    result = upload(client, collection, headers, ("again.txt", b"Personal text"))["files"][0]
    assert not result["duplicate"]
    replacement = result["document"]["id"]
    assert client.delete(f"/api/collections/{collection}", headers=headers).status_code == 204
    deadline = monotonic() + 5
    replacement_files = client.app.state.documents.directory(owner, replacement)
    while (files.exists() or replacement_files.exists()) and monotonic() < deadline:
        sleep(.03)
    assert not files.exists() and not replacement_files.exists()
    assert client.get(f"/api/documents/{replacement}/status").status_code == 404


def test_interrupted_job_recovers_on_restart(settings):
    with TestClient(create_app(settings), base_url=ORIGIN) as first:
        headers = signup_and_login(first, "reader")
        user_id = first.get("/api/auth/me").json()["id"]
        collection = create_collection(first, headers, "Restart")["id"]
        document = upload(first, collection, headers, ("resume.txt", b"One\r\nTwo"))["files"][0]["document"]["id"]
        assert wait_for_status(first, document)["status"] == "ready"
        cookies = first.cookies
        database = first.app.state.database
    with database.connect() as connection:
        connection.execute("UPDATE jobs SET state = 'running' WHERE user_id = ?", (user_id,))
        connection.execute("UPDATE documents SET status = 'extracting' WHERE id = ?", (document,))
    with TestClient(create_app(settings), base_url=ORIGIN, cookies=cookies) as restarted:
        assert wait_for_status(restarted, document)["status"] == "ready"
        full, rows = offsets(restarted, user_id, document)
        assert full == "One\nTwo"
        assert len(rows) == 1


def test_queued_file_waits_for_active_file_and_deletion_discards_late_output(client, monkeypatch):
    active = Event()
    release = Event()
    original = worker.extract_batches

    def pause_one_file(path, kind, encoding):
        if path.read_bytes() == b"First file":
            yield ExtractionBatch((SourceSegment("First", line_start=1, line_end=1),), 1, 2)
            active.set()
            if release.wait(5):
                yield ExtractionBatch((SourceSegment("Second", line_start=2, line_end=2),), 2, 2)
        else:
            yield from original(path, kind, encoding)

    monkeypatch.setattr(worker, "extract_batches", pause_one_file)
    headers = signup_and_login(client, "reader")
    user = client.get("/api/auth/me").json()["id"]
    collection = create_collection(client, headers, "Queue")["id"]
    try:
        results = upload(client, collection, headers, ("first.txt", b"First file"), ("second.txt", b"Next file"))["files"]
        first, second = [result["document"]["id"] for result in results]
        assert active.wait(5)
        processing = client.get(f"/api/documents/{first}/status").json()
        assert (processing["status"], processing["processed_units"], processing["total_units"]) == (
            "extracting", 1, 2,
        )
        assert client.get(f"/api/documents/{second}/status").json()["status"] == "uploaded"
        assert client.delete(f"/api/documents/{first}", headers=headers).status_code == 204
    finally:
        release.set()
    assert wait_for_status(client, second)["status"] == "ready"
    assert client.get(f"/api/documents/{first}/status").status_code == 404
    assert not client.app.state.documents.full_text_path(user, first).exists()
