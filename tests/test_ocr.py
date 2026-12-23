"""Synthetic recognized text through the same citation APIs as native PDFs."""

import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.ocr import MAX_OCR_BYTES, OCRDocument, document_id
from rag.pdf import MAX_CHARS, MAX_PAGE_CHARS, MAX_PAGES
from rag.store import Library

IMAGE = {
    "filename": "receipt.PNG",
    "pages": ["Receipt number: R-052\nAmount due: $87.25\nChange: $2.75"],
    "ocr_pages": [1],
}
MIXED = {
    "filename": "archive.pdf",
    "pages": ["Hall code: A-15", "", "Shelf code: C-36\nBin code: R-92"],
    "ocr_pages": [2, 3],
}


@pytest.mark.parametrize("demo", [False, True], ids=["persistent", "demo"])
def test_ocr_answers_and_physical_pages(tmp_path, demo):
    with TestClient(create_app(tmp_path / "db", seed=True, demo=demo)) as client:
        original = client.get("/api/documents").json()
        for doc, queries in [
            (IMAGE, [("What is the amount due?", "$87.25", 1)]),
            (
                MIXED,
                [("What is the hall code?", "A-15", 1), ("Shelf code?", "C-36", 3)],
            ),
        ]:
            upload = client.post("/api/documents/ocr", json=doc)
            assert upload.status_code == 201
            data = upload.json()
            assert data["filename"] == doc["filename"]
            assert data["ocr_pages"] == doc["ocr_pages"]
            assert data["pages"] == len(doc["pages"])
            assert data["id"] != original[0]["id"]
            assert client.post("/api/documents/ocr", json=doc).json() == data
            body = {"document_id": data["id"]}
            if demo:
                assert client.get("/api/documents").json() == original
                assert not client.post(
                    "/api/search", json=body | {"question": queries[0][0]}
                ).json()
                body.update(uploads=[data["bundle"]], include_sample=False)
            else:
                assert "bundle" not in data
                assert data["id"] in {
                    d["id"] for d in client.get("/api/documents").json()
                }

            for question, expected, page in queries:
                query = body | {"question": question}
                answer = client.post("/api/ask", json=query).json()
                assert answer["answer"] == expected
                (citation,) = answer["citations"]
                assert citation["document_id"] == data["id"]
                assert citation["filename"] == doc["filename"]
                assert citation["page"] == page
                assert citation["quote"] == expected
                assert expected in doc["pages"][page - 1]
                events = (
                    client.post("/api/ask/stream", json=query)
                    .text.strip()
                    .split("\n\n")
                )
                assert events[-1].startswith("event: done\ndata: ")
                result = json.loads(events[-1].split("data: ", 1)[1])
                assert result["answer"] == expected
                assert result["citations"] == [citation]
            if demo:
                assert not client.app.state.service.cache
            else:
                assert client.delete("/api/documents/" + data["id"]).status_code == 204
                assert client.get("/api/documents").json() == original


def test_ocr_identity_includes_source_and_page_boundaries():
    def key(filename, pages):
        return document_id(OCRDocument(filename=filename, pages=pages, ocr_pages=[1]))

    first = key("a.pdf", ["abc", "def"])
    assert first != key("a.pdf", ["abcd", "ef"])
    assert first != key("b.pdf", ["abc", "def"])
    assert first != document_id(b"abcdef")


@pytest.mark.parametrize(
    "patch",
    [
        {"filename": "bad.exe"},
        {"filename": "../scan.pdf"},
        {"filename": "nested\\scan.png"},
        {"filename": "scan\u202e.png"},
        {"filename": "A" * 180 + ".pdf"},
        {"filename": "photo.jpg", "pages": ["1", "2"]},
        {"pages": []},
        {"pages": [" ", "\x00"]},
        {"pages": ["a"] * (MAX_PAGES + 1)},
        {"pages": ["a" * (MAX_PAGE_CHARS + 1)]},
        {"pages": ["a" * MAX_PAGE_CHARS] * (MAX_CHARS // MAX_PAGE_CHARS + 1)},
        {"pages": [3]},
        {"ocr_pages": []},
        {"ocr_pages": [1, 1]},
        {"ocr_pages": [0]},
        {"ocr_pages": [2]},
        {"ocr_pages": [True]},
        {"ocr_pages": ["1"]},
        {"id": "a" * 64},
    ],
)
def test_ocr_validation_avoids_echoing_text(patch):
    client = TestClient(create_app())
    payload = {"filename": "scan.pdf", "pages": ["Private OCR text"], "ocr_pages": [1]}
    response = client.post("/api/documents/ocr", json=payload | patch)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert "Private OCR text" not in response.text
    assert len(response.content) < 500


def test_ocr_checks_size_and_malformed_json_before_ingest():
    client = TestClient(create_app())
    for content, status in [
        (b"z" * (MAX_OCR_BYTES + 1), 413),
        (b'{"pages":["Secret text"', 422),
    ]:
        response = client.post(
            "/api/documents/ocr",
            content=content,
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == status
        assert "Secret text" not in response.text


def test_ocr_rejects_overlong_demo_before_embedding(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path / "db", demo=True)) as client:

        def unexpected(*args):
            pytest.fail("Over-limit input must be rejected before embedding")

        monkeypatch.setattr(client.app.state.pipeline.encoder, "embed", unexpected)
        too_long = {"filename": "scan.pdf", "ocr_pages": [1], "pages": ["Fact"] * 65}
        response = client.post("/api/documents/ocr", json=too_long)
        assert response.status_code == 422
        assert "64 passages" in response.json()["detail"]


def test_ocr_metadata_survives_reopening_and_cascades(tmp_path):
    path = tmp_path / "library.db"
    with TestClient(create_app(path, seed=True)) as client:
        (sample,) = client.get("/api/documents").json()
        assert set(sample) == {"id", "filename", "pages", "chunks"}
        doc = client.post("/api/documents/ocr", json=MIXED).json()
        assert doc["ocr_pages"] == [2, 3]

    with TestClient(create_app(path)) as reopened:
        assert reopened.get("/api/documents").json() == [sample, doc]
        assert reopened.post("/api/documents/ocr", json=MIXED).json() == doc
        query = {"document_id": doc["id"], "question": "Shelf code?"}
        result = reopened.post("/api/ask", json=query).json()
        assert result["answer"] == "C-36" and result["citations"][0]["page"] == 3
        assert reopened.delete("/api/documents/" + doc["id"]).status_code == 204
        assert reopened.get("/api/documents").json() == [sample]
        with closing(reopened.app.state.pipeline.library.connect()) as db:
            assert db.execute("SELECT * FROM document_ocr").fetchall() == []


def test_failed_embedding_insert_rolls_back_ocr_metadata(tmp_path):
    library = Library(tmp_path / "library.db")
    with pytest.raises(ValueError):
        library.add("a", "scan.png", 1, [(1, "Missing vector")], [], ocr_pages=(1,))
    assert library.documents() == []
    with closing(library.connect()) as db:
        assert db.execute("SELECT * FROM document_ocr").fetchall() == []


def test_existing_library_without_ocr_table_keeps_native_documents(tmp_path):
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE documents(id TEXT PRIMARY KEY, filename TEXT, pages INTEGER, chunks INTEGER)"
        )
        db.execute("INSERT INTO documents VALUES ('old', 'native.pdf', 4, 8)")
    assert Library(path).documents() == [
        {"id": "old", "filename": "native.pdf", "pages": 4, "chunks": 8}
    ]
