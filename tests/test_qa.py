from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag.api import create_app

PDF = Path("examples/Fieldwork Handbook.pdf")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("test") / "test.db")) as client:
        yield client


def test_windows_and_vectors(client):
    encoder = client.app.state.pipeline.encoder
    page = " ".join(["hello"] * 410)
    windows = list(encoder.split(page))
    assert [len(w.split()) for w in windows] == [224, 224, 42]
    assert list(encoder.split("")) == []
    with pytest.raises(ValueError):
        list(encoder.split(page, size=10, overlap=10))
    vectors = encoder.embed(windows)
    assert vectors.shape == (3, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)


def test_pdf_to_answer(client):
    upload = {"file": (PDF.name, PDF.read_bytes(), "application/pdf")}
    doc = client.post("/api/documents", files=upload).json()
    assert doc["pages"] == 4
    assert client.post("/api/documents", files=upload).json() == doc
    assert client.get("/api/documents").json() == [doc]
    for question, page, phrase in [
        ("Which days do we work in the studio?", 1, "Tuesday and Thursday"),
        ("What is the daily meal allowance for travel?", 2, "$65"),
        ("How much can I spend on home office equipment?", 3, "$600"),
        ("How many paid vacation days do I get?", 4, "22"),
    ]:
        result = client.post(
            "/api/ask", json={"question": question, "document_id": doc["id"]}
        ).json()
        assert phrase in result["answer"]
        citation = result["citations"][0]
        assert citation["page"] == page
        assert citation["filename"] == PDF.name
        assert citation["quote"] in " ".join(citation["text"].split())
        assert result["passages"][0]["page"] == page
    unknown = client.post(
        "/api/ask", json={"question": "Does Fieldwork offer pet insurance?"}
    ).json()
    assert unknown["abstained"] and not unknown["citations"]
    assert client.delete("/api/documents/" + doc["id"]).status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.post("/api/ask", json={"question": "How many vacation days?"}).json()[
        "abstained"
    ]


def test_invalid_requests(client):
    assert (
        client.post("/api/documents", files={"file": ("bad.pdf", b"oops")}).status_code
        == 422
    )
    for body in [{"question": "   "}, {"question": "ok", "k": 11}]:
        assert client.post("/api/ask", json=body).status_code == 422
