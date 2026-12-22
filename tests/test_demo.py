import io

from fastapi.testclient import TestClient
from pypdf import PdfReader, PdfWriter

from rag.api import SAMPLE, create_app


def test_demo_document_round_trip_and_isolation(tmp_path):
    doc = PdfWriter()
    doc.add_page(PdfReader(SAMPLE).pages[2])
    pdf = io.BytesIO()
    doc.write(pdf)
    demo = create_app(tmp_path / "demo.db", seed=True, demo=True)
    with TestClient(demo) as client:
        assert client.get("/api/config").json()["demo"]
        sample = client.get("/api/documents").json()
        key = sample[0]["id"]
        assert client.delete("/api/documents/" + key).status_code == 405
        upload = client.post(
            "/api/documents", files={"file": ("Equipment.pdf", pdf.getvalue())}
        ).json()
        assert upload["pages"] == 1 and len(upload["bundle"]["chunks"]) == 1
        assert client.get("/api/documents").json() == sample
        assert client.post("/api/sample").json() == sample[0]
        assert client.get("/openapi.json").status_code == 200
        body = {
            "question": "How much can I spend on home office equipment?",
            "document_id": upload["id"],
            "include_sample": False,
        }
        assert not client.post("/api/search", json=body).json()
        assert not client.post("/api/ask", json=body).json()["citations"]
        assert (
            client.post(
                "/api/ask", json=body | {"uploads": [upload["bundle"]] * 4}
            ).status_code
            == 422
        )

    # A different worker can answer with the index from that tab alone.
    with TestClient(create_app(tmp_path / "other.db", seed=True, demo=True)) as client:
        response = client.post("/api/ask", json=body | {"uploads": [upload["bundle"]]})
        assert response.status_code == 200
        result = response.json()
        assert "$600" in result["answer"]
        assert result["citations"][0]["filename"] == "Equipment.pdf"
        assert result["citations"][0]["page"] == 1
        assert not client.app.state.service.cache
        assert client.get("/api/documents").json() == sample
        assert not client.post("/api/search", json=body).json()
