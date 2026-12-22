"""Check answer scope end to end on synthetic PDFs in both deployment modes."""

import io
import json

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag.api import create_app

INVOICE = (
    "Invoice number: INV-XR-778",
    "Order number: PO-921",
    "Due date: 2030-04-06",
    "Amount due: $1,260.50",
    "Amount paid: $500.00",
)


def pdf_with_cover(lines):
    pdf = PdfWriter()
    pdf.add_blank_page(width=612, height=792)
    page = pdf.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    text = " ".join(f"({line}) Tj T*" for line in lines)
    stream.set_data(f"BT /F1 12 Tf 16 TL 20 740 Td {text} ET".encode("ascii"))
    page[NameObject("/Contents")] = stream
    output = io.BytesIO()
    pdf.write(output)
    return output.getvalue()


@pytest.fixture(scope="module", params=[False, True], ids=["local-json", "demo-stream"])
def deployment(request, tmp_path_factory):
    db = tmp_path_factory.mktemp("focused") / "library.db"
    demo = request.param
    with TestClient(create_app(db, seed=demo, demo=demo)) as client:
        yield client, demo


def ask(deployment, filename, lines, question):
    client, demo = deployment
    upload = client.post(
        "/api/documents",
        files={"file": (filename, pdf_with_cover(lines), "application/pdf")},
    )
    assert upload.status_code == 201
    doc = upload.json()
    body = {"question": question, "document_id": doc["id"]}
    if not demo:
        response = client.post("/api/ask", json=body)
        assert response.status_code == 200
        return response.json()

    body.update(uploads=[doc["bundle"]], include_sample=False)
    response = client.post("/api/ask/stream", json=body)
    assert response.status_code == 200
    events = [block.splitlines() for block in response.text.strip().split("\n\n")]
    assert events[-1][0] == "event: done"
    result = json.loads(events[-1][1].removeprefix("data: "))
    deltas = [
        json.loads(data.removeprefix("data: "))
        for event, data in events
        if event == "event: delta"
    ]
    assert "".join(deltas) == result["answer"]
    return result


@pytest.mark.parametrize(
    "filename,lines,question,expected",
    [
        (
            "badge.pdf",
            (
                "Conference Badge",
                "A. Jordan",
                "Speaker",
                "Room / Track: R12",
                "Valid until 05/2040",
            ),
            "What is her name?",
            "A. Jordan",
        ),
        (
            "badge.pdf",
            (
                "Conference Badge",
                "A. Jordan",
                "Speaker",
                "Room / Track: R12",
                "Valid until 05/2040",
            ),
            "What is the track?",
            "R12",
        ),
        ("invoice.pdf", INVOICE, "What is the invoice number?", "INV-XR-778"),
        ("invoice.pdf", INVOICE, "What is the amount due?", "$1,260.50"),
        (
            "archive.pdf",
            ("Shelf code: H-45", "Lantern code: MAP-93-R", "Drawer code: C-88"),
            "What is the lantern code?",
            "MAP-93-R",
        ),
        (
            "transcript.pdf",
            ("Term: Spring 2031", "Credit hours: 18", "Grade point average: 3.8"),
            "What are the credit hours?",
            "18",
        ),
        (
            "hours.pdf",
            ("The observatory opens at 8:30 AM and closes at 6:00 PM.",),
            "What time does the observatory open?",
            "8:30 AM",
        ),
        (
            "guide.pdf",
            ("The ferry takes 45 minutes and costs $12 per person.",),
            "How long does the ferry take?",
            "45 minutes",
        ),
    ],
)
def test_only_requested_fact(deployment, filename, lines, question, expected):
    result = ask(deployment, filename, lines, question)
    assert not result["abstained"]
    assert result["answer"] == expected
    (citation,) = result["citations"]
    assert citation["filename"] == filename
    assert citation["page"] == 2
    assert citation["quote"] == expected
    assert citation["quote"] in citation["text"]


def test_missing_field_does_not_return_a_nearby_value(deployment):
    result = ask(
        deployment, "invoice.pdf", INVOICE, "What is the invoice discount rate?"
    )
    assert result["abstained"]
    assert not result["citations"]
    for line in INVOICE:
        assert line.split(": ")[1] not in result["answer"]
