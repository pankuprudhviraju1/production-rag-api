"""End-to-end field extraction with synthetic cards, never a real upload."""

import io
import json

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag.api import create_app

# Stand-in values with valid check digits. A VID can contain an apparent match.
NUMBER = "2345 6789 0124"
OTHER = "2345 6789 0107"
VID = f"VID: 9999 {NUMBER}"


def upload(client, *fields):
    """Keep a blank cover to verify that citations use physical page numbers."""
    doc = PdfWriter()
    doc.add_blank_page(width=400, height=400)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for field in fields:
        page = doc.add_blank_page(width=400, height=400)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        lines = [
            "Aadhaar no. issued: 12/2099",
            "Name: Fictional Test Holder",
            "DOB: 01/01/2090",
            "Aadhaar is proof of identity.",
            field,
        ]
        contents = (
            "BT /F1 12 Tf 16 TL 20 360 Td "
            + " ".join(f"({line}) Tj T*" for line in lines)
            + " ET"
        )
        stream = DecodedStreamObject()
        stream.set_data(contents.encode("ascii"))
        page[NameObject("/Contents")] = stream
    pdf = io.BytesIO()
    doc.write(pdf)
    response = client.post(
        "/api/documents", files={"file": ("test-card.pdf", pdf.getvalue())}
    )
    assert response.status_code == 201
    return response.json()["bundle"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = tmp_path_factory.mktemp("id_questions") / "demo.db"
    with TestClient(create_app(db, seed=True, demo=True)) as client:
        yield client


@pytest.mark.parametrize(
    "question,endpoint",
    [
        ("what is her aadhar no", "/api/ask"),
        ("what is her aadhar number", "/api/ask/stream"),
    ],
)
def test_only_the_requested_number_and_its_page_are_returned(
    client, question, endpoint
):
    bundle = upload(client, NUMBER)
    body = {
        "question": question,
        "uploads": [bundle],
        "document_id": bundle["id"],
        "include_sample": False,
    }
    response = client.post(endpoint, json=body)
    assert response.status_code == 200
    for unrelated in ("12/2099", "Fictional Test Holder", "01/01/2090"):
        assert unrelated not in response.text
    if endpoint.endswith("/stream"):
        events = [block.splitlines() for block in response.text.strip().split("\n\n")]
        assert events[-1][0] == "event: done"
        assert (
            "".join(
                json.loads(data[6:])
                for event, data in events
                if event == "event: delta"
            )
            == NUMBER
        )
        result = json.loads(events[-1][1][6:])
    else:
        result = response.json()
    assert not result["abstained"] and result["answer"] == NUMBER
    (citation,) = result["citations"]
    assert citation["quote"] == NUMBER
    assert citation["filename"] == "test-card.pdf"
    assert citation["page"] == 2


@pytest.mark.parametrize("fields", [("XXXX XXXX 0124",), (VID,), (NUMBER, OTHER)])
def test_never_guess_a_missing_or_ambiguous_number(client, fields):
    bundle = upload(client, *fields)
    body = {"question": "What is the Aadhaar number?", "uploads": [bundle], "k": 1}
    result = client.post("/api/ask", json=body).json()
    assert result["abstained"] and not result["citations"]
    assert NUMBER not in result["answer"] and OTHER not in result["answer"]


def test_repeated_number_on_two_sides_and_document_scope(client):
    first = upload(client, NUMBER, NUMBER)
    second = upload(client, OTHER)
    body = {"uploads": [first, second], "question": "Aadhaar card no.?", "k": 1}
    assert client.post("/api/ask", json=body).json()["abstained"]
    for doc, value in [(first, NUMBER), (second, OTHER)]:
        body["document_id"] = doc["id"]
        answer = client.post("/api/ask", json=body).json()
        assert answer["answer"] == value
        assert answer["citations"][0]["document_id"] == doc["id"]
        assert answer["trace"]["mode"] == "field"
        assert client.post("/api/search", json=body).json()[0]["text"] == value


def test_labeled_number_and_invalid_checksum(client):
    question = "What is the Aadhaar card number?"
    for label, expected in [
        ("Aadhaar No: " + NUMBER, NUMBER),
        ("AADHAR: " + NUMBER.replace(" ", "-"), NUMBER.replace(" ", "-")),
        ("Aadhaar number: " + NUMBER.replace(" ", ""), NUMBER.replace(" ", "")),
        ("Aadhaar no: " + NUMBER[:-1] + "5", None),
        ("Virtual ID: " + NUMBER, None),
    ]:
        result = client.post(
            "/api/ask", json={"question": question, "uploads": [upload(client, label)]}
        ).json()
        if expected:
            assert result["answer"] == expected
        else:
            assert result["abstained"] and not result["passages"]


def test_generic_questions_do_not_trigger_number_lookup():
    from rag.aadhaar import requested

    for question in [
        "What date was her Aadhaar number issued?",
        "How many digits are in an Aadhaar number?",
        "What is the name as on the Aadhaar card?",
        "What are the last four digits of his Aadhaar number?",
        "What is a virtual ID on an Aadhaar card?",
        "What is her DOB?",
    ]:
        assert not requested(question)
