"""The query and source determine the field, independently of the filename."""

import pytest

from rag.fields import lookup, supports_span
from rag.store import Passage


def page(i, text):
    return Passage(i, "doc", "sample.pdf", i, text)


@pytest.mark.parametrize(
    "text,question,expected",
    [
        (
            "Depot key: G-030 | Carrier key: X-81",
            "Give me just the depot key.",
            "G-030",
        ),
        ("Fecha / Date: 12 May 2028", "What is the date?", "12 May 2028"),
        ("क्रमांक / Serial number: 147-A", "Serial number?", "147-A"),
        ("Date de naissance / DOB: 02/03/2092", "Date of birth?", "02/03/2092"),
        ("Capacity = 2.7 L; Weight = 725 g", "What is its capacity?", "2.7 L"),
        ("Invoice #: B/91.4\nDate: 2029-01-20", "Invoice no.?", "B/91.4"),
        ("Rotation angle:\n42 degrees\nAxis: Z", "Rotation angle", "42 degrees"),
        (
            "Name: Test Person DOB: 09/03/2090 Issue Date: 01/10/2099",
            "Her date of birth?",
            "09/03/2090",
        ),
        (
            "Contact: user@example.org | +1 202-555-0198",
            "Can you tell me their email address?",
            "user@example.org",
        ),
        (
            "Contact: user@example.org | +1 202-555-0198",
            "His phone number?",
            "+1 202-555-0198",
        ),
        (
            "Employee ID       101   Start Date     12 June 2029",
            "What is the employee ID?",
            "101",
        ),
        ("Launch window: 10:30 AM\tDestination: Orion", "Launch window?", "10:30 AM"),
        ("Fuel — 33.5%\nPressure — 1 atm", "Please show me the fuel", "33.5%"),
    ],
)
def test_label_match_is_minimal(text, question, expected):
    (hit,) = lookup(question, [page(1, "Cover"), page(2, text)])
    assert hit["text"] == expected
    assert hit["text"] in text
    assert (hit["page"], hit["filename"]) == (2, "sample.pdf")


@pytest.mark.parametrize(
    "text",
    [
        "Reference: XXXX 0123",
        "Reference: N/A",
        "Reference:",
        "Reference:\nSerial: 539",
        "Reference: 123\nReference: 456",
        "Billing reference: Q1\nDelivery reference: Q2",
    ],
)
def test_ambiguous_or_absent_value(text):
    assert lookup("What's the reference?", [page(1, text)]) == []


def test_disagreement_outside_top_k_cannot_be_hidden_by_duplicate_pages():
    sources = [page(i, "Circuit: Amber") for i in range(10)]
    assert lookup("Circuit?", sources)[0]["text"] == "Amber"
    assert lookup("Circuit?", [*sources, page(11, "Circuit: Green")]) == []


@pytest.mark.parametrize(
    "question,text,span",
    [
        (
            "What are the last four digits of her account?",
            "Account: 12345678",
            "12345678",
        ),
        ("What is the tracking number?", "Order number: Q23", "Q23"),
        ("What is the end date?", "Start date: 14 May 2024", "14 May 2024"),
        ("What is the discount rate?", "Paid: 45\nDue: 50", "45"),
        ("When is it due?", "Due: Friday\nFee: 15", "Friday\nFee: 15"),
        ("What is the post code?", "Name: Example Person Phone: 87212", "87212"),
    ],
)
def test_reject_unrelated_model_predictions(question, text, span):
    start = text.index(span)
    assert not supports_span(question, text, start, start + len(span))
