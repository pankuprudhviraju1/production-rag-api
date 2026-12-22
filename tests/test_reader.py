from pathlib import Path

import pytest
from pypdf import PdfReader

from rag.reader import Reader


@pytest.fixture(scope="module")
def reader():
    return Reader(Path(".models/reader"))


@pytest.fixture(scope="module")
def pages():
    pdf = PdfReader("examples/Fieldwork Handbook.pdf")
    return [page.extract_text() for page in pdf.pages]


@pytest.mark.parametrize(
    "question,page,expected",
    [
        ("Which days do we work in the studio?", 1, "Tuesday and Thursday"),
        (
            "What are the studio's core hours?",
            1,
            "10 a.m. to 3 p.m. Pacific time, Monday through Thursday",
        ),
        ("What is the daily meal allowance for travel?", 2, "$65 per person"),
        ("How much can I spend on home office equipment?", 3, "up to $600"),
        ("How many paid vacation days do I get?", 4, "22 paid vacation days"),
    ],
)
def test_reader_cites_only_the_verbatim_answer(reader, pages, question, page, expected):
    index, quote = reader.answer(question, pages)
    assert index == page - 1
    assert quote == expected
    assert quote in pages[index]


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Why did the program close?", "grants expired"),
        ("Where was the program started?", "Nairobi"),
        ("When did the commuter program begin?", "2024"),
        ("How many members did the program have?", "450 members"),
        ("Who started a program?", "Orchid Systems"),
    ],
)
def test_prose_focus(reader, question, expected):
    text = (
        "Orchid Systems started a commuter program in Nairobi in 2024 to reduce traffic. "
        "The program had 450 members. It was closed because grants expired."
    )
    assert reader.answer(question, [text]) == (0, expected)


def test_reader_abstains(reader, pages):
    question = "Does Fieldwork offer pet insurance?"
    assert reader.answer(question, pages) is None
    assert reader.answer(question, []) is None
    assert reader.answer(question, [""]) is None


def test_short_personal_questions_without_matching_labels(reader):
    profile = [
        "Fictional Applicant\nSam Ford\nSoftware Engineer\nContact: sam.ford@example.org\n2013 - 2015"
    ]
    assert reader.standalone_detail("What is his name?", profile) == (0, "Sam Ford")
    assert reader.standalone_detail("What is their job?", profile) == (
        0,
        "Software Engineer",
    )
    assert reader.standalone_detail("What is his employer?", profile) is None
    assert reader.standalone_detail("What is his age?", profile) is None


def test_standalone_values_require_agreement_and_a_complete_line(reader, monkeypatch):
    values = iter([(0, "Sam"), (0, "Sam Ford"), (0, "Fox Lee")])
    monkeypatch.setattr(reader, "answer", lambda *args, **kwargs: next(values))
    profile = ["Sam Ford\nFox Lee"]
    for _ in range(2):
        assert reader.standalone_detail("What is their name?", profile) is None
