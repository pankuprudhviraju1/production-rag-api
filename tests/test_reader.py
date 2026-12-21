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
        ("What are the studio's core hours?", 1, "10 a.m. to 3 p.m. Pacific time"),
        ("What is the daily meal allowance for travel?", 2, "$65 per person"),
        ("How much can I spend on home office equipment?", 3, "$600"),
        ("How many paid vacation days do I get?", 4, "22 paid vacation days"),
    ],
)
def test_reader_cites_verbatim_sentence(reader, pages, question, page, expected):
    index, quote = reader.answer(question, pages)
    assert index == page - 1
    assert expected in quote and quote in pages[index]
    assert quote.endswith(".") and "HANDBOOK" not in quote
    assert quote[0].isupper()


def test_reader_abstains(reader, pages):
    question = "Does Fieldwork offer pet insurance?"
    assert reader.answer(question, pages) is None
    assert reader.answer(question, []) is None
    assert reader.answer(question, [""]) is None
