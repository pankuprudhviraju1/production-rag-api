import io
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject

from rag import pdf

SAMPLE = Path("examples/Fieldwork Handbook.pdf")


def write(doc: PdfWriter) -> bytes:
    output = io.BytesIO()
    doc.write(output)
    return output.getvalue()


def text_pdf(size: int, count: int) -> bytes:
    doc = PdfWriter()
    sample = PdfReader(SAMPLE).pages[0]
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 10 Tf (" + b"x" * size + b") Tj ET")
    compressed = stream.flate_encode()
    for _ in range(count):
        page = doc.add_page(sample)
        page[NameObject("/Contents")] = compressed
    return write(doc)


def test_preserves_page_positions():
    doc = PdfWriter()
    doc.add_blank_page(width=100, height=100)
    doc.add_page(PdfReader(SAMPLE).pages[1])
    first, second = pdf.extract(write(doc))
    assert first == "" and "$65" in second


def test_bad_uploads():
    for payload in [b"", b"%PDF-broken"]:
        with pytest.raises(ValueError, match="valid, unencrypted"):
            pdf.extract(payload)
    with pytest.raises(ValueError, match="10 MiB"):
        pdf.extract(b"%PDF-" + b" " * pdf.MAX_BYTES)


def test_no_text_encrypted_and_too_many_pages():
    doc = PdfWriter()
    doc.add_blank_page(width=100, height=100)
    with pytest.raises(ValueError, match="OCR"):
        pdf.extract(write(doc))
    for _ in range(pdf.MAX_PAGES):
        doc.add_blank_page(width=100, height=100)
    with pytest.raises(ValueError, match="100 pages"):
        pdf.extract(write(doc))
    doc.encrypt("password")
    with pytest.raises(ValueError, match="unencrypted"):
        pdf.extract(write(doc))


@pytest.mark.parametrize("size,count", [(pdf.MAX_PAGE_CHARS + 1, 1), (21_000, 20)])
def test_limits_extracted_text(size, count):
    with pytest.raises(ValueError, match="characters"):
        pdf.extract(text_pdf(size, count))


def test_limits_decoded_stream(monkeypatch):
    # Exercise the same decoder budget with a small fixture in this process.
    from pypdf import apply_configuration
    from pypdf.errors import LimitReachedError

    with apply_configuration():
        monkeypatch.setattr(pdf, "MAX_STREAM", 2048)
        with pytest.raises(LimitReachedError):
            pdf._parse(text_pdf(3000, 1))


def test_worker_timeout(monkeypatch):
    monkeypatch.setattr(pdf, "TIMEOUT", 0)
    with pytest.raises(ValueError, match="timed out"):
        pdf.extract(SAMPLE.read_bytes())
