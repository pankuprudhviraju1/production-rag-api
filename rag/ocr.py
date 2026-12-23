"""Bound and validate page text recognized by the browser before embedding it."""

import hashlib
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rag.pdf import MAX_CHARS, MAX_PAGE_CHARS, MAX_PAGES

# A character may occupy up to six bytes when JSON-escaped.
MAX_OCR_BYTES = 6 * MAX_CHARS + 8192
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif"}


class OCRDocument(BaseModel):
    """One string per physical page, including empty pages and native PDF text."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    filename: str = Field(min_length=1, max_length=180, pattern=r"^[^/\\\p{C}]+$")
    pages: tuple[Annotated[str, Field(max_length=MAX_PAGE_CHARS)], ...] = Field(
        min_length=1, max_length=MAX_PAGES
    )
    ocr_pages: tuple[Annotated[int, Field(strict=True, ge=1, le=MAX_PAGES)], ...] = (
        Field(
            min_length=1,
            max_length=MAX_PAGES,
            description="One-based numbers of the pages processed by OCR.",
        )
    )

    @field_validator("pages")
    @classmethod
    def clean_pages(cls, pages: tuple[str, ...]) -> tuple[str, ...]:
        if sum(map(len, pages)) > MAX_CHARS:
            raise ValueError(f"Limit recognized text to {MAX_CHARS:,} characters.")
        cleaned = tuple(page.replace("\x00", "").strip() for page in pages)
        if not any(cleaned):
            raise ValueError("OCR found no readable text. Try a clearer scan.")
        return cleaned

    @model_validator(mode="after")
    def check_source(self) -> Self:
        suffix = Path(self.filename).suffix.lower()
        if suffix in IMAGE_TYPES:
            if len(self.pages) != 1:
                raise ValueError("An image must have exactly one page.")
        elif suffix != ".pdf":
            raise ValueError("Use a PDF, JPEG, PNG, WebP, BMP or AVIF filename.")
        if len(set(self.ocr_pages)) != len(self.ocr_pages) or max(self.ocr_pages) > len(
            self.pages
        ):
            raise ValueError("List each OCR page once, starting from page 1.")
        return self


def document_id(source: bytes | OCRDocument) -> str:
    if isinstance(source, OCRDocument):
        # Bind the index to the filename and page boundaries. A client cannot
        # select the ID of another document or collide with the sample PDF.
        source = b"folio-ocr-v1\0" + source.model_dump_json().encode("utf-8")
    return hashlib.sha256(source).hexdigest()
