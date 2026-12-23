"""A tab keeps its own JSON index. Requests never add uploads to the sample library."""

import base64
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from rag.encoder import Encoder
from rag.ocr import OCRDocument, document_id
from rag.pdf import MAX_PAGES, extract
from rag.search import SearchIndex
from rag.store import Passage

MAX_UPLOAD_BYTES = 3 * 1024 * 1024
MAX_CHUNKS = 64
MAX_BUNDLE_BYTES = 700 * 1024
_DIMENSIONS = 384
_VECTOR_CHARS = _DIMENSIONS * 4 // 3 * 4  # float32 bytes encoded as Base64


def _decode(value: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value, validate=True), dtype="<f4")


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    page: int = Field(strict=True, ge=1, le=MAX_PAGES)
    text: str = Field(min_length=1, max_length=8192, pattern=r"\S")
    embedding: str = Field(min_length=_VECTOR_CHARS, max_length=_VECTOR_CHARS)

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, value: str) -> str:
        # The browser is untrusted. Require the same dimensions and unit length
        # as Encoder.embed so malformed vectors cannot distort cosine scores.
        vector = _decode(value)
        if vector.size != _DIMENSIONS or not np.isfinite(vector).all():
            raise ValueError("Invalid embedding.")
        if np.max(np.abs(vector)) > 1.001 or not np.isclose(
            np.linalg.norm(vector), 1, atol=0.001
        ):
            raise ValueError("Expected a normalized embedding.")
        return value


class Bundle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-f0-9]{64}$")
    filename: str = Field(min_length=1, max_length=180, pattern=r"^[^/\\\p{C}]+$")
    pages: int = Field(strict=True, ge=1, le=MAX_PAGES)
    chunks: tuple[Chunk, ...] = Field(min_length=1, max_length=MAX_CHUNKS)

    @model_validator(mode="after")
    def validate_document(self) -> Self:
        if any(chunk.page > self.pages for chunk in self.chunks):
            raise ValueError("Passage references an unknown page.")
        if len(self.model_dump_json().encode("utf-8")) > MAX_BUNDLE_BYTES:
            raise ValueError("Document index too large.")
        return self


def prepare(encoder: Encoder, filename: str, source: bytes | OCRDocument) -> Bundle:
    """Extract and embed just this upload without writing to a shared database."""
    if isinstance(source, bytes) and len(source) > MAX_UPLOAD_BYTES:
        raise ValueError("The demo accepts PDFs up to 3 MiB.")
    pages = extract(source) if isinstance(source, bytes) else source.pages
    chunks = []
    for number, page in enumerate(pages, 1):
        for text in encoder.split(page):
            if len(chunks) >= MAX_CHUNKS:
                raise ValueError(
                    "The demo supports 64 passages per file. Try a shorter file."
                )
            chunks.append((number, text))
    if not chunks:
        raise ValueError("No indexable text found.")
    vectors = encoder.embed([text for _, text in chunks])
    basename = Path(filename.replace("\\", "/")).name
    name = "".join(ch for ch in basename if ch.isprintable()).strip()[:180]
    try:
        return Bundle(
            id=document_id(source),
            filename=name or "document.pdf",
            pages=len(pages),
            chunks=tuple(
                Chunk(
                    page=number,
                    text=text,
                    embedding=base64.b64encode(vector.astype("<f4").tobytes()).decode(
                        "ascii"
                    ),
                )
                for (number, text), vector in zip(chunks, vectors, strict=True)
            ),
        )
    except ValidationError:
        raise ValueError(
            "This file could not be indexed. Try a smaller file."
        ) from None


def build_index(
    uploads: tuple[Bundle, ...], sample: SearchIndex | None, document_id: str | None
) -> SearchIndex:
    """Build a request-scoped index, retaining the sample's original passage IDs."""
    passages = []
    vectors = []
    if sample is not None:
        for passage, vector in zip(sample.passages, sample.matrix, strict=True):
            if document_id is None or passage.document_id == document_id:
                passages.append(passage)
                vectors.append(vector)
    seen = {p.document_id for p in passages}
    next_id = max((p.id for p in passages), default=0) + 1
    for doc in uploads:
        if doc.id in seen or (document_id is not None and doc.id != document_id):
            continue
        seen.add(doc.id)
        for chunk in doc.chunks:
            passages.append(
                Passage(next_id, doc.id, doc.filename, chunk.page, chunk.text)
            )
            vectors.append(_decode(chunk.embedding))
            next_id += 1
    matrix = np.asarray(vectors, dtype=np.float32).reshape(-1, _DIMENSIONS)
    return SearchIndex(passages, matrix)
