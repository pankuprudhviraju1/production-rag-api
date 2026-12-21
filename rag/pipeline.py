"""Index text PDFs, retrieve related passages and quote grounded answers."""

import hashlib
import io
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader

from rag.download import MODELS
from rag.encoder import Encoder
from rag.reader import Reader
from rag.reranker import Reranker
from rag.search import Mode, SearchIndex
from rag.store import Library

UNKNOWN = "I don't know. I couldn't find enough evidence in the selected documents."


def extract(pdf: bytes) -> list[str]:
    try:
        if not pdf.startswith(b"%PDF-"):
            raise ValueError
        reader = PdfReader(io.BytesIO(pdf))
        if reader.is_encrypted:
            raise ValueError
        pages = [p.extract_text().strip() for p in reader.pages]
    except Exception as exc:
        raise ValueError("Upload a valid, unencrypted PDF.") from exc
    if not any(pages):
        raise ValueError("No selectable text found. Apply OCR to scanned PDFs first.")
    return pages


class Pipeline:
    def __init__(self, database: Path):
        self.library = Library(database)
        self.encoder = Encoder(MODELS / "encoder")
        self.reader = Reader(MODELS / "reader")
        self.reranker = Reranker(MODELS / "reranker")
        self._index = lru_cache(maxsize=4)(self._build_index)

    def index(self, filename: str, pdf: bytes):
        key = hashlib.sha256(pdf).hexdigest()
        existing = next(
            (doc for doc in self.library.documents() if doc["id"] == key), None
        )
        if existing:
            return existing
        pages = extract(pdf)
        chunks = [
            (i, chunk)
            for i, page in enumerate(pages, 1)
            for chunk in self.encoder.split(page)
        ]
        if not chunks:
            raise ValueError("No indexable text found.")
        vectors = self.encoder.embed([text for _, text in chunks])
        document = self.library.add(key, filename, len(pages), chunks, vectors)
        self._index.cache_clear()
        return document

    def delete(self, key):
        removed = self.library.delete(key)
        self._index.cache_clear()
        return removed

    def _build_index(self, document_id):
        return SearchIndex(*self.library.read(document_id))

    def retrieve(
        self,
        question: str,
        document_id=None,
        k=5,
        mode: Mode = "rerank",
        keyword_weight=0.5,
    ):
        return self._index(document_id).search(
            question,
            self.encoder.embed([question])[0],
            self.reranker,
            mode,
            k,
            keyword_weight,
        )

    def ask(
        self,
        question: str,
        document_id=None,
        k=5,
        mode: Mode = "rerank",
        keyword_weight=0.5,
    ):
        hits = self.retrieve(question, document_id, k, mode, keyword_weight)
        evidence = [
            hit
            for hit in hits
            if hit["score"] >= 0.24 or (hit["rerank"] is not None and hit["rerank"] > 0)
        ]
        result = (
            self.reader.answer(question, [p["text"] for p in evidence])
            if evidence
            else None
        )
        answer = UNKNOWN
        citations = []
        if result:
            i, quote = result
            answer = " ".join(quote.split())
            citations.append({**evidence[i], "quote": answer})
        return {
            "answer": answer,
            "abstained": not citations,
            "citations": citations,
            "passages": hits,
        }
