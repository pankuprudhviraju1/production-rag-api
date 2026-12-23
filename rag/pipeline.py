"""Index PDFs and recognized text, retrieve supporting passages and produce cited answers."""

import logging
import threading
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from rag import aadhaar, fields
from rag.bundle import Bundle, build_index
from rag.download import MODELS
from rag.encoder import Encoder
from rag.generation import Generator
from rag.ocr import OCRDocument, document_id
from rag.pdf import extract
from rag.reader import Reader
from rag.reranker import Reranker
from rag.search import Mode, SearchIndex
from rag.store import Library

UNKNOWN = "I don't know. I couldn't find enough evidence in the selected documents."
logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, database: Path):
        self.library = Library(database)
        self.encoder = Encoder(MODELS / "encoder")
        self.reader = Reader(MODELS / "reader")
        self.reranker = Reranker(MODELS / "reranker")
        self.generator = Generator()
        self._index = lru_cache(maxsize=4)(self._build_index)
        self._query = lru_cache(maxsize=256)(lambda q: self.encoder.embed([q])[0])
        self._lock = threading.Lock()
        self.revision = 0

    def _invalidate(self):
        # Caller holds the same lock as snapshot creation.
        self._index.cache_clear()
        self._query.cache_clear()
        self.revision += 1

    def index(self, filename: str, source: bytes | OCRDocument):
        key = document_id(source)
        existing = next(
            (doc for doc in self.library.documents() if doc["id"] == key), None
        )
        if existing:
            return existing
        pages = extract(source) if isinstance(source, bytes) else source.pages
        chunks = [
            (i, chunk)
            for i, page in enumerate(pages, 1)
            for chunk in self.encoder.split(page)
        ]
        if not chunks:
            raise ValueError("No indexable text found.")
        if len(chunks) > 600:
            raise ValueError("Too much text. Split the document into smaller files.")
        vectors = self.encoder.embed([text for _, text in chunks])
        with self._lock:
            if sum(d["chunks"] for d in self.library.documents()) + len(chunks) > 10000:
                raise ValueError("Library limit reached. Remove some documents first.")
            document = self.library.add(
                key,
                filename,
                len(pages),
                chunks,
                vectors,
                ocr_pages=source.ocr_pages if isinstance(source, OCRDocument) else (),
            )
            self._invalidate()
        return document

    def delete(self, key):
        with self._lock:
            removed = self.library.delete(key)
            if removed:
                self._invalidate()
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
        uploads: tuple[Bundle, ...] = (),
        include_sample: bool = True,
    ):
        index = self._selection(document_id, uploads, include_sample)
        if aadhaar.requested(question):
            return aadhaar.lookup(index.passages)
        return self._search(
            index,
            question,
            mode,
            k,
            keyword_weight,
            bool(uploads) or not include_sample,
        )

    def _selection(self, document_id, uploads, include_sample):
        if uploads or not include_sample:
            sample = self._index(None) if include_sample else None
            return build_index(uploads, sample, document_id)
        with self._lock:
            return self._index(document_id)

    def _search(self, index, question, mode, k, keyword_weight, temporary):
        # Demo uploads exist for one request and never enter shared caches.
        vector = (
            self.encoder.embed([question])[0] if temporary else self._query(question)
        )
        return index.search(question, vector, self.reranker, mode, k, keyword_weight)

    def _read(self, question, evidence, *, standalone=False):
        read = self.reader.standalone_detail if standalone else self.reader.answer
        result = read(question, [p["text"] for p in evidence]) if evidence else None
        if not result:
            return "", []
        i, quote = result
        answer = " ".join(quote.split())
        return answer, [{**evidence[i], "quote": answer}]

    def ask(
        self,
        question: str,
        document_id=None,
        k=5,
        mode: Mode = "rerank",
        keyword_weight=0.5,
        uploads: tuple[Bundle, ...] = (),
        include_sample: bool = True,
    ):
        start = perf_counter()
        index = self._selection(document_id, uploads, include_sample)
        check_number = aadhaar.requested(question)
        exact = (
            aadhaar.lookup(index.passages)
            if check_number
            else fields.lookup(question, index.passages)
        )
        hits = (
            exact
            if exact is not None
            else self._search(
                index,
                question,
                mode,
                k,
                keyword_weight,
                bool(uploads) or not include_sample,
            )
        )
        retrieved = perf_counter()
        evidence = [
            hit
            for hit in hits
            if (hit["score"] is not None and hit["score"] >= 0.24)
            or (hit["rerank"] is not None and hit["rerank"] > 0)
        ]
        usage = {
            "engine": "MiniLM SQuAD2",
            "cost_usd": 0,
            "prompt": None,
            "input_tokens": None,
            "output_tokens": None,
        }
        fallback = False
        if exact is not None:
            # Don't let a model guess when fields are masked or conflicting.
            usage["engine"] = "Aadhaar number lookup" if check_number else "Label match"
            mode = "field"
            answer = hits[0]["text"] if hits else ""
            citations = [{**hit, "quote": hit["text"]} for hit in hits]
        elif self.generator.url and evidence:
            try:
                answer, citations, usage = self.generator.generate(question, evidence)
            except Exception as exc:
                # Provider errors may contain keys, URLs or document text.
                logger.warning(
                    "Generation failed (%s), using local reader", type(exc).__name__
                )
                fallback = True
                usage["cost_usd"] = None
                answer, citations = self._read(question, evidence)
        else:
            answer, citations = self._read(question, evidence)
            # For short documents we can check the entire selected file.
            if (
                not citations
                and len(hits) == len(index.passages)
                and len({hit["document_id"] for hit in hits}) == 1
            ):
                answer, citations = self._read(question, hits, standalone=True)
        elapsed = perf_counter()
        return {
            "answer": answer or UNKNOWN,
            "abstained": not citations,
            "citations": citations,
            "passages": hits,
            "trace": {
                **usage,
                "fallback": fallback,
                "mode": mode,
                "retrieval_ms": round((retrieved - start) * 1000, 2),
                "answer_ms": round((elapsed - retrieved) * 1000, 2),
            },
        }
