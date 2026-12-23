import hashlib
import hmac
import json
import os
import re
from contextlib import asynccontextmanager, closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag.bundle import MAX_BUNDLE_BYTES, MAX_UPLOAD_BYTES, Bundle, prepare
from rag.ocr import MAX_OCR_BYTES, OCRDocument
from rag.pdf import MAX_BYTES, MAX_PAGE_CHARS, MAX_PAGES
from rag.pipeline import Pipeline
from rag.search import Mode
from rag.service import RateLimiter, Service

SAMPLE = Path("examples/Fieldwork Handbook.pdf")
REPORT = Path("evaluation/results.json")
OCR_PATH = "/api/documents/ocr"


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", frozen=True)
    question: str = Field(min_length=1, max_length=500)
    document_id: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    mode: Mode = "rerank"
    keyword_weight: float = Field(default=0.5, gt=0, lt=1)
    k: int = Field(default=5, ge=1, le=10)


class DemoQuestion(Question):
    uploads: tuple[Bundle, ...] = Field(default=(), max_length=3)
    include_sample: bool = True


class Feedback(BaseModel):
    id: str = Field(pattern="^[a-f0-9]{32}$")
    helpful: bool


def event(name, data):
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def create_app(database=Path(".data/library.sqlite3"), *, seed=False, demo=False):
    RequestBody = DemoQuestion if demo else Question
    file_limit = MAX_UPLOAD_BYTES if demo else MAX_BYTES

    @asynccontextmanager
    async def lifespan(app):
        new = not database.exists()
        pipeline = Pipeline(database)
        if demo:
            pipeline.generator.url = None
            pipeline.generator.model = None
        app.state.pipeline = pipeline
        app.state.service = Service(pipeline)
        if seed and new:
            pipeline.index(SAMPLE.name, SAMPLE.read_bytes())
        yield

    app = FastAPI(
        title="Folio · Production RAG API", version="3.0.0", lifespan=lifespan
    )
    hosts = os.getenv(
        "RAG_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1],testserver"
    ).split(",")
    if demo:
        hosts.append("*.vercel.app")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=[h.strip() for h in hosts] + ["127.0.0.1"]
    )
    limit = RateLimiter(int(os.getenv("RAG_RATE_LIMIT", "60")))
    key = os.getenv("RAG_API_KEY", "")
    sample_id = hashlib.sha256(SAMPLE.read_bytes()).hexdigest()

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.url.path != OCR_PATH:
            return await request_validation_exception_handler(request, exc)
        # FastAPI's default errors include the invalid input, which may be a
        # whole private page. Only return messages from our own validators.
        error = exc.errors()[0]
        detail = (
            f"Provide a filename, up to {MAX_PAGES} pages of {MAX_PAGE_CHARS:,} "
            "characters each and one-based OCR page numbers."
        )
        if error["type"] == "value_error" and error["loc"] in (
            ("body",),
            ("body", "pages"),
        ):
            detail = str(error["ctx"]["error"])
        return JSONResponse({"detail": detail}, 422)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/"):
            headers = request.headers
            origin = headers.get("origin")
            scheme = (
                "https"
                if demo and headers.get("host", "").endswith(".vercel.app")
                else request.scope["scheme"]
            )
            if origin and origin != f"{scheme}://{headers.get('host')}":
                return JSONResponse({"detail": "Cross-origin request blocked."}, 403)
            address = request.client.host if request.client else "unknown"
            if not limit.allow(address):
                return JSONResponse(
                    {"detail": "Too many requests. Try again in a minute."},
                    429,
                    headers={"Retry-After": "60"},
                )
            if key and not hmac.compare_digest(
                headers.get("x-api-key", "").encode(), key.encode()
            ):
                return JSONResponse({"detail": "Enter the workspace API key."}, 401)
            if request.method == "POST":
                length = headers.get("content-length", "")
                if not length.isdecimal() or len(length) > 10:
                    return JSONResponse({"detail": "Content-Length is required."}, 411)
                cap = 8192
                if path == "/api/documents":
                    cap = file_limit + 65536
                if path == OCR_PATH:
                    cap = MAX_OCR_BYTES
                if demo and path in ("/api/ask", "/api/ask/stream", "/api/search"):
                    cap += 3 * MAX_BUNDLE_BYTES
                if int(length) > cap:
                    return JSONResponse({"detail": "Request too large."}, 413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    def health():
        with closing(app.state.pipeline.library.connect()) as db:
            db.execute("SELECT 1 FROM documents LIMIT 1")
        return {"status": "ok", "version": "3.0.0"}

    @app.get("/api/config")
    async def config():
        model = app.state.pipeline.generator.model
        return {
            "sample_id": sample_id,
            "model": model,
            "key_required": bool(key),
            "demo": demo,
        }

    @app.post("/api/documents", status_code=201)
    async def upload(file: UploadFile):
        filename = Path((file.filename or "document.pdf").replace("\\", "/")).name
        filename = (
            "".join(ch for ch in filename if ch.isprintable())[:180] or "document.pdf"
        )
        pdf = await file.read(file_limit + 1)
        if len(pdf) > file_limit:
            raise HTTPException(
                413,
                f"The PDF exceeds the {file_limit // (1024 * 1024)} MiB upload limit.",
            )
        return await ingest(filename, pdf)

    @app.post(OCR_PATH, status_code=201)
    async def upload_ocr(body: OCRDocument):
        """Index browser-recognized text with original, one-based page numbers."""
        result = await ingest(body.filename, body)
        return {**result, "ocr_pages": body.ocr_pages}

    async def ingest(filename: str, source: bytes | OCRDocument):
        service = app.state.service
        if demo:
            bundle = await service.run(
                prepare, app.state.pipeline.encoder, filename, source, upload=True
            )
            return {
                "id": bundle.id,
                "pages": bundle.pages,
                "filename": bundle.filename,
                "chunks": len(bundle.chunks),
                "bundle": bundle,
            }
        result = await service.run(
            app.state.pipeline.index, filename, source, upload=True
        )
        service.cache.clear()
        return result

    @app.post("/api/sample", status_code=201)
    async def sample():
        if demo:
            return app.state.pipeline.library.documents()[0]
        service = app.state.service
        result = await service.run(
            app.state.pipeline.index, SAMPLE.name, SAMPLE.read_bytes(), upload=True
        )
        service.cache.clear()
        return result

    @app.get("/api/documents")
    def documents():
        return app.state.pipeline.library.documents()

    @app.delete("/api/documents/{document_id}", status_code=204)
    async def delete(document_id: str):
        if demo:
            raise HTTPException(405, "Demo documents are removed in the browser.")
        if not await app.state.service.run(app.state.pipeline.delete, document_id):
            raise HTTPException(404, "Document not found.")
        app.state.service.cache.clear()

    @app.post("/api/search")
    async def search(body: RequestBody):
        return await app.state.service.run(
            lambda: app.state.pipeline.retrieve(**dict(body))
        )

    @app.post("/api/ask")
    async def ask(body: RequestBody):
        return await app.state.service.ask(body)

    @app.post("/api/ask/stream")
    async def stream(body: RequestBody):
        async def generate():
            yield event("status", "Searching documents")
            try:
                result = await app.state.service.ask(body)
            except HTTPException as exc:
                yield event("error", {"detail": exc.detail, "status": exc.status_code})
                return
            # Check citations before showing any generated text.
            for token in re.findall(r"\S+\s*", result["answer"]):
                yield event("delta", token)
            yield event("done", result)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post("/api/feedback", status_code=204)
    async def feedback(body: Feedback):
        app.state.service.feedback(body.id, body.helpful)

    @app.get("/api/metrics")
    async def metrics():
        values = app.state.service.metrics()
        report = json.loads(REPORT.read_text()) if REPORT.exists() else None
        if report:
            report = {k: report[k] for k in ("queries", "passages", "modes", "qa")}
        return {**values, "evaluation": report}

    if not demo and Path("web/dist/index.html").exists():
        app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")
    return app


app = create_app(
    Path(os.getenv("RAG_DB", ".data/library.sqlite3")),
    seed=os.getenv("RAG_SEED_DEMO", "1") == "1",
)
