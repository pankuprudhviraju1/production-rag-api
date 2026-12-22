import hashlib
import hmac
import json
import os
import re
from contextlib import asynccontextmanager, closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag.pdf import MAX_BYTES
from rag.pipeline import Pipeline
from rag.search import Mode
from rag.service import RateLimiter, Service

SAMPLE = Path("examples/Fieldwork Handbook.pdf")
REPORT = Path("evaluation/results.json")


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", frozen=True)
    question: str = Field(min_length=1, max_length=500)
    document_id: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    mode: Mode = "rerank"
    keyword_weight: float = Field(default=0.5, gt=0, lt=1)
    k: int = Field(default=5, ge=1, le=10)


class Feedback(BaseModel):
    id: str = Field(pattern="^[a-f0-9]{32}$")
    helpful: bool


def event(name, data):
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def create_app(database=Path(".data/library.sqlite3"), *, seed=False):
    @asynccontextmanager
    async def lifespan(app):
        new = not database.exists()
        pipeline = Pipeline(database)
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
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=[h.strip() for h in hosts] + ["127.0.0.1"]
    )
    limit = RateLimiter(int(os.getenv("RAG_RATE_LIMIT", "60")))
    key = os.getenv("RAG_API_KEY", "")
    sample_id = hashlib.sha256(SAMPLE.read_bytes()).hexdigest()

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/"):
            headers = request.headers
            origin = headers.get("origin")
            if (
                origin
                and origin != f"{request.scope['scheme']}://{headers.get('host')}"
            ):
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
                cap = MAX_BYTES + 65536 if path == "/api/documents" else 8192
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
        return {"sample_id": sample_id, "model": model, "key_required": bool(key)}

    @app.post("/api/documents", status_code=201)
    async def upload(file: UploadFile):
        filename = Path((file.filename or "document.pdf").replace("\\", "/")).name
        filename = (
            "".join(ch for ch in filename if ch.isprintable())[:180] or "document.pdf"
        )
        pdf = await file.read(MAX_BYTES + 1)
        if len(pdf) > MAX_BYTES:
            raise HTTPException(413, "The PDF exceeds the 10 MiB upload limit.")
        service = app.state.service
        result = await service.run(app.state.pipeline.index, filename, pdf, upload=True)
        service.cache.clear()
        return result

    @app.post("/api/sample", status_code=201)
    async def sample():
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
        if not await app.state.service.run(app.state.pipeline.delete, document_id):
            raise HTTPException(404, "Document not found.")
        app.state.service.cache.clear()

    @app.post("/api/search")
    async def search(body: Question):
        return await app.state.service.run(
            lambda: app.state.pipeline.retrieve(**body.model_dump())
        )

    @app.post("/api/ask")
    async def ask(body: Question):
        return await app.state.service.ask(body)

    @app.post("/api/ask/stream")
    async def stream(body: Question):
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

    if Path("web/dist/index.html").exists():
        app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")
    return app


app = create_app(
    Path(os.getenv("RAG_DB", ".data/library.sqlite3")),
    seed=os.getenv("RAG_SEED_DEMO", "1") == "1",
)
