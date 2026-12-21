from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from rag.pipeline import Pipeline
from rag.search import Mode


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=500)
    document_id: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    mode: Mode = "rerank"
    keyword_weight: float = Field(default=0.5, gt=0, lt=1)
    k: int = Field(default=5, ge=1, le=10)


def create_app(database=Path(".data/library.sqlite3")):
    @asynccontextmanager
    async def lifespan(app):
        app.state.pipeline = Pipeline(database)
        yield

    app = FastAPI(title="Hybrid document Q&A", version="2.0.0", lifespan=lifespan)

    @app.post("/api/documents", status_code=201)
    def upload(file: UploadFile):
        filename = Path((file.filename or "document.pdf").replace("\\", "/")).name
        try:
            return app.state.pipeline.index(filename, file.file.read())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/documents")
    def documents():
        return app.state.pipeline.library.documents()

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete(document_id: str):
        if not app.state.pipeline.delete(document_id):
            raise HTTPException(404, "Document not found.")

    @app.post("/api/search")
    def search(body: Question):
        return app.state.pipeline.retrieve(**body.model_dump())

    @app.post("/api/ask")
    def ask(body: Question):
        return app.state.pipeline.ask(**body.model_dump())

    return app


app = create_app()
