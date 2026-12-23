"""Vercel entrypoint. Only the public sample lives in the server's library."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.staticfiles import StaticFiles

from rag.api import create_app

workspace = TemporaryDirectory(prefix="folio-")
app = create_app(Path(workspace.name) / "sample.sqlite3", seed=True, demo=True)
# Keep the browser workers on the same origin as their importing modules.
app.mount("/ocr", StaticFiles(directory="web/dist/ocr"), name="ocr")
app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")
