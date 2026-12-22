"""Vercel entrypoint. Only the public sample lives in the server's library."""

from pathlib import Path
from tempfile import TemporaryDirectory

from rag.api import create_app

workspace = TemporaryDirectory(prefix="folio-")
app = create_app(Path(workspace.name) / "sample.sqlite3", seed=True, demo=True)
