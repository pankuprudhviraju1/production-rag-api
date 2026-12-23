"""Vercel entrypoint. Only the public sample lives in the server's library."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.staticfiles import StaticFiles

from rag.api import create_app


class BrowserAssets(StaticFiles):
    """Serve the precompressed WebAssembly loaders as JavaScript on Vercel."""

    async def get_response(self, path, scope):
        if path.endswith(".wasm.js") and self.lookup_path(path + ".gz")[1]:
            response = await super().get_response(path + ".gz", scope)
            response.headers["Content-Type"] = "text/javascript"
            response.headers["Content-Encoding"] = "gzip"
            response.headers["Cache-Control"] = "public, max-age=86400"
            return response
        return await super().get_response(path, scope)


workspace = TemporaryDirectory(prefix="folio-")
app = create_app(Path(workspace.name) / "sample.sqlite3", seed=True, demo=True)
# Keep the browser workers on the same origin as their importing modules.
app.mount("/ocr", BrowserAssets(directory="web/dist/ocr"), name="ocr")
app.mount("/", StaticFiles(directory="web/dist", html=True), name="web")
