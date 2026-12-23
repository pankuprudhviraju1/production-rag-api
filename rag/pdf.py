"""Extract page text in a fresh, resource-limited Python process."""

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 100
MAX_CHARS = 400_000
MAX_PAGE_CHARS = 30_000
MAX_STREAM = 16 * 1024 * 1024
TIMEOUT = 10
_MEMORY = 384 * 1024 * 1024
_INVALID = "Upload a valid, unencrypted PDF."


def extract(pdf: bytes) -> list[str]:
    if len(pdf) > MAX_BYTES:
        raise ValueError("The PDF exceeds the 10 MiB upload limit.")
    if not pdf.startswith(b"%PDF-"):
        raise ValueError(_INVALID)
    try:
        # No model imports, app secrets, temp files, or parser diagnostics in the API.
        # Serverless packages can live outside of the interpreter's site-packages.
        packages = Path(importlib.util.find_spec("pypdf").origin).parent.parent
        result = subprocess.run(
            [sys.executable, "-I", "-B", __file__, str(packages)],
            input=pdf,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=TIMEOUT,
            env={},
            check=True,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("PDF extraction timed out. Try a smaller PDF.") from None
    except subprocess.CalledProcessError as exc:
        if exc.returncode < 0 or exc.returncode == 2:
            raise ValueError(
                "PDF is too complex. Try a smaller or simpler PDF."
            ) from None
        raise ValueError(_INVALID) from None
    payload = json.loads(result.stdout)
    if "error" in payload:
        raise ValueError(payload["error"])
    return payload["pages"]


def _limit_worker():
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform == "darwin":
        # macOS rejects RLIMIT_AS. Check peak resident bytes periodically instead.
        import atexit
        import os
        import signal

        def check_memory(*_):
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > _MEMORY:
                os._exit(2)

        signal.signal(signal.SIGALRM, check_memory)
        atexit.register(signal.setitimer, signal.ITIMER_REAL, 0)
        signal.setitimer(signal.ITIMER_REAL, 0.05, 0.05)
    else:
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY, _MEMORY))


def _parse(pdf: bytes) -> dict:
    from pypdf import PdfReader, overwrite_configuration

    overwrite_configuration(
        maximum_declared_stream_length=MAX_BYTES,
        array_based_stream_maximum_output_length=MAX_STREAM,
        zlib_maximum_output_length=MAX_STREAM,
        lzw_maximum_output_length=MAX_STREAM,
        run_length_maximum_output_length=MAX_STREAM,
        brotli_maximum_output_length=MAX_STREAM,
        ascii85_maximum_output_length=MAX_STREAM,
        jbig2dec_binary=None,
        image_maximum_buffer_size=MAX_STREAM,
        stream_decoding_work_maximum_length=2 * MAX_STREAM,
        page_tree_maximum_entries=4 * MAX_PAGES,
        page_tree_maximum_page_entries=100_000,
    )
    reader = PdfReader(io.BytesIO(pdf), xref_stream_maximum_entries=100_000)
    if reader.is_encrypted:
        return {"error": _INVALID}
    if len(reader.pages) > MAX_PAGES:
        return {"error": f"Upload a PDF with at most {MAX_PAGES} pages."}

    pages, total = [], 0
    for page in reader.pages:
        text = page.extract_text()
        total += len(text)
        if len(text) > MAX_PAGE_CHARS or total > MAX_CHARS:
            return {
                "error": f"Limit text to {MAX_PAGE_CHARS:,} characters per page and {MAX_CHARS:,} per PDF."
            }
        # Preserve empty pages so source references stay one-based and accurate.
        pages.append(text.replace("\x00", "").strip())
    if not any(pages):
        return {
            "error": "No selectable text found. Open the file in Folio for browser OCR."
        }
    return {"pages": pages}


if __name__ == "__main__":
    _limit_worker()
    sys.path.insert(0, sys.argv[1])
    print(json.dumps(_parse(sys.stdin.buffer.read(MAX_BYTES + 1))))
