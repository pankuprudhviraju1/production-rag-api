"""Install pinned, checksum-verified ONNX models. No model code is executed."""

import hashlib
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from rag import encoder, reader, reranker

MODELS = Path(".models")
MANIFEST = {
    "encoder": encoder.MODEL,
    "reader": reader.MODEL,
    "reranker": reranker.MODEL,
}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, target: Path, digest: str):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and sha256(target) == digest:
        return
    print(f"Downloading {target}", flush=True)
    for attempt in range(3):
        with NamedTemporaryFile(dir=target.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                with httpx.stream(
                    "GET", url, follow_redirects=True, timeout=90
                ) as response:
                    response.raise_for_status()
                    for block in response.iter_bytes():
                        f.write(block)
                f.close()
                if sha256(tmp) != digest:
                    raise ValueError(f"Checksum mismatch for {target}")
                tmp.replace(target)
                return
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    for name, (repo, revision, file, weights, tokenizer) in MANIFEST.items():
        root = f"https://huggingface.co/{repo}/resolve/{revision}"
        fetch(f"{root}/tokenizer.json", MODELS / name / "tokenizer.json", tokenizer)
        fetch(f"{root}/{file}", MODELS / name / "model.onnx", weights)
    print("Models verified.")
