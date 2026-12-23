"""Load the same verified ONNX weights from disk or the compressed demo bundle."""

import gzip
from pathlib import Path

import onnxruntime as ort


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    weights = path / "model.onnx"
    source: str | bytes
    if weights.exists():
        source = str(weights)
    else:
        with gzip.open(path / "model.onnx.gz", "rb") as compressed:
            source = compressed.read()
    return ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])
