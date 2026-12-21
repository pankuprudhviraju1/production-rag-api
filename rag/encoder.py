"""WordPiece chunking and local sentence embeddings."""

from itertools import batched
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "onnx/model_quint8_avx2.onnx",
    "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
)


class Encoder:
    def __init__(self, path: Path):
        self.splitter = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.splitter.no_truncation()
        self.splitter.no_padding()
        self.tokens = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokens.enable_truncation(max_length=256)
        self.tokens.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(path / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def split(self, page: str, size: int = 224, overlap: int = 40):
        """Slice the original text, preserving case, punctuation and line breaks."""
        if not 0 <= overlap < size <= 254:
            raise ValueError("Invalid window or overlap")
        offsets = self.splitter.encode(page, add_special_tokens=False).offsets
        for start in range(0, len(offsets), size - overlap):
            end = min(start + size, len(offsets))
            yield page[offsets[start][0] : offsets[end - 1][1]]
            if end == len(offsets):
                break

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for batch in batched(texts, 16):
            tokens = self.tokens.encode_batch(list(batch))
            mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
            hidden = self.session.run(
                None,
                {
                    "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(mask),
                },
            )[0]
            means = (hidden * mask.astype(np.float32)[:, :, None]).sum(axis=1)
            vectors.append(
                means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-9)
            )
        return np.vstack(vectors)
