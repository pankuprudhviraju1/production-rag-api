"""Score question-passage pairs using a local quantized MS MARCO cross-encoder."""

from itertools import batched
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "onnx/model_quint8_avx2.onnx",
    "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
    "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
)


class Reranker:
    def __init__(self, path: Path):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(
            str(path / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def scores(self, question: str, passages: list[str]) -> list[float]:
        """Return one raw logit per input passage, in order. Higher means more relevant."""
        result = []
        for batch in batched(passages, 8):
            pairs = self.tokenizer.encode_batch([(question, text) for text in batch])
            inputs = {
                "input_ids": np.array([t.ids for t in pairs], dtype=np.int64),
                "attention_mask": np.array(
                    [t.attention_mask for t in pairs], dtype=np.int64
                ),
                "token_type_ids": np.array([t.type_ids for t in pairs], dtype=np.int64),
            }
            logits = self.model.run(["logits"], inputs)[0]
            result.extend(logits[:, 0].tolist())
        return result
