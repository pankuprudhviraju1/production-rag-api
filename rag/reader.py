"""Local extractive reading with deepset MiniLM trained on SQuAD 2.0."""

import gzip
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Encoding, Tokenizer

MODEL = (
    "lquint/minilm-uncased-squad2-onnx",
    "a7e7389ca93a51306b1410426768e79874da1551",
    "model.onnx",
    "4ccf9d76e63989ef85f1041815cd7823ea2f1ebfec80b3987afd587d8b342845",
    "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
)

# Allow wrapped lines inside sentences, but skip short standalone PDF headings.
_BOUNDARY = re.compile(
    r"(?<=[.!?])(?<![aApP]\.[mM]\.)\s+(?=[A-Z0-9])"
    r"|\n\s*\n|^(?:\d+(?:\.\d+)*\s+)?[A-Z][^\n.!?]{1,45}\n(?=[A-Z][a-z])",
    re.MULTILINE,
)


def _sentence(text: str, start: int, end: int) -> str:
    left, right = 0, len(text)
    for match in _BOUNDARY.finditer(text):
        if match.end() <= start:
            left = match.end()
        elif match.start() >= end:
            right = match.start()
            break
    return text[left:right].strip()


def _best_span(tokens: Encoding, start: np.ndarray, end: np.ndarray):
    # Only sequence 1 is source text. Never return the question or padding.
    context = np.flatnonzero(np.array(tokens.sequence_ids) == 1)
    if not len(context):
        return None
    lengths = context[None, :] - context[:, None] + 1
    scores = start[context, None] + end[None, context]
    scores[(lengths < 1) | (lengths > 48)] = -np.inf
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    # SQuAD2 uses the [CLS] position for both endpoints of a null answer.
    margin = scores[i, j] - (start[0] + end[0])
    offsets = tokens.offsets
    return margin, offsets[context[i]][0], offsets[context[j]][1]


class Reader:
    def __init__(self, path: Path):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(384)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        weights = path / "model.onnx"
        # Vercel packages this large reader losslessly to fit the function limit.
        source: str | bytes
        if weights.exists():
            source = str(weights)
        else:
            with gzip.open(path / "model.onnx.gz", "rb") as compressed:
                source = compressed.read()
        self.model = ort.InferenceSession(
            source, options, providers=["CPUExecutionProvider"]
        )

    def answer(self, question: str, passages: list[str]) -> tuple[int, str] | None:
        """Return a verbatim passage excerpt only if it beats the null prediction."""
        if not passages:
            return None
        pairs = self.tokenizer.encode_batch([(question, text) for text in passages])
        inputs = {
            "input_ids": np.array([t.ids for t in pairs], dtype=np.int64),
            "attention_mask": np.array(
                [t.attention_mask for t in pairs], dtype=np.int64
            ),
            "token_type_ids": np.array([t.type_ids for t in pairs], dtype=np.int64),
        }
        starts, ends = self.model.run(["start_logits", "end_logits"], inputs)
        best_score, answer = 0.0, None
        for i, tokens in enumerate(pairs):
            span = _best_span(tokens, starts[i], ends[i])
            if span and span[0] > best_score:
                best_score, start, end = span
                answer = i, _sentence(passages[i], start, end)
        return answer
