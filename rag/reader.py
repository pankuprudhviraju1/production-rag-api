"""Local extractive reading with deepset MiniLM trained on SQuAD 2.0."""

import gzip
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Encoding, Tokenizer

from rag.fields import supports_span

MODEL = (
    "lquint/minilm-uncased-squad2-onnx",
    "a7e7389ca93a51306b1410426768e79874da1551",
    "model.onnx",
    "4ccf9d76e63989ef85f1041815cd7823ea2f1ebfec80b3987afd587d8b342845",
    "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
)


def _focused_span(question: str, text: str, start: int, end: int) -> str:
    """Keep the model's source offsets. Complete counts with the requested unit."""
    # A count alone can lose essential context. Extend only over words that
    # follow "how many" in the question and the count in the source, verbatim.
    count = re.search(r"\bhow many\s+(.+)", question, re.I)
    if count and re.search(r"\d$", text[start:end]):
        for word in re.findall(r"[\w-]+", count[1])[:5]:
            if word.casefold() in "do does did is are can will in of for".split():
                break
            match = re.match(r"\s+" + re.escape(word) + r"\b", text[end:], re.I)
            if not match:
                break
            end += match.end()
    if text[start].isdigit() and start and text[start - 1] in "$£€₹¥":
        start -= 1
    if text[end - 1].isdigit() and text[end : end + 1] == "%":
        end += 1
    return text[start:end].strip()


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

    def answer(
        self, question: str, passages: list[str], *, min_margin: float = 0.0
    ) -> tuple[int, str] | None:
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
        best_score, answer = min_margin, None
        for i, tokens in enumerate(pairs):
            span = _best_span(tokens, starts[i], ends[i])
            if span and span[0] > best_score:
                score, start, end = span
                if not supports_span(question, passages[i], start, end):
                    continue
                best_score = score
                answer = i, _focused_span(question, passages[i], start, end)
        return answer

    def standalone_detail(
        self, question: str, passages: list[str]
    ) -> tuple[int, str] | None:
        """Check short personal questions when the document has no matching label.

        A pronoun gives the retriever little context. Require two phrasings to
        agree on a complete line, with a stronger first no-answer margin.
        """
        match = re.fullmatch(
            r"(?:what(?: is|['’]s) )?(?:her|his|their) ([a-z]+(?: [a-z]+){0,2})[?.]?",
            question.strip().lower(),
        )
        if not match or not passages:
            return None
        attribute = match[1]
        if attribute == "name":
            attribute = "full name"
        result = self.answer(
            f"What is the {attribute} of this person?", passages, min_margin=4
        )
        if not result:
            return None
        index, value = result
        if not any(
            value in (line.strip(), line.rsplit("/", 1)[-1].strip())
            for line in passages[index].splitlines()
        ):
            return None
        confirmed = self.answer(f"What is this person's {attribute}?", passages)
        return result if result == confirmed else None
