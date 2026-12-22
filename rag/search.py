"""Compare the same passage IDs across dense, fused and reranked search."""

from dataclasses import asdict
from typing import Literal

import numpy as np

from rag.lexical import BM25, fuse
from rag.reranker import Reranker
from rag.store import Passage

Mode = Literal["vector", "hybrid", "rerank"]
DEPTH = 50
RERANK_COUNT = 20
DENSE_RESERVE = 3


class SearchIndex:
    def __init__(self, passages: list[Passage], matrix: np.ndarray):
        self.passages = passages
        self.matrix = matrix
        self.keywords = BM25([p.text for p in passages])

    def search(
        self,
        question: str,
        vector: np.ndarray,
        reranker: Reranker,
        mode: Mode = "rerank",
        k: int = 5,
        keyword_weight: float = 0.5,
    ):
        if not self.passages:
            return []
        cosine = self.matrix @ vector
        dense = np.argsort(-cosine, kind="stable")[:DEPTH].tolist()
        order = dense
        lexical = None
        fused = {}
        logits = {}
        if mode != "vector":
            lexical = self.keywords.scores(question)
            sparse = sorted(
                (i for i, s in enumerate(lexical) if s > 0),
                key=lexical.__getitem__,
                reverse=True,
            )[:DEPTH]
            fused = fuse(dense, sparse, keyword_weight)
            order = sorted(fused, key=fused.get, reverse=True)
            if mode == "rerank":
                # Preserve semantic matches with no shared terms, except in keyword-only mode.
                reserve = dense[:DENSE_RESERVE] if keyword_weight < 1 else []
                candidates = list(dict.fromkeys(reserve + order))[:RERANK_COUNT]
                scores = reranker.scores(
                    question, [self.passages[i].text for i in candidates]
                )
                logits = dict(zip(candidates, scores, strict=True))
                order = sorted(candidates, key=logits.get, reverse=True)
        return [
            {
                **asdict(self.passages[i]),
                "score": float(cosine[i]),
                "bm25": lexical[i] if lexical is not None else None,
                "rrf": fused.get(i),
                "rerank": logits.get(i),
            }
            for i in order[:k]
        ]
