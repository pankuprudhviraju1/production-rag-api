from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.search import SearchIndex
from rag.store import Passage


def test_api_modes_and_filter(tmp_path):
    pdf = Path("examples/Fieldwork Handbook.pdf")
    with TestClient(create_app(tmp_path / "test.db")) as c:
        doc = c.post(
            "/api/documents", files={"file": (pdf.name, pdf.read_bytes())}
        ).json()
        body = {"question": "Which form do I use for travel expenses? TRV-08", "k": 2}
        for mode in ("vector", "hybrid", "rerank"):
            response = c.post("/api/search", json={**body, "mode": mode})
            assert response.status_code == 200
            hits = response.json()
            assert len(hits) == 2
            assert hits[0]["page"] == 2 and hits[0]["document_id"] == doc["id"]
            assert (hits[0]["bm25"] is None) == (mode == "vector")
            assert (hits[0]["rrf"] is None) == (mode == "vector")
            assert (hits[0]["rerank"] is not None) == (mode == "rerank")
        assert not c.post("/api/search", json={**body, "document_id": "0" * 64}).json()
        assert (
            c.post("/api/search", json={**body, "keyword_weight": -1}).status_code
            == 422
        )


def test_rerank_candidate_limit_and_final_cut():
    class Spy:
        def scores(self, question, passages):
            assert len(passages) == 20
            return [float(text) for text in passages]

    corpus = [Passage(i, "a", "sample.pdf", i + 1, str(i)) for i in range(60)]
    index = SearchIndex(corpus, np.ones((60, 1)))
    hits = index.search("nomatch", np.ones(1), Spy())
    assert [hit["id"] for hit in hits] == [19, 18, 17, 16, 15]


def test_rerank_reserves_dense_candidates_unless_keywords_only():
    class Spy:
        def scores(self, question, passages):
            assert len(set(passages)) == len(passages) == 20
            return [float("cycle" in text) for text in passages]

    texts = [f"cycle {i}" for i in range(3)] + [f"bike {i}" for i in range(24)]
    corpus = [Passage(i, "a", "sample.pdf", i + 1, t) for i, t in enumerate(texts)]
    index = SearchIndex(corpus, np.ones((len(texts), 1)))
    # All three semantic neighbors are below twenty joint matches after fusion.
    args = ("bike", np.ones(1), Spy())
    assert all(h["id"] >= 3 for h in index.search(*args, mode="hybrid", k=20))
    assert {h["id"] for h in index.search(*args, k=3)} == {0, 1, 2}
    assert all(h["id"] >= 3 for h in index.search(*args, keyword_weight=1))
