import base64
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from rag.bundle import MAX_UPLOAD_BYTES, Bundle, build_index, prepare
from rag.encoder import Encoder
from rag.search import SearchIndex
from rag.store import Passage

PDF = Path("examples/Fieldwork Handbook.pdf")


@pytest.fixture(scope="module")
def encoder():
    return Encoder(Path(".models/encoder"))


@pytest.fixture(scope="module")
def handbook(encoder):
    return prepare(encoder, "../" + PDF.name, PDF.read_bytes())


def test_round_trip_preserves_search_and_citations(encoder, handbook):
    doc = Bundle.model_validate_json(handbook.model_dump_json())
    assert doc == handbook and doc.filename == PDF.name and doc.pages == 4
    index = build_index((doc,), None, doc.id)
    question = "What is the daily meal allowance for travel?"
    hits = index.search(question, encoder.embed([question])[0], Mock(), mode="hybrid")
    assert hits[0]["page"] == 2 and "$65" in hits[0]["text"]
    assert hits[0]["document_id"] == doc.id and hits[0]["filename"] == PDF.name
    assert index.matrix.shape == (4, 384)
    with pytest.raises(ValidationError):
        doc.chunks[0].text = "modified"


def test_scope_deduplication_and_unique_ids(handbook):
    sample = SearchIndex(
        [Passage(3, "sample", "sample.pdf", 1, "Hello")], np.eye(1, 384)
    )
    second = Bundle.model_validate(handbook.model_dump() | {"id": "c" * 64})
    all_docs = build_index((handbook, second, handbook), sample, None)
    assert len(all_docs.passages) == 9
    assert len({p.id for p in all_docs.passages}) == 9
    assert len(sample.passages) == 1
    assert len(build_index((handbook,), sample, "sample").passages) == 1
    assert len(build_index((handbook,), sample, handbook.id).passages) == 4
    assert build_index((), sample, handbook.id).matrix.shape == (0, 384)
    assert not build_index((), None, None).passages


@pytest.mark.parametrize("value", [0.0, 1e34, float("inf"), float("nan")])
def test_bad_vectors_rejected(handbook, value):
    data = handbook.model_dump(mode="json")
    data["chunks"][0]["embedding"] = base64.b64encode(
        np.full(384, value, dtype="<f4").tobytes()
    ).decode("ascii")
    with pytest.raises(ValidationError):
        Bundle.model_validate(data)


def test_reject_bad_payloads(handbook):
    data = handbook.model_dump(mode="json")
    first = data["chunks"][0]
    for patch in [
        {"id": "not-a-digest"},
        {"filename": "path/to/pdf"},
        {"pages": 1},
        {"chunks": [first] * 65},
        {"chunks": [first | {"text": "試" * 5000}] * 64},
        {"chunks": [first | {"embedding": "!" * 2048}]},
        {"chunks": [first | {"embedding": "AAAA"}]},
    ]:
        with pytest.raises(ValidationError):
            Bundle.model_validate(data | patch)


def test_limits_before_embedding(monkeypatch):
    encoder = Mock()
    with pytest.raises(ValueError, match="3 MiB"):
        prepare(encoder, PDF.name, b"x" * (MAX_UPLOAD_BYTES + 1))
    monkeypatch.setattr("rag.bundle.extract", lambda _: ["page"])
    encoder.split.return_value = ["chunk"] * 65
    with pytest.raises(ValueError, match="64 passages"):
        prepare(encoder, PDF.name, b"%PDF")
    encoder.embed.assert_not_called()
