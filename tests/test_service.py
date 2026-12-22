import json
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.pdf import MAX_BYTES

QUERY = {"question": "What is the daily meal allowance for travel?"}
URL = "https://provider.invalid/chat/completions"


@pytest.fixture(autouse=True)
def provider(monkeypatch):
    # Never use credentials or call a provider configured on a developer machine.
    post = Mock()
    monkeypatch.setattr("rag.generation.httpx.post", post)
    return post


def test_workspace_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", "workspace-secret")
    with TestClient(create_app(tmp_path / "db")) as client:
        assert client.get("/health").json()["status"] == "ok"
        endpoint = "/api/documents"
        assert client.get(endpoint).status_code == 401
        assert client.get(endpoint, headers={"X-API-Key": "wrong"}).status_code == 401
        client.headers["X-API-Key"] = "workspace-secret"
        for origin in ("https://elsewhere.invalid", "https://testserver", "http://["):
            assert client.get(endpoint, headers={"Origin": origin}).status_code == 403
        assert (
            client.get(endpoint, headers={"Host": "elsewhere.invalid"}).status_code
            == 400
        )
        result = client.get(endpoint, headers={"Origin": "http://testserver"})
        assert result.json() == []
        assert result.headers["Cache-Control"] == "no-store"
        assert result.headers["X-Content-Type-Options"] == "nosniff"


def test_rate_window_expires_without_sleep(tmp_path, monkeypatch):
    now = 0
    monkeypatch.setenv("RAG_RATE_LIMIT", "1")
    monkeypatch.setattr("rag.service.monotonic", lambda: now)
    with TestClient(create_app(tmp_path / "db")) as client:
        assert client.get("/api/config").status_code == 200
        blocked = client.get("/api/documents")
        assert blocked.status_code == 429 and blocked.headers["Retry-After"] == "60"
        assert client.get("/health").status_code == 200
        now = 60
        assert client.get("/api/documents").status_code == 200


def test_input_limits_before_processing(tmp_path):
    client = TestClient(create_app(tmp_path / "db"))
    assert client.post("/api/ask", headers={"Content-Length": "bad"}).status_code == 411
    assert client.post("/api/ask", content=b"x" * 8193).status_code == 413
    too_big = {"file": ("large.pdf", b"x" * (MAX_BYTES + 1), "application/pdf")}
    assert client.post("/api/documents", files=too_big).status_code == 413
    for invalid in [
        {"question": "a" * 501},
        {"mode": "other"},
        {"document_id": "../"},
        {"secret": 1},
    ]:
        assert client.post("/api/ask", json=QUERY | invalid).status_code == 422


def test_answer_cache_feedback_and_library_changes(tmp_path, provider):
    with TestClient(create_app(tmp_path / "db", seed=True)) as client:
        doc = client.get("/api/documents").json()[0]
        first = client.post("/api/ask", json=QUERY).json()
        second = client.post("/api/ask", json=QUERY).json()
        assert first["answer"] == second["answer"] and "$65" in first["answer"]
        assert not first["trace"]["cached"] and second["trace"]["cached"]
        assert first["trace"]["id"] != second["trace"]["id"]

        for helpful in [False, True]:
            body = {"id": first["trace"]["id"], "helpful": helpful}
            assert client.post("/api/feedback", json=body).status_code == 204
        assert (
            client.post("/api/feedback", json=body | {"id": "0" * 32}).status_code
            == 404
        )
        metrics = client.get("/api/metrics").json()
        assert metrics["positive"] == 1 and metrics["negative"] == 0
        assert metrics["questions"] == 2 and metrics["cache_rate"] == 0.5
        assert metrics["p95_ms"] >= 0 and metrics["cost_per_query"] == 0
        assert "question" not in metrics and "answer" not in metrics

        assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
        empty = client.post("/api/ask", json=QUERY).json()
        assert not empty["trace"]["cached"] and empty["abstained"]
        assert empty["passages"] == empty["citations"] == []
        assert client.post("/api/sample").status_code == 201
        restored = client.post("/api/ask", json=QUERY).json()
        assert not restored["trace"]["cached"] and restored["answer"] == first["answer"]
        provider.assert_not_called()


def completion(answer, quote):
    reply = {"answer": answer, "citations": [{"source": 1, "quote": quote}]}
    return httpx.Response(
        200,
        request=httpx.Request("POST", URL),
        json={
            "choices": [{"message": {"content": json.dumps(reply)}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 25},
        },
    )


def stream(client):
    response = client.post("/api/ask/stream", json=QUERY)
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.splitlines()
        events.append(
            (name.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        )
    assert events[0][0] == "status"
    return events


def test_stream_checks_sources_before_emitting_and_retries_provider(
    tmp_path, monkeypatch, provider
):
    monkeypatch.setenv("RAG_LLM_URL", URL)
    monkeypatch.setenv("RAG_LLM_MODEL", "test-model")
    monkeypatch.setenv("RAG_LLM_KEY", "private-key")
    monkeypatch.setenv("RAG_INPUT_USD_PER_M", "2")
    monkeypatch.setenv("RAG_OUTPUT_USD_PER_M", "6")
    quote = "The daily meal allowance for travel is $65 per person, including taxes and tips."
    provider.side_effect = [
        httpx.ReadTimeout("private diagnostic"),
        completion("Unsupported claim", "The studio pays $900."),
        completion("Meals are capped at $65 daily.", quote),
    ]
    with TestClient(create_app(tmp_path / "db", seed=True)) as client:
        for fallback in (True, True, False):
            events = stream(client)
            name, result = events[-1]
            assert name == "done"
            assert all(kind == "delta" for kind, _ in events[1:-1])
            assert "".join(text for _, text in events[1:-1]) == result["answer"]
            assert "$65" in result["answer"] and result["citations"][0]["page"] == 2
            assert "Unsupported claim" not in str(events) and "private" not in str(
                events
            )
            assert result["trace"]["fallback"] is fallback
            assert not result["trace"]["cached"]
        assert result["answer"] == "Meals are capped at $65 daily."
        assert result["citations"][0]["quote"] == quote
        assert result["trace"]["engine"] == "test-model"
        assert result["trace"]["cost_usd"] == pytest.approx(0.00045)
        assert (
            provider.call_args.kwargs["headers"]["Authorization"]
            == "Bearer private-key"
        )
        cached = client.post("/api/ask", json=QUERY).json()["trace"]
        assert cached["cached"] and cached["cost_usd"] == cached["output_tokens"] == 0
        assert provider.call_count == 3
        assert client.get("/api/metrics").json()["fallbacks"] == 2


def test_stream_model_error_is_sanitized_and_counted(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path / "db")) as client:
        failure = Mock(side_effect=RuntimeError("internal details"))
        monkeypatch.setattr(client.app.state.pipeline, "ask", failure)
        events = stream(client)
        assert [kind for kind, _ in events] == ["status", "error"]
        assert events[-1][1]["status"] == 503 and "internal details" not in str(events)
        assert client.get("/api/metrics").json()["errors"] == 1
