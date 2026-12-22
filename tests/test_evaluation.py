import hashlib
import json
from collections import Counter

import pytest

from evaluation.run import (
    CORPUS,
    HANDBOOK,
    HERE,
    MODES,
    QA,
    UNKNOWN,
    correct,
    failures,
    load_corpus,
    summarize,
)


def test_rank_metrics_count_misses_and_use_nearest_rank_latency():
    result = summarize([1, 5, None, 6] * 5, list(range(20, 0, -1)))
    assert result == {"recall_at_5": 0.5, "mrr_at_5": 0.3, "p95_ms": 19}
    with pytest.raises(ValueError):
        summarize([], [])
    with pytest.raises(ValueError):
        summarize([1, 2], [1])


def test_corpus_and_reference_report_are_in_sync():
    rows = load_corpus()
    assert Counter(r["category"] for r in rows) == {
        "code": 20,
        "name": 20,
        "paraphrase": 20,
        "distractor": 30,
    }
    assert len({r["passage"] for r in rows}) == len(rows)
    assert all(
        bool(row["question"]) == (row["category"] != "distractor") for row in rows
    )
    report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    assert report["corpus_sha256"] == hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    assert report["passages"] == len(rows)
    assert (
        report["queries"]
        == len(report["ranks"])
        == len({r["question"] for r in rows if r["question"]})
    )
    assert report["qa"]["total"] == len(QA)
    for entry in report["ranks"]:
        row = rows[entry["page"] - 1]
        assert row["question"] == entry["question"]
        assert row["category"] == entry["category"]
        for mode in MODES:
            assert entry[mode] in (None, 1, 2, 3, 4, 5)
    for mode in MODES:
        summary = summarize([r[mode] for r in report["ranks"]], [1] * report["queries"])
        for metric in ("recall_at_5", "mrr_at_5"):
            assert summary[metric] == report["modes"][mode][metric]


def test_correct_answer_requires_verbatim_support_on_expected_page():
    result = {
        "answer": "Limit is $65.",
        "abstained": False,
        "citations": [
            {
                "page": 2,
                "filename": HANDBOOK.name,
                "document_id": "a",
                "quote": "Limit is $65.",
                "text": "Limit is\n$65.",
            }
        ],
    }
    assert correct(result, 2, "$65", "a")
    assert not correct(result, 1, "$65", "a")
    assert not correct(result, 2, "$65", "b")
    assert not correct(result, 2, "$75", "a")
    result["citations"][0]["text"] = "A different claim"
    assert not correct(result, 2, "$65", "a")
    assert not correct(result, None, None, "a")
    assert correct(
        {"answer": UNKNOWN, "abstained": True, "citations": []}, None, None, "a"
    )


def test_ci_gates_reject_one_missed_abstention_even_at_90_percent():
    report = {
        "modes": {m: {"recall_at_5": 1, "mrr_at_5": 1} for m in MODES},
        "qa": {
            "pass_rate": 0.9,
            "cases": [{"expected_page": None, "passed": True, "question": "Missing?"}],
        },
    }
    assert not failures(report)
    report["qa"]["cases"][0]["passed"] = False
    report["modes"]["rerank"]["mrr_at_5"] = 0.1
    assert len(failures(report)) == 2
