"""Run the fixed retrieval and PDF question-answering evaluation on local CPU models."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from rag.pipeline import UNKNOWN, Pipeline

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus.tsv"
HANDBOOK = HERE.parent / "examples" / "Fieldwork Handbook.pdf"
MODES = ("vector", "hybrid", "rerank")
QA = [
    ("Which days do we work in the studio?", 1, "Tuesday and Thursday"),
    ("What are the studio's core hours?", 1, "10 a.m. to 3 p.m. Pacific time"),
    ("What is the daily meal allowance for travel?", 2, "$65 per person"),
    ("What is the hotel limit per night?", 2, "$210"),
    ("How much can I spend on home office equipment?", 3, "$600"),
    ("How many paid vacation days do I get?", 4, "22 paid vacation days"),
    ("How many unused vacation days carry over to the next year?", 4, "five"),
    ("Does Fieldwork offer pet insurance?", None, None),
    ("What is the annual membership price for the gym?", None, None),
    ("Where is the nearest airport?", None, None),
]


def load_corpus():
    with CORPUS.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def summarize(ranks, times):
    """One gold passage per query. A missing rank earns zero on both metrics."""
    n = len(ranks)
    if not n or n != len(times):
        raise ValueError("Each query needs a rank and a timing")
    found = [r for r in ranks if r is not None and 1 <= r <= 5]
    return {
        "recall_at_5": round(len(found) / n, 4),
        "mrr_at_5": round(sum(1 / r for r in found) / n, 4),
        "p95_ms": round(sorted(times)[math.ceil(n * 0.95) - 1], 3),
    }


def retrieval(pipeline):
    corpus = load_corpus()
    document_id = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    texts = [row["passage"] for row in corpus]
    pipeline.library.add(
        document_id,
        CORPUS.name,
        len(texts),
        list(enumerate(texts, 1)),
        pipeline.encoder.embed(texts),
    )
    ranks = [
        {"category": row["category"], "question": row["question"], "page": page}
        for page, row in enumerate(corpus, 1)
        if row["question"]
    ]
    modes = {}
    for mode in MODES:
        pipeline.retrieve("Warm up the search index", mode=mode, k=5)
        timings = []
        for row in ranks:
            # Re-encode every query even when the previous mode used it.
            pipeline._query.cache_clear()
            start = perf_counter()
            hits = pipeline.retrieve(row["question"], mode=mode, k=5)
            timings.append((perf_counter() - start) * 1000)
            row[mode] = next(
                (i for i, hit in enumerate(hits, 1) if hit["page"] == row["page"]), None
            )
        modes[mode] = summarize([r[mode] for r in ranks], timings)
    return {
        "queries": len(ranks),
        "passages": len(texts),
        "corpus_sha256": document_id,
        "platform": f"{platform.system()} {platform.machine()}",
        "modes": modes,
        "ranks": ranks,
    }


def correct(result, page, phrase, key):
    if page is None:
        return (
            result["abstained"]
            and not result["citations"]
            and result["answer"] == UNKNOWN
        )
    if result["abstained"] or phrase not in result["answer"]:
        return False
    return any(
        cite["document_id"] == key
        and cite["filename"] == HANDBOOK.name
        and cite["page"] == page
        and cite["quote"] == result["answer"]
        and cite["quote"] in " ".join(cite["text"].split())
        for cite in result["citations"]
    )


def qa(pipeline):
    key = pipeline.index(HANDBOOK.name, HANDBOOK.read_bytes())["id"]
    cases = []
    for question, page, phrase in QA:
        result = pipeline.ask(question, document_id=key, mode="rerank", k=5)
        cases.append(
            {
                "question": question,
                "expected_page": page,
                "expected_phrase": phrase,
                "answer": result["answer"],
                "cited_pages": [c["page"] for c in result["citations"]],
                "passed": correct(result, page, phrase, key),
            }
        )
    passed = sum(row["passed"] for row in cases)
    return {
        "passed": passed,
        "total": len(cases),
        "pass_rate": passed / len(cases),
        "cases": cases,
    }


def failures(report):
    problems = []
    for mode, (recall, mrr) in {
        "vector": (0.90, 0.65),
        "hybrid": (0.85, 0.55),
        "rerank": (0.90, 0.65),
    }.items():
        for metric, floor in (("recall_at_5", recall), ("mrr_at_5", mrr)):
            if report["modes"][mode][metric] < floor:
                problems.append(f"{mode} {metric} below {floor}")
    if report["qa"]["pass_rate"] < 0.9:
        problems.append("Fewer than 90% of PDF checks passed")
    for case in report["qa"]["cases"]:
        if case["expected_page"] is None and not case["passed"]:
            problems.append(f"Failed to abstain on {case['question']}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit nonzero when quality falls below the CI thresholds.",
    )
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        # Run the local reader even when a provider is configured for the server.
        with patch.dict(os.environ, RAG_LLM_URL="", RAG_LLM_MODEL=""):
            pipeline = Pipeline(Path(tmp) / "evaluation.sqlite3")
        report = retrieval(pipeline)
        report["qa"] = qa(pipeline)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["modes"], indent=2))
    print(f"PDF checks passed {report['qa']['passed']}/{report['qa']['total']}")
    print(f"Saved {args.output}")
    if args.check and (problems := failures(report)):
        raise SystemExit("\n".join(problems))


if __name__ == "__main__":
    main()
