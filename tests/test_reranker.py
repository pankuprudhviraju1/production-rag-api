from pathlib import Path

import pytest

from rag.reranker import Reranker


@pytest.fixture(scope="module")
def reranker():
    return Reranker(Path(".models/reranker"))


def test_reranker_preserves_order_across_batches(reranker):
    passages = ["The studio is open on Tuesdays."] * 9
    passages.append("Employees receive 22 days of paid vacation each year.")
    passages.append("The hotel limit is $210 per night before taxes.")
    scores = reranker.scores("How many vacation days do employees get?", passages)
    assert len(scores) == len(passages)
    assert scores.index(max(scores)) == 9
    assert scores[9] > 0 > scores[0]  # raw logits, not probabilities


def test_reranker_compares_the_question_with_each_passage(reranker):
    passages = [
        "For a delayed flight, call the airline to rebook your trip.",
        "Team members get up to $65 per day to cover meals while traveling.",
    ]
    first, second = reranker.scores("What is the daily food allowance?", passages)
    assert second > first
    first, second = reranker.scores("Who do I call if my flight is late?", passages)
    assert first > second
    assert reranker.scores("Any matches?", []) == []
