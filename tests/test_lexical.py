import math

import pytest

from rag.lexical import BM25, fuse


def test_exact_identifier_beats_components_and_partial_matches():
    index = BM25(["TRV-99", "Form TRV-08", "TRV 08", "Other"])
    partial, exact, components, unrelated = index.scores("trv\u201108?")
    assert exact > components > partial > unrelated == 0
    assert index.scores("08")[1] > 0
    assert index.scores("TRV-08") == index.scores("trv-08 TRV-08")


def test_rare_terms_and_length_normalization():
    index = BM25(["design", "design handbook", "design policy", "kerning"])
    common, longer, same_length, rare = index.scores("design kerning")
    assert rare > common > longer == same_length > 0


def test_function_words_cannot_create_spurious_matches():
    index = BM25(["What is in the box?", "Serial IN-90"])
    assert index.scores("What is in the") == [0.0, 0.0]
    assert index.scores("What is IN-90?") == index.scores("IN-90")
    assert index.scores("IN-90")[1] > 0


def test_bm25_saturates_with_term_frequency():
    index = BM25(["field work", "field field", "no match"])
    idf = math.log1p(1.5 / 2.5)
    assert index.scores("field") == pytest.approx([idf, idf * 4.4 / 3.2, 0.0])


def test_empty_or_unmatched_terms():
    assert BM25([]).scores("keyword") == []
    assert BM25(["", "..."]).scores("missing") == [0.0, 0.0]
    assert BM25(["water"]).scores("?!") == [0.0]
    assert BM25(["water"]).scores("fire") == [0.0]


def test_weighted_rrf_uses_position_and_rewards_consensus():
    scores = fuse([8, 3], [1, 3], keyword_weight=0.75)
    assert scores == pytest.approx({8: 0.25 / 61, 3: 1 / 62, 1: 0.75 / 61})
    assert max(scores, key=scores.get) == 3


def test_rrf_excludes_disabled_rankings_and_counts_each_id_once():
    assert fuse([], []) == {}
    assert fuse([2], [], constant=0) == {2: 0.5}
    assert fuse([4, 4, 2], [3], keyword_weight=0, constant=0) == {4: 1.0, 2: 0.5}
    assert fuse([4], [3], keyword_weight=1) == {3: 1 / 61}


@pytest.mark.parametrize("weight,constant", [(-0.1, 60), (1.1, 60), (0.5, -1)])
def test_invalid_rrf_parameters(weight, constant):
    with pytest.raises(ValueError):
        fuse([1], [2], weight, constant)
