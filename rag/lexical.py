"""Passage-level keyword search and weighted reciprocal rank fusion."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator

# Keep identifiers intact, including the non-breaking hyphen common in PDFs.
_WORD = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*")
_SEPARATOR = re.compile(r"[-_]")
# A match on a function word alone can displace a strong vector hit in fusion.
_STOPWORDS = frozenset(
    "a an and are as at be been by can could did do does for from had has have how "  # noqa: SIM905
    "i if in into is it its me my of on or our should that the their they this to "
    "was we were what when where which who why will with would you your".split()
)


def _terms(text: str) -> Iterator[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("\u2010", "-")
    for term in _WORD.findall(normalized):
        yield term
        if "-" in term or "_" in term:
            yield from _SEPARATOR.split(term)


class BM25:
    """An inverted index with nonnegative IDF and Okapi length normalization."""

    def __init__(self, passages: list[str]):
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths = []
        for index, passage in enumerate(passages):
            counts = Counter(_terms(passage))
            self._lengths.append(counts.total())
            for term, count in counts.items():
                self._postings[term].append((index, count))
        self._average = sum(self._lengths) / max(len(passages), 1) or 1.0

    def scores(self, question: str) -> list[float]:
        """Return one score per passage in input order. Zero means no term matched."""
        k1, b = 1.2, 0.75
        n = len(self._lengths)
        scores = [0.0] * n
        # Count a repeated query term once, preserving the order of additions.
        for term in dict.fromkeys(_terms(question)):
            if term in _STOPWORDS:
                continue
            matches = self._postings.get(term, ())
            df = len(matches)
            idf = math.log1p((n - df + 0.5) / (df + 0.5))
            for index, tf in matches:
                norm = 1 - b + b * self._lengths[index] / self._average
                scores[index] += idf * tf * (k1 + 1) / (tf + k1 * norm)
        return scores


def fuse(
    dense: list[int],
    sparse: list[int],
    keyword_weight: float = 0.5,
    constant: int = 60,
) -> dict[int, float]:
    """Combine ranked passage indexes. Rank starts at one in each active list."""
    if not 0 <= keyword_weight <= 1:
        raise ValueError("keyword_weight must be between 0 and 1")
    if constant < 0:
        raise ValueError("constant must be nonnegative")
    scores = {}
    for ranking, weight in ((dense, 1 - keyword_weight), (sparse, keyword_weight)):
        if weight == 0:
            continue
        for rank, index in enumerate(dict.fromkeys(ranking), start=1):
            scores[index] = scores.get(index, 0.0) + weight / (constant + rank)
    return scores
