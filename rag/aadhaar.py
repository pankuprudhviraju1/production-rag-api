"""Field lookup for explicit Aadhaar-number questions on text PDFs."""

import re
from dataclasses import asdict

from rag.store import Passage

_LABEL = r"aa?dha{1,2}r"
_ASK = re.compile(
    rf"\b{_LABEL}(?:\s+card)?\s*(?:(?:no|num|number|id)\b|#)|"
    rf"\b(?:number|no)\s+(?:of|on)\s+(?:\w+\s+){{0,2}}{_LABEL}\b",
    re.I,
)
# Asking when a number was issued, or for only a suffix, must not reveal it.
_OTHER = re.compile(
    r"\b(?:when|where|why|how|date|dob|birth|name|address|issue[ds]?|year|"
    r"vid|virtual|mobile|phone|enrol+ment|masked|last|first|digits?|verify)\b",
    re.I,
)
_CARD = re.compile(
    rf"\b(?:{_LABEL}|uidai|unique identification authority of india)\b", re.I
)
_FIELD = re.compile(
    rf"(?:\b(?:{_LABEL}(?:\s+card)?|uid)\s*(?:no\.?|number|id)?\s*[:#-]?\s*|^)"
    r"(?P<number>[2-9][0-9]{3}(?:[\s-]*[0-9]{4}){2})[. ]*$",
    re.I,
)
_OTHER_ID = re.compile(
    r"\b(?:vid|virtual\s+id|enrol+ment|account|reference)\b[\s:.-]*[0-9 ]*$", re.I
)

# Verhoeff's decimal multiplication and permutation tables. This check detects
# transcription errors only. It does not verify the holder's identity.
_PRODUCT = (
    "0123456789",
    "1234067895",
    "2340178956",
    "3401289567",
    "4012395678",
    "5987604321",
    "6598710432",
    "7659821043",
    "8765932104",
    "9876543210",
)
_PERMUTE = (
    "0123456789",
    "1576283094",
    "5803796142",
    "8916043527",
    "9453126870",
    "4286573901",
    "2793806415",
    "7046913258",
)


def _valid(digits: str) -> bool:
    state = 0
    for i, digit in enumerate(reversed(digits)):
        permuted = int(_PERMUTE[i % 8][int(digit)])
        state = int(_PRODUCT[state][permuted])
    return state == 0


def requested(question: str) -> bool:
    return bool(_ASK.search(question) and not _OTHER.search(question))


def lookup(passages: list[Passage]) -> list[dict]:
    """Check the complete selection, including pages outside the semantic top k."""
    matches = {}
    for passage in passages:
        if not _CARD.search(passage.text):
            continue
        lines = [s.strip() for s in passage.text.splitlines() if s.strip()]
        for i, line in enumerate(lines):
            match = _FIELD.search(line)
            if not match:
                continue
            if match.start("number") == 0 and i and _OTHER_ID.search(lines[i - 1]):
                continue
            quote = " ".join(match["number"].split())
            digits = re.sub(r"\D", "", quote)
            if not _valid(digits):
                continue
            # Repeated front/back numbers are one answer. Don't choose between
            # different people's cards, even when the requested k is just one.
            if matches and digits not in matches:
                return []
            if digits not in matches:
                matches[digits] = {
                    **asdict(passage),
                    "text": quote,
                    "score": None,
                    "bm25": None,
                    "rrf": None,
                    "rerank": None,
                }
    return list(matches.values())
