"""Match a question to the labels present in a PDF, without a fixed form schema."""

import re
from dataclasses import asdict

from rag.store import Passage

_PREFIX = re.compile(
    r"^(?:(?:what|which|who)(?:['’]s| (?:is|are|was|were))?|"
    r"(?:can|could|would) you|please|tell me|show me|give me|find|"
    r"return|extract|only|just|the|her|his|its|my|their|our)\s+",
    re.I,
)
_SKIP = re.compile(
    r"^(?:why|how|when|where|does|did|is|do|can|explain|list|summarize)\b", re.I
)
_PAIR = re.compile(
    r"^(?P<label>[^\W\d_][^:=：#|;\t]{0,59}?)"
    r"(?:\s*(?:(?<!\d):(?!//)|:(?!\d|//)|[=：])\s*|\s+[-–—]\s+|\s*(?P<hash>#)\s*:?\s*)"
    r"(?P<value>.*)$"
)
_COLUMNS = re.compile(r" {2,}|\t+")
# A colon between digits, or in a URL, is part of a value.
_ANOTHER_LABEL = re.compile(r"[^\W\d_]\s*[:=：](?!//)")
_CONTACT = {
    ("email",): re.compile(r"[\w.+-]{1,64}@[\w.-]{1,128}\.[a-zA-Z]{2,24}\b"),
    ("phone",): re.compile(r"(?<!\w)\+\d[\d ().-]{7,22}\d\b"),
}
_EMPTY = re.compile(
    r"(?:[-–—_]+|n/?a|unknown|not (?:given|provided|available)|redacted|[x*•]{3,}[\d x*•-]*)",
    re.I,
)


def _key(text: str) -> tuple[str, ...]:
    words = re.findall(r"\w+|#", text.casefold().replace("e-mail", "email"))
    aliases = {"no": "number", "num": "number", "#": "number"}
    key = tuple(aliases.get(w, w) for w in words if w not in {"of", "the"})
    if key in (("date", "birth"), ("birth", "date"), ("d", "o", "b")):
        return ("dob",)
    if key in (("email", "address"), ("email", "id")):
        return ("email",)
    if key in (("phone", "number"), ("telephone",), ("mobile", "number")):
        return ("phone",)
    return key


def _target(question: str) -> tuple[str, ...]:
    text = " ".join(question.split()).casefold().strip(" ?.!").removesuffix(" only")
    while match := _PREFIX.match(text):
        text = text[match.end() :]
    if _SKIP.match(text):
        return ()
    key = _key(text)
    return key if len(key) <= 8 else ()


def _cells(text: str):
    """Keep column boundaries, including rows like 'Key  value  Key  value'."""
    for line in text.splitlines():
        for part in re.split(r"[|;]", line):
            columns = _COLUMNS.split(part.strip())
            if len(columns) % 2 == 0 and not any(_PAIR.fullmatch(c) for c in columns):
                for label, value in zip(columns[::2], columns[1::2]):
                    if label and label[0].isalpha() and len(label) <= 60:
                        yield label, value
                continue
            for cell in columns:
                if match := _PAIR.fullmatch(cell):
                    label = match["label"] + (" #" if match["hash"] else "")
                    yield label, match["value"].strip()
                elif cell:
                    yield "", cell


def _labels(text: str):
    # Bilingual forms often print equivalent labels separated by a slash.
    # Keep the full label usable as well, e.g. "Region / Office".
    yield _key(text)
    if "/" in text:
        for label in text.split("/"):
            if key := _key(label):
                yield key


def _pairs(text: str):
    """Yield short, clearly bounded values in their original spelling."""
    pending = ""
    for label, value in _cells(text):
        if pending and label:
            yield from ((key, "") for key in _labels(pending))
        if not value:
            pending = label
            continue
        label, pending = label or pending, ""
        if not label or len(value.split()) > 14 or re.search(r"[.!?]\s+[A-Z]", value):
            continue
        # In a flattened row split where the previous value ends in a digit.
        # If the boundary is uncertain, defer to the span reader.
        parts = re.split(
            r"(?<=\d) +(?=[^\W\d_][^\d:=：]{0,35}[:=：])| +(?=[A-Z]{2,12}[:=：])", value
        )
        for i, part in enumerate(parts):
            if i:
                pair = _PAIR.fullmatch(part)
                if not pair:
                    continue
                label, part = pair["label"], pair["value"]
            if part and not _ANOTHER_LABEL.search(part):
                yield from ((key, part) for key in _labels(label))
    if pending:
        yield from ((key, "") for key in _labels(pending))


def lookup(question: str, passages: list[Passage]) -> list[dict] | None:
    """None delegates to semantic QA. An empty list means no unique answer."""
    target = _target(question)
    if not target:
        return None
    contact = _CONTACT.get(target)
    found = {}
    alternatives = set()
    for passage in passages:
        for key, value in _pairs(passage.text):
            if key == target:
                if contact:
                    matches = contact.findall(value)
                    if len(matches) > 1:
                        return []
                    if matches:
                        value = matches[0]
                found.setdefault(value, passage)
                if len(found) > 1:
                    return []
            elif set(target) < set(key):
                alternatives.add(key)
    if not found and len(alternatives) > 1:
        return []
    # A contact line may have no individual labels. Only accept a single
    # unambiguous, complete address or international phone in that case.
    if not found and contact:
        for passage in passages:
            for match in contact.finditer(passage.text):
                found.setdefault(match[0], passage)
                if len(found) > 1:
                    return []
    if not found:
        return None
    value, source = next(iter(found.items()))
    if not value or _EMPTY.fullmatch(value):
        return []
    return [
        {
            **asdict(source),
            "text": value,
            "score": None,
            "bm25": None,
            "rrf": None,
            "rerank": None,
        }
    ]


def supports_span(question: str, text: str, start: int, end: int) -> bool:
    """Reject a neighboring field, even when the reader is confident."""
    span = text[start:end]
    if re.search(r"\b(?:first|last)\s+\w+\s+digits?\b", question, re.I):
        # A reader may return a whole identifier for a partial-value question.
        # Leave this unsupported rather than exposing the rest of the value.
        return False
    if _ANOTHER_LABEL.search(span) or _EMPTY.fullmatch(span):
        return False
    target = set(_target(question))
    if not target:
        return True
    if target == {"email"} and not _CONTACT[("email",)].fullmatch(span):
        return False
    if target == {"phone"} and not re.fullmatch(r"[+()\d .-]{7,25}", span):
        return False
    # Only compare the row containing this occurrence. A number can also
    # appear under another label or within prose on the same page.
    row = text[text.rfind("\n", 0, start) + 1 :].split("\n", 1)[0]
    labels = [set(key) for key, value in _pairs(row) if span in value]
    if not labels:
        # On a flattened line, a value may have a clear label to its left
        # even when the end of the previous value is impossible to infer.
        prefix = text[text.rfind("\n", 0, start) + 1 : start].rstrip()
        if len(_ANOTHER_LABEL.findall(prefix)) > 1 and prefix.endswith(
            (":", "：", "=")
        ):
            words = prefix[:-1].split()
            return any(target & set(_key(" ".join(words[-n:]))) for n in (1, 2))
        return True
    return any(target <= key or key <= target for key in labels)
