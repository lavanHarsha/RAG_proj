import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from sqlite3 import Row

from ..generation.answer import Sentence, sentence_parts

EXPLICIT_CLAUSE = re.compile(
    r"^(?:the|a|an|each|every|all|some|no)\s+[\w'-]+(?:\s+[\w'-]+){0,5}\s+"
    r"(?:is|are|was|were|has|have|must|may|will|can|should|requires?)\b", re.I,
)
SHARED_CONDITION = re.compile(r"\b(?:if|unless|when|except|because|provided)\b", re.I)


@dataclass(frozen=True)
class Claim:
    sentence_index: int
    text: str
    cited_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceWindow:
    chunk_id: str
    document_id: str
    text: str
    char_start: int
    char_end: int


def atomic_claims(sentences: Sequence[Sentence]) -> Iterator[Claim]:
    for index, sentence in enumerate(sentences):
        parts = [part.strip() for part in sentence.text.split(";")]
        # Coordinated phrases and shared qualifiers can change meaning when split.
        if (
            len(parts) < 2 or any(char in sentence.text for char in '()[]"“”')
            or SHARED_CONDITION.search(sentence.text)
            or not all(EXPLICIT_CLAUSE.match(part) for part in parts)
        ):
            parts = [sentence.text]
        for part in parts:
            yield Claim(index, part, sentence.chunk_ids)


def evidence_windows(rows: Sequence[Row]) -> list[EvidenceWindow]:
    windows = []
    for row in rows:
        spans = []
        cursor = 0
        for part in sentence_parts(row["text"], source_text=True):
            first = cursor + len(part) - len(part.lstrip())
            last = cursor + len(part.rstrip())
            if first < last:
                spans.append((first, last))
            cursor += len(part)
        for index, (first, _) in enumerate(spans):
            for _, last in spans[index:index + 3]:
                windows.append(EvidenceWindow(
                    chunk_id=row["chunk_id"], document_id=row["document_id"], text=row["text"][first:last],
                    char_start=row["char_start"] + first, char_end=row["char_start"] + last,
                ))
    return windows
