import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TextIO

from tokenizers import Tokenizer

MODEL_LIMIT = 512
SENTENCE_END = re.compile(r"""[.!?]["”’')\]]*(?=\s|$)""")
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


@dataclass(frozen=True, slots=True)
class Segment:
    id: str
    text: str
    char_start: int
    page: int | None
    heading: str | None
    paragraph_no: int | None
    line_start: int | None


@dataclass(frozen=True, slots=True)
class TokenSpan:
    start: int
    end: int
    segment: Segment
    boundary: int
    line_start: int | None
    line_end: int | None


@dataclass(frozen=True, slots=True)
class Chunk:
    text: str
    token_count: int
    char_start: int
    char_end: int
    segment_id: str
    segment_end_id: str
    page_start: int | None
    page_end: int | None
    heading: str | None
    paragraph_no: int | None
    paragraph_end: int | None
    line_start: int | None
    line_end: int | None


class CanonicalReader:
    """Read code-point ranges from the canonical file with a rolling overlap buffer."""

    def __init__(self, source: TextIO):
        self.source = source
        self.start = 0
        self.buffer = ""

    def span(self, start: int, end: int) -> str:
        cursor = self.start + len(self.buffer)
        if start > cursor:
            remaining = start - cursor
            while remaining:
                skipped = self.source.read(min(remaining, 64 * 1024))
                if not skipped:
                    raise ValueError("Stored segment starts beyond the end of the canonical text")
                remaining -= len(skipped)
            self.buffer = ""
            cursor = start
        else:
            self.buffer = self.buffer[start - self.start:]
        self.start = start
        if end > cursor:
            self.buffer += self.source.read(end - cursor)
        result = self.buffer[:end - start]
        if len(result) != end - start:
            raise ValueError("Stored segment extends beyond the end of the canonical text")
        return result


def segment_tokens(segment: Segment, tokenizer: Tokenizer) -> Iterator[TokenSpan]:
    text = segment.text
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    sentence_ends = {match.end() for match in SENTENCE_END.finditer(text)}
    newlines = [match.start() for match in re.finditer("\n", text)] if segment.line_start is not None else []
    for index, (start, end) in enumerate(offsets):
        next_start = offsets[index + 1][0] if index + 1 < len(offsets) else len(text)
        boundary = 0
        if index + 1 == len(offsets) or PARAGRAPH_BREAK.search(text, end, next_start):
            boundary = 2
        elif end in sentence_ends:
            boundary = 1
        first_line = last_line = None
        if segment.line_start is not None:
            first_line = segment.line_start + bisect_right(newlines, start - 1)
            last_line = segment.line_start + bisect_right(newlines, end - 1)
        yield TokenSpan(
            segment.char_start + start, segment.char_start + end, segment,
            boundary, first_line, last_line,
        )


def as_chunk(tokens: list[TokenSpan], width: int, reader: CanonicalReader, tokenizer: Tokenizer) -> tuple[Chunk, int]:
    first = tokens[0]
    while True:
        last = tokens[width - 1]
        text = reader.span(first.start, last.end)
        count = len(tokenizer.encode(text).ids)
        if count <= MODEL_LIMIT:
            break
        if width == 1:
            raise ValueError("A source token cannot fit within the model limit")
        width = max(1, width - (count - MODEL_LIMIT))
    return Chunk(
        text, count, first.start, last.end, first.segment.id, last.segment.id,
        first.segment.page, last.segment.page, first.segment.heading, first.segment.paragraph_no,
        last.segment.paragraph_no, first.line_start, last.line_end,
    ), width


def choose_end(tokens: list[TokenSpan], capacity: int, overlap: int) -> int:
    minimum = max(overlap + 1, capacity * 3 // 4)
    for boundary in (2, 1):
        for end in range(capacity, minimum - 1, -1):
            if tokens[end - 1].boundary == boundary:
                return end
    return capacity


def make_chunks(
    source: TextIO, segments: Iterable[Segment], tokenizer: Tokenizer, target: int, overlap: int
) -> Iterator[Chunk]:
    capacity = min(MODEL_LIMIT, target) - tokenizer.num_special_tokens_to_add(False)
    if not 0 <= overlap < capacity:
        raise ValueError("Chunk overlap must be less than the content token budget")
    reader = CanonicalReader(source)
    tokens: list[TokenSpan] = []
    heading = None
    for segment in segments:
        if segment.heading != heading or (segment.heading and segment.text == segment.heading):
            while tokens:
                chunk, width = as_chunk(tokens, len(tokens), reader, tokenizer)
                yield chunk
                tokens = tokens[width:]
            heading = segment.heading
        for token in segment_tokens(segment, tokenizer):
            if tokens and token.start - tokens[-1].end > 64 * 1024:
                chunk, _ = as_chunk(tokens, len(tokens), reader, tokenizer)
                yield chunk
                tokens.clear()
            tokens.append(token)
            while len(tokens) > capacity:
                chunk, width = as_chunk(tokens, choose_end(tokens, capacity, overlap), reader, tokenizer)
                yield chunk
                tokens = tokens[max(1, width - overlap):]
    while tokens:
        chunk, width = as_chunk(tokens, len(tokens), reader, tokenizer)
        yield chunk
        tokens = tokens[width:]
