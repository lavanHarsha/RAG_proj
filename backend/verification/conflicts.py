import re
from dataclasses import dataclass
from typing import Literal

from ..config import Settings
from .nli import NliModel
from .verify import SCOPE_DATE, SCOPE_GROUP, classify

ConflictStatus = Literal['possible_conflict', 'different_scope', 'scope_unclear', 'not_flagged', 'not_enough_evidence']
VERSION = re.compile(r'(?<![a-z0-9])(?:v[ _-]*\d+(?:\.\d+)*|(?:version|rev(?:ision)?\.?|edition)[ _-]+(?:\d+(?:\.\d+)*|[a-z])|(?:first|second|third|earlier|previous|current|revised|original|latest)[ _-]+(?:edition|version|revision))(?![a-z0-9])', re.I)
PERIOD = re.compile(
    r'\b(?:\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})|(?:19|20)\d{2}-\d{2}(?!-\d)|'
    r'q[1-4]\s+(?:19|20)\d{2}|(?:19|20)\d{2}\s+q[1-4]|'
    r'(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+(?:19|20)\d{2}|'
    r'(?:from|before|after|since|until|through|during)\s+(?:the\s+)?(?:weekdays?|weekends?|business days?))\b', re.I,
)
CONDITION = re.compile(
    r'\b(?:if|unless|except(?: for)?|when|provided(?: that)?|only (?:for|when|if|during)|'
    r'subject to|limited to|in case of|under|during)\s+[^,.;!?\n]{1,100}|'
    r'\b(?:on\s+)?(?:weekdays?|weekends?|business days?)\b', re.I,
)


def markers(pattern: re.Pattern, text: str) -> tuple[str, ...]:
    return tuple(sorted({' '.join(match.group().casefold().split()) for match in pattern.finditer(text)}))


def applicability(text: str) -> dict[str, tuple[str, ...]]:
    text = text.replace('_', ' ')
    versions = {re.sub(r'^v(?:ersion)?[ _-]*(?=\d)', 'version ', value) for value in markers(VERSION, text)}
    groups = {' '.join(match[1].casefold().split()) for match in SCOPE_GROUP.finditer(text)}
    conditions = {value.removeprefix('on ') for value in markers(CONDITION, text)}
    return {
        'period': tuple(sorted(set(markers(SCOPE_DATE, text)) | set(markers(PERIOD, text)))),
        'version': tuple(sorted(versions)),
        'conditions': tuple(sorted(groups | conditions)),
    }


@dataclass(frozen=True)
class ConflictDecision:
    status: ConflictStatus
    reason: str | None = None
    forward: float | None = None
    reverse: float | None = None


def compare_passages(model: NliModel, settings: Settings, left: str, right: str,
                     left_context: str = '', right_context: str = '') -> ConflictDecision:
    if not left or not right:
        return ConflictDecision('not_enough_evidence')
    left_scope = applicability(f'{left}\n{left_context}')
    right_scope = applicability(f'{right}\n{right_context}')
    # Treat differing explicit qualifiers conservatively. A one-sided marker leaves applicability open.
    different = [key for key in left_scope if left_scope[key] and right_scope[key] and left_scope[key] != right_scope[key]]
    if different:
        return ConflictDecision('different_scope', ', '.join(different))
    missing = [key for key in left_scope if bool(left_scope[key]) != bool(right_scope[key])]
    if missing:
        return ConflictDecision('scope_unclear', ', '.join(missing))

    forward, reverse = model.predict([(left, right), (right, left)])
    if forward is None or reverse is None:
        return ConflictDecision('scope_unclear', 'evidence exceeds the model context')
    scores = (forward['contradiction'], reverse['contradiction'])
    flag = all(classify(score, settings) == 'CONTRADICTED' for score in (forward, reverse))
    return ConflictDecision('possible_conflict' if flag else 'not_flagged', forward=scores[0], reverse=scores[1])
