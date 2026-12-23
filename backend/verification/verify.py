import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from ..config import Settings
from ..indexing.bm25 import words
from ..retrieval.reranker import CrossEncoder
from .claims import Claim, EvidenceWindow
from .nli import NliModel, Scores, model_directory

ClaimLabel = Literal["SUPPORTED", "INSUFFICIENT", "CONTRADICTED"]
MAX_RERANK_PER_CHUNK = 6
MAX_NLI_WINDOWS = 8
SCOPE_DATE = re.compile(
    r"\b(?:(?:as of|effective(?: on)?|from|before|after|since|until|through)\s+)?"
    r"(?:(?:19|20)\d{2}(?:-\d{2}-\d{2})?|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:,\s*\d{4})?)\b",
    re.I,
)
SCOPE_GROUP = re.compile(
    r"\b(?:applies to|applicable to|for)\s+((?:[\w-]+\s+){0,4}"
    r"(?:employees|contractors|staff|students|members|applicants|workers|customers))\b",
    re.I,
)


@dataclass(frozen=True)
class Prediction:
    window: EvidenceWindow
    scores: Scores
    relevance: float
    label: ClaimLabel

    def record(self) -> dict:
        return {**asdict(self.window), "scores": self.scores, "relevance": self.relevance, "label": self.label}


def classify(scores: Scores, settings: Settings) -> ClaimLabel:
    support, contradiction, neutral = scores["entailment"], scores["contradiction"], scores["neutral"]
    if support > max(settings.nli_entailment_threshold, contradiction, neutral):
        return "SUPPORTED"
    if contradiction > max(settings.nli_contradiction_threshold, support, neutral):
        return "CONTRADICTED"
    return "INSUFFICIENT"


def explicit_scope(text: str) -> set[str]:
    normalized = " ".join(text.casefold().split())
    return set(SCOPE_DATE.findall(normalized)) | set(SCOPE_GROUP.findall(normalized))


class ClaimVerifier:
    def __init__(self, settings: Settings, reranker: CrossEncoder):
        self.settings = settings
        self.reranker = reranker
        self.model = NliModel(model_directory(settings))

    def relevant_windows(self, claim: Claim, windows: Sequence[EvidenceWindow]) -> list[tuple[EvidenceWindow, float]]:
        if not windows:
            return []
        terms = set(words(claim.text))
        by_chunk = defaultdict(list)
        for window in windows:
            vocabulary = set(words(window.text))
            overlap = len(terms & vocabulary) / max(1, len(terms | vocabulary))
            by_chunk[window.chunk_id].append((window, overlap))

        # Bound CPU work while keeping candidates from other retrieved chunks in play.
        candidates = [
            window
            for group in by_chunk.values()
            for window, _ in sorted(group, key=lambda item: (-item[1], len(item[0].text)))[:MAX_RERANK_PER_CHUNK]
        ]
        scores = self.reranker.score(claim.text, [candidate.text for candidate in candidates])
        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda item: (-item[1], item[0].chunk_id not in claim.cited_chunk_ids, len(item[0].text)),
        )
        # Test both a sentence and its wider context when they rank well. Only
        # deduplicate identical spans from overlapping chunks.
        unique = {}
        for item in ranked:
            window = item[0]
            unique.setdefault((window.document_id, window.char_start, window.char_end), item)

        best_per_chunk = {}
        for item in unique.values():
            best_per_chunk.setdefault(item[0].chunk_id, item)
        selected = list(best_per_chunk.values())[:MAX_NLI_WINDOWS]
        for item in unique.values():
            if len(selected) == MAX_NLI_WINDOWS:
                break
            if item not in selected:
                selected.append(item)
        return selected

    def disagreement(
        self, supporting: Sequence[Prediction], contradicting: Sequence[Prediction],
    ) -> tuple[Prediction, Prediction] | None:
        # Claim-level opposition alone cannot establish disagreement between two sources.
        candidates = [
            (support, opposition)
            for support in supporting
            for opposition in contradicting
            if support.window.document_id != opposition.window.document_id
            and explicit_scope(support.window.text) == explicit_scope(opposition.window.text)
        ][:3]
        if not candidates:
            return None
        checks = [
            (premise, hypothesis)
            for support, opposition in candidates
            for premise, hypothesis in (
                (support.window.text, opposition.window.text), (opposition.window.text, support.window.text),
            )
        ]
        scores = self.model.predict(checks)
        for index, pair in enumerate(candidates):
            direct = scores[index * 2:index * 2 + 2]
            if len(direct) == 2 and all(score and classify(score, self.settings) == "CONTRADICTED" for score in direct):
                return pair
        return None

    def verify(self, claim: Claim, windows: Sequence[EvidenceWindow]) -> dict:
        chosen = self.relevant_windows(claim, windows)
        scores = self.model.predict([(window.text, claim.text) for window, _ in chosen])
        predictions = [
            Prediction(window, result, relevance, classify(result, self.settings))
            for (window, relevance), result in zip(chosen, scores, strict=True)
            if result is not None
        ]
        supporting = sorted(
            (item for item in predictions if item.label == "SUPPORTED"),
            key=lambda item: -item.scores["entailment"],
        )
        contradicting = sorted(
            (item for item in predictions if item.label == "CONTRADICTED"),
            key=lambda item: -item.scores["contradiction"],
        )
        mixed = bool(supporting and contradicting)
        disagreement = self.disagreement(supporting, contradicting) if mixed else None
        if mixed:
            label, evidence = "INSUFFICIENT", list(disagreement or (supporting[0], contradicting[0]))
        elif supporting:
            label, evidence = "SUPPORTED", supporting[:1]
        elif contradicting:
            label, evidence = "CONTRADICTED", contradicting[:1]
        else:
            label, evidence = "INSUFFICIENT", predictions[:1]
        return {
            **asdict(claim),
            "label": label,
            "evidence_sentence": evidence[0].window.text if evidence else None,
            "evidence": [item.record() for item in evidence],
            "scores": [item.record() for item in predictions],
            "mixed_evidence": mixed,
            "sources_disagree": disagreement is not None,
        }
