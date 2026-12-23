from dataclasses import dataclass
from math import log2
from statistics import fmean

from .inputs import LABELS


TOP_K = 5
RANK_DEPTH = 20
HNSW_THREADS = 1
MODES = ('dense', 'bm25', 'hybrid', 'hybrid_rerank')
RETRIEVAL_METRICS = ('precision_at_5', 'recall_at_5', 'mrr', 'ndcg_at_5')


@dataclass(frozen=True, order=True)
class SourceSpan:
    document_id: str
    char_start: int
    char_end: int

    def contains(self, gold: 'SourceSpan') -> bool:
        return (self.document_id == gold.document_id
                and self.char_start <= gold.char_start and self.char_end >= gold.char_end)


def retrieval(retrieved: list[SourceSpan], gold: set[SourceSpan]) -> dict:
    if not gold:
        return dict.fromkeys(RETRIEVAL_METRICS)
    covered = set()
    gains = []
    reciprocal_rank = 0.0
    for rank, chunk in enumerate(retrieved[:RANK_DEPTH], 1):
        found = {span for span in gold if chunk.contains(span)}
        if found and not reciprocal_rank:
            reciprocal_rank = 1 / rank
        if rank <= TOP_K:
            gains.append(int(bool(found - covered)))
            covered.update(found)
    dcg = sum(gain / log2(rank + 1) for rank, gain in enumerate(gains, 1))
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(TOP_K, len(gold)) + 1))
    return dict(zip(RETRIEVAL_METRICS, (sum(gains) / TOP_K, len(covered) / len(gold), reciprocal_rank, dcg / ideal)))


def average(values) -> float | None:
    defined = [value for value in values if value is not None]
    return fmean(defined) if defined else None


def fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def classification(pairs):
    matrix = {actual: dict.fromkeys(LABELS, 0) for actual in LABELS}
    for actual, predicted in pairs:
        matrix[actual][predicted] += 1
    classes = []
    for label in LABELS:
        tp = matrix[label][label]
        actual_n = sum(matrix[label].values())
        predicted_n = sum(row[label] for row in matrix.values())
        classes.append({'label': label, 'precision': fraction(tp, predicted_n), 'recall': fraction(tp, actual_n),
                        'true_count': actual_n, 'predicted_count': predicted_n})
    total = sum(row['true_count'] for row in classes)
    accuracy = fraction(sum(matrix[label][label] for label in LABELS), total)
    return accuracy, classes, matrix
