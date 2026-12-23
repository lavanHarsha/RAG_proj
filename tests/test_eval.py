from math import log2

import pytest

from eval.inputs import EvaluationError, LABELS, read_claims, read_questions
from eval.metrics import SourceSpan, classification, retrieval
from eval.run import ROOT, main, stable_retrieval
from eval.workload import quote_span


def test_quoted_evidence_spans_are_exact_and_ignore_wrapping():
    source = 'Header\n\nEvidence\tstring\ncontinues.\nFooter'
    quote = 'Evidence string continues.'
    start, end = quote_span(source, quote)
    assert ' '.join(source[start:end].split()) == quote
    with pytest.raises(EvaluationError, match='more than once'):
        quote_span(source + '\n' + quote, quote)
    with pytest.raises(EvaluationError, match='not found'):
        quote_span(source, quote.lower())


def test_retrieval_credit_follows_spans_and_counts_overlapping_hits_once():
    gold = {SourceSpan('a', 8, 12), SourceSpan('b', 2, 6)}
    retrieved = [SourceSpan('b', 8, 12), SourceSpan('a', 0, 16), SourceSpan('a', 4, 18),
                 SourceSpan('b', 3, 6), SourceSpan('b', 2, 3), SourceSpan('b', 0, 9)]
    assert retrieval(retrieved, gold) == pytest.approx({
        'precision_at_5': 1 / 5, 'recall_at_5': 1 / 2, 'mrr': 1 / 2, 'ndcg_at_5': (1 / log2(3)) / (1 + 1 / log2(3)),
    })
    assert retrieval([retrieved[-1]], gold)['recall_at_5'] == 1 / 2
    assert retrieval(retrieved[-1:], set())['mrr'] is None
    assert retrieval(retrieved[:5] + retrieved[-1:], {SourceSpan('b', 2, 6)})['mrr'] == 1 / 6


def test_classification_reports_undefined_denominators():
    a, b, c = LABELS
    accuracy, rows, matrix = classification([(a, a), (a, b), (b, b)])
    assert accuracy == pytest.approx(2 / 3)
    assert matrix[a][b] == 1 and matrix[b][a] == 0
    assert rows[0]['precision'] == 1 and rows[0]['recall'] == 1 / 2
    assert rows[1]['precision'] == 1 / 2 and rows[1]['recall'] == 1
    assert rows[2]['label'] == c and rows[2]['precision'] is None and rows[2]['recall'] is None


def test_repeat_check_ignores_latency_and_unanswerable_cases():
    answerable = {'mode': 'dense', 'question_id': 2, 'answerable': True, 'latency_ms': 1, 'precision_at_5': .2,
                  'recall_at_5': 1., 'mrr': 1., 'ndcg_at_5': 1.}
    assert stable_retrieval([answerable]) == stable_retrieval([
        {**answerable, 'latency_ms': 2}, {'answerable': False},
    ])
    assert stable_retrieval([answerable]) != stable_retrieval([{**answerable, 'mrr': .5}])


def test_missing_labels_fail_before_output_and_templates_have_no_rows(tmp_path, capsys):
    assert main(['--questions', str(tmp_path / 'questions.csv'), '--claims', str(tmp_path / 'claims.csv'),
                 '--output', str(tmp_path / 'out')]) == 1
    error = capsys.readouterr().err
    assert 'Missing hand-labelled CSV' in error and 'questions.csv' in error and 'claims.csv' in error
    assert not (tmp_path / 'out').exists()
    for read, name in ((read_questions, 'questions'), (read_claims, 'claims')):
        with pytest.raises(EvaluationError, match='no hand-labelled rows'):
            read(ROOT / f'{name}.example.csv')
