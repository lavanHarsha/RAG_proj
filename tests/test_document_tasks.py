import json
from contextlib import closing
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.generation import GenerationResult, OllamaGenerator
from backend.retrieval.search import Retriever
from backend.verification.conflicts import compare_passages
from backend.verification.nli import NliModel
from eval.conflicts import metrics
from test_ask import client
from test_backend import ORIGIN, create_collection, signup_and_login
from test_retrieval import ready_documents


def finish(client, headers, collection, task, documents, **fields):
    response = client.post('/api/ask', headers=headers, json={
        'task': task, 'collection_id': collection, 'document_ids': documents, **fields,
    })
    assert response.status_code == 202, response.text
    url = '/api/ask/jobs/' + response.json()['job_id']
    deadline = monotonic() + 12
    while monotonic() < deadline:
        result = client.get(url)
        if result.status_code != 202:
            assert result.status_code == 200, result.text
            return url, result.json()
        sleep(.05)
    pytest.fail('Document job did not finish.')


def test_comparison_keeps_requested_order_and_every_cell_opens_its_source(client, monkeypatch):
    headers = signup_and_login(client, 'reader')
    collection = create_collection(client, headers, 'Schedules')['id']
    monday, friday = ready_documents(client, collection, headers,
        ('second.txt', b'The service closes at 4 PM on weekdays.'),
        ('first.txt', b'The service closes at 6 PM on weekdays.'))
    original_rank = Retriever.rank
    calls = []

    def track_rank(self, scope, query, mode, top_k):
        calls.append(scope.documents)
        return [] if 'budget' in query else original_rank(self, scope, query, mode, top_k)

    monkeypatch.setattr(Retriever, 'rank', track_rank)
    monkeypatch.setattr(NliModel, 'predict', lambda _, pairs: [
        {'entailment': .02, 'contradiction': .96, 'neutral': .02} for _ in pairs
    ])
    url, result = finish(client, headers, collection, 'comparison', [friday, monday], aspects=['closing time', 'budget'])
    assert calls == [(friday,), (monday,), (friday,), (monday,)]
    assert [doc['id'] for doc in result['documents']] == [friday, monday]
    found, missing = result['rows']
    assert found['conflict']['status'] == 'possible_conflict'
    assert missing['cells'] == [None, None]
    for cell, doc_id in zip(found['cells'], [friday, monday], strict=True):
        (chunk_id,) = cell['chunk_ids']
        reply = client.get(f'/api/chunks/{chunk_id}')
        assert reply.status_code == 200
        source = reply.json()
        assert source['document_id'] == doc_id
        span = cell['evidence']
        assert source['text'][span['char_start'] - source['char_start']:span['char_end'] - source['char_start']] == cell['text']
    assert client.get(url).json() == result
    with client.app.state.database.connect() as db:
        saved = db.execute('SELECT task, comparison_json FROM answers WHERE id = ?', (result['answer_id'],)).fetchone()
        assert saved['task'] == 'comparison' and json.loads(saved['comparison_json'])[0]['cells'][0]['text'] == found['cells'][0]['text']
    with closing(TestClient(client.app, base_url=ORIGIN)) as stranger:
        other_headers = signup_and_login(stranger, 'stranger')
        assert stranger.get(url).status_code == 404
        stranger_collection = create_collection(stranger, other_headers, 'Owned')['id']
        assert stranger.post('/api/ask', headers=other_headers, json={
            'task': 'comparison', 'collection_id': stranger_collection, 'document_ids': [monday, friday], 'aspects': ['hours'],
        }).status_code == 404

    assert client.post('/api/ask', headers=headers, json={
        'task': 'comparison', 'collection_id': collection, 'document_ids': [monday, monday], 'aspects': ['hours'],
    }).status_code == 422
    assert client.delete(f'/api/documents/{monday}', headers=headers).status_code == 204
    assert client.get(url).status_code == 404


def test_summary_sends_sections_then_combines_only_notes(client, monkeypatch):
    headers = signup_and_login(client, 'reader')
    collection = create_collection(client, headers, 'Long report')['id']
    text = ' '.join(f'Section number {index} discusses archive shelving and reading room capacity.' for index in range(170))
    (document,) = ready_documents(client, collection, headers, ('report.txt', text.encode()))
    raw_calls = []
    combined = []

    def generate(_, system, prompt):
        data = json.loads(prompt)
        if 'section_notes' in data:
            combined.extend(data['section_notes'])
            return GenerationResult(' '.join(data['section_notes'][:4]), 'fixture')
        passages = data['passages']
        assert len(passages) <= 3
        assert len(system.encode()) + len(prompt.encode()) <= 8192 - 1024 - 256
        assert sum(len(passage['text']) for passage in passages) < len(text)
        raw_calls.append(passages)
        return GenerationResult(f'Topic {len(raw_calls)} concerns archive shelving. {passages[0]["citation"]}', 'fixture')

    monkeypatch.setattr(OllamaGenerator, 'generate', generate)
    _, result = finish(client, headers, collection, 'summary', [document])
    assert len(raw_calls) > 1 and len(combined) > 1
    assert result['covered_chunks'] == result['total_chunks']
    assert result['sentences'] and all(sentence['chunk_ids'] for sentence in result['sentences'])
    assert {source['document_id'] for source in result['sources']} == {document}
    assert all(client.get(f'/api/chunks/{source["chunk_id"]}').status_code == 200 for source in result['sources'])


def test_one_chunk_summary_keeps_citation_without_sending_document(client, monkeypatch):
    headers = signup_and_login(client, 'reader')
    collection = create_collection(client, headers, 'One passage')['id']
    (document,) = ready_documents(client, collection, headers, ('schedule.txt', b'The archive closes at 6 PM.'))

    def unexpected(*_):
        pytest.fail('A one-chunk document should be summarised extractively.')

    monkeypatch.setattr(OllamaGenerator, 'generate', unexpected)
    _, result = finish(client, headers, collection, 'summary', [document])
    (sentence,) = result['sentences']
    assert sentence['text'] == 'The archive closes at 6 PM.' and sentence['chunk_ids']


@pytest.mark.parametrize(('left', 'right', 'status'), [
    ('Version 2. The service closes at 4 PM on weekdays.', 'v2. The service closes at 6 PM on weekdays.', 'possible_conflict'),
    ('Version 1. The service closes at 4 PM.', 'Version 2. The service closes at 6 PM.', 'different_scope'),
    ('Effective 2025. The service closes at 4 PM.', 'Effective 2026. The service closes at 6 PM.', 'different_scope'),
    ('The service closes at 4 PM on weekdays.', 'The service closes at 6 PM on weekends.', 'different_scope'),
    ('The service closes at 4 PM for staff.', 'The service closes at 6 PM.', 'scope_unclear'),
])
def test_scope_gate_uses_dates_versions_and_conditions(left, right, status, monkeypatch):
    calls = []

    def predict(_, pairs):
        calls.extend(pairs)
        return [{'entailment': .03, 'contradiction': .94, 'neutral': .03}] * len(pairs)

    monkeypatch.setattr(NliModel, 'predict', predict)
    assert compare_passages(NliModel(None), Settings(), left, right).status == status
    assert calls == ([(left, right), (right, left)] if status == 'possible_conflict' else [])


def test_high_contradiction_is_required_in_both_directions(monkeypatch):
    monkeypatch.setattr(NliModel, 'predict', lambda *_: [
        {'entailment': .01, 'contradiction': .97, 'neutral': .02},
        {'entailment': .02, 'contradiction': .16, 'neutral': .82},
    ])
    assert compare_passages(NliModel(None), Settings(), 'The archive opens.', 'The archive stays closed.').status == 'not_flagged'


def test_conflict_metrics_count_false_flags_and_misses():
    summary = metrics([(True, True), (False, True), (True, False), (False, False)])
    assert {key: summary[key] for key in ('tp', 'fp', 'fn', 'tn')} == dict.fromkeys(('tp', 'fp', 'fn', 'tn'), 1)
    assert summary['precision'] == summary['recall'] == summary['f1'] == .5
    assert metrics([(False, False)])['f1'] is None
