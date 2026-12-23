import ctypes
import json
import re
import shutil
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, UUID, uuid5

from backend.config import load_settings
from backend.indexing import embeddings
from backend.indexing.vectors import VectorIndex
from backend.ingestion.extract import identify_file
from backend.ingestion.worker import ExtractionWorker
from backend.retrieval import reranker
from backend.retrieval.scope import SearchScope
from backend.storage.db import Database
from backend.storage.documents import DocumentStore
from backend.verification import nli
from backend.verification.verify import classify

from .inputs import EvaluationError, digest, read_claims, read_questions
from .metrics import HNSW_THREADS, MODES, RANK_DEPTH, SourceSpan, retrieval

OWNER = str(uuid5(NAMESPACE_URL, 'rag-project/evaluation/owner'))
COLLECTION = str(uuid5(NAMESPACE_URL, 'rag-project/evaluation/collection'))


def open_worker(settings, folder: Path) -> ExtractionWorker:
    isolated = settings.model_copy(update={'data_folder': folder})
    database = Database(isolated.database_path)
    database.initialize()
    with database.connect() as connection:
        connection.execute('INSERT INTO users (id, username_norm, password_hash) VALUES (?, ?, ?)',
                           (OWNER, 'offline-evaluation', '!'))
        connection.execute('INSERT INTO collections (id, user_id, name) VALUES (?, ?, ?)',
                           (COLLECTION, OWNER, 'Offline evaluation'))
    worker = ExtractionWorker(DocumentStore(database, isolated))
    worker.indices.vectors = VectorIndex(folder / 'chroma', hnsw_threads=HNSW_THREADS)
    worker.indices.embedder.directory = embeddings.model_directory(settings)
    worker.search.retriever.reranker.directory = reranker.model_directory(settings)
    worker.ask.verifier.model.directory = nli.model_directory(settings)
    return worker


def stage_source(store: DocumentStore, directory: Path, entry: dict) -> str:
    name, checksum = entry['filename'], entry['sha256']
    doc_id = str(uuid5(UUID(COLLECTION), f'{name}\n{checksum}'))
    folder = store.directory(OWNER, doc_id)
    folder.mkdir(parents=True)
    target = folder / 'original'
    shutil.copyfile(directory / name, target)
    if target.stat().st_size != entry['bytes'] or digest(target) != checksum:
        raise EvaluationError(f'{name} changed after the evaluation started.')
    kind, encoding = identify_file(target)
    if Path(name).suffix.lower() != f'.{kind}':
        raise EvaluationError(f'{name} has contents that do not match its extension.')
    with store.db.connect() as connection:
        connection.execute('''INSERT INTO documents (id, user_id, collection_id, filename, type,
                                  file_hash, stored_bytes, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded')''',
                           (doc_id, OWNER, COLLECTION, name, kind, checksum, entry['bytes']))
        connection.execute('''INSERT INTO jobs (id, user_id, collection_id, kind, document_ids, request_json)
                              VALUES (?, ?, ?, 'index', ?, ?)''',
                           (doc_id, OWNER, COLLECTION, json.dumps([doc_id]), json.dumps({'encoding': encoding})))
    return doc_id


def index_documents(worker: ExtractionWorker, directory: Path, files: list[dict]):
    elapsed = 0.0
    chunks, docs = 0, {}
    for index, entry in enumerate(files, 1):
        name = entry['filename']
        doc_id = stage_source(worker.store, directory, entry)
        started = perf_counter()
        worker.process(worker.claim())
        elapsed += perf_counter() - started
        status = worker.store.status(OWNER, doc_id)
        if status['status'] != 'ready':
            raise EvaluationError(f'{name} could not be indexed. {status["error"] or status["status"]}')
        docs[name] = doc_id
        chunks += status['total_chunks']
        if index % 10 == 0 or index == len(files):
            print(f'Indexed {index}/{len(files)} documents', flush=True)
    return docs, chunks, elapsed


def quote_span(text: str, quote: str) -> tuple[int, int]:
    literal = r'\s+'.join(re.escape(token) for token in quote.split())
    matches = re.finditer(f'(?=({literal}))', text)
    first = next(matches, None)
    if first is None:
        raise EvaluationError('Quote was not found in the extracted text. Check the filename, page and wording.')
    if next(matches, None) is not None:
        raise EvaluationError('Quote matches more than once. Include more surrounding words to make it unique.')
    return first.span(1)


def locate_gold(store: DocumentStore, questions, docs: dict[str, str]):
    by_location = defaultdict(list)
    for question in questions:
        for quote in question.quotes:
            by_location[quote.filename, quote.page].append((question.id, quote))
    gold = defaultdict(set)
    locations = []
    for (name, page), quotes in by_location.items():
        doc_id = docs[name]
        start = 0
        with store.full_text_path(OWNER, doc_id).open(encoding='utf-8', newline='') as source:
            if page is None:
                text = source.read()
            else:
                with store.db.connect() as connection:
                    start, end = connection.execute(
                        '''SELECT min(char_start), max(char_end) FROM segments
                           WHERE user_id = ? AND document_id = ? AND page = ?''', (OWNER, doc_id, page),
                    ).fetchone()
                if start is None:
                    raise EvaluationError(f'questions.csv line {quotes[0][1].line}: {name} page {page} has no extracted text.')
                # Text-mode seek offsets are byte cookies. Skip in character blocks to keep Unicode offsets exact.
                for offset in range(0, start, 65_536):
                    source.read(min(start - offset, 65_536))
                text = source.read(end - start)
        for question_id, quote in quotes:
            try:
                first, last = quote_span(text, quote.text)
            except EvaluationError as exc:
                raise EvaluationError(f'questions.csv line {quote.line} ({name}, page {page or "blank"}): {exc}') from exc
            span = SourceSpan(doc_id, start + first, start + last)
            if span in gold[question_id]:
                raise EvaluationError(f'questions.csv line {quote.line} repeats an evidence span for this question.')
            gold[question_id].add(span)
            locations.append({'question_id': question_id, 'annotation_line': quote.line, 'filename': name, 'page': page,
                              'char_start': span.char_start, 'char_end': span.char_end})
    return gold, sorted(locations, key=lambda row: row['annotation_line'])


def peak_working_set_mib() -> float:
    if sys.platform == 'win32':
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage',
                    'PagefileUsage', 'PeakPagefileUsage')]

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.argtypes = []
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        memory = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        memory.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / 1024**2

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == 'darwin' else 1024)


def search(worker: ExtractionWorker, scope: SearchScope, query: str, mode: str):
    hits = worker.search.retriever.rank(scope, query, mode, RANK_DEPTH)
    with worker.store.db.connect() as connection:
        chunks = scope.chunks(connection, [chunk_id for chunk_id, _ in hits])
    return [(chunks[chunk_id], score) for chunk_id, score in hits]


def search_suite(worker: ExtractionWorker, scope: SearchScope, questions, rank_file: Path | None):
    timed = []
    with rank_file.open('w', encoding='utf-8') if rank_file else nullcontext() as output:
        for mode in MODES:
            search(worker, scope, questions[0].text, mode)  # One untimed warmup per mode and corpus size.
            for question in questions:
                started = perf_counter()
                hits = search(worker, scope, question.text, mode)
                latency = (perf_counter() - started) * 1000
                timed.append({'mode': mode, 'question_id': question.id, 'latency_ms': latency})
                if output:
                    for rank, (row, score) in enumerate(hits, 1):
                        entry = {key: row[key] for key in ('filename', 'document_id', 'chunk_id', 'page_start',
                                                         'page_end', 'char_start', 'char_end')}
                        output.write(json.dumps({**entry, 'mode': mode, 'question_id': question.id,
                                                 'rank': rank, 'score': score}, allow_nan=False) + '\n')
    return timed


def score_search(questions, timings: list[dict], ranked: list[dict], gold):
    spans_by_query = defaultdict(list)
    for hit in ranked:
        span = SourceSpan(hit.pop('document_id'), hit['char_start'], hit['char_end'])
        expected = gold.get(hit['question_id'], set())
        hit['covers_gold'] = any(span.contains(item) for item in expected) if expected else None
        spans_by_query[hit['mode'], hit['question_id']].append(span)
    by_id = {question.id: question for question in questions}
    scored = []
    for timing in timings:
        mode, question_id = timing['mode'], timing['question_id']
        expected = gold.get(question_id, set())
        scored.append({**timing, 'answerable': by_id[question_id].answerable, 'gold_count': len(expected),
                       **retrieval(spans_by_query[mode, question_id], expected)})
    return scored


def nli_predictions(worker: ExtractionWorker, pairs):
    model = worker.ask.verifier.model
    for batch_start in range(0, len(pairs), nli.BATCH_SIZE):
        batch = pairs[batch_start:batch_start + nli.BATCH_SIZE]
        scores = model.predict([(pair.evidence, pair.claim) for pair in batch])
        for pair, result in zip(batch, scores, strict=True):
            if result is None:
                raise EvaluationError(f'claims.csv line {pair.line} exceeds the NLI token limit. Shorten the pair.')
            yield {'annotation_line': pair.line, 'true_label': pair.label,
                   'predicted_label': classify(result, worker.store.settings), **result}


def refusals(worker: ExtractionWorker, questions):
    for mode in MODES:
        for question in questions:
            if question.answerable:
                continue
            job_id = worker.ask.submit(OWNER, COLLECTION, None, question.text, mode)
            worker.ask.process(worker.claim())
            result = worker.ask.result(OWNER, job_id)
            yield {'mode': mode, 'question_id': question.id, 'refused': result['abstained'],
                   'generation_called': result['model'] is not None, 'latency_ms': result['timings']['total_ms']}


def run(spec: dict) -> dict:
    from .run import fingerprint, settings_record

    settings = load_settings()
    if fingerprint(settings_record(settings)) != spec['settings_digest']:
        raise EvaluationError('Evaluation settings changed after the evaluation started.')
    labels = [Path(spec[key]) for key in ('questions', 'claims')]
    questions = read_questions(labels[0])
    claims = read_claims(labels[1]) if spec['quality'] else []
    if [digest(path) for path in labels] != spec['label_digests']:
        raise EvaluationError('The hand-labelled CSVs changed after the evaluation started.')
    worker = open_worker(settings, Path(spec['folder']))
    files = spec['files']
    docs, chunks, elapsed = index_documents(worker, Path(spec['documents']), files)
    with worker.store.db.connect() as connection:
        scope = SearchScope.freeze(connection, OWNER, COLLECTION, None)
    output = {'documents': len(files), 'chunks': chunks, 'corpus_bytes': sum(file['bytes'] for file in files),
              'indexing_seconds': elapsed}
    rank_file = Path(spec['folder']) / 'ranks.jsonl' if spec['quality'] else None
    output['search'] = search_suite(worker, scope, questions, rank_file)
    output['peak_working_set_mib'] = peak_working_set_mib()
    if rank_file:
        gold, output['gold_locations'] = locate_gold(worker.store, questions, docs)
        with rank_file.open(encoding='utf-8') as source:
            ranked = [json.loads(line) for line in source]
        output['retrieval'] = score_search(questions, output['search'], ranked, gold)
        output['ranks'] = ranked
        print('Scoring hand-labelled claim–evidence pairs', flush=True)
        output['nli'] = list(nli_predictions(worker, claims))
        print('Checking refusals through the local answer pipeline', flush=True)
        output['refusals'] = list(refusals(worker, questions))
    return output


if __name__ == '__main__':
    try:
        control = Path(sys.argv[1])
        result = run(json.loads(control.read_text(encoding='utf-8')))
        control.with_suffix('.result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'Evaluation workload failed. {exc}', file=sys.stderr)
        sys.exit(1)
