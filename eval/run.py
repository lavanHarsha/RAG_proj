import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .inputs import EvaluationError, corpus, digest, read_claims, read_questions
from .metrics import HNSW_THREADS, RANK_DEPTH, RETRIEVAL_METRICS, TOP_K

ROOT = Path(__file__).resolve().parent
SCALES = (10, 50, 100)
PUBLIC_SETTINGS = (
    'llm_provider', 'ollama_model', 'ollama_context_window', 'ollama_max_output_tokens', 'ollama_timeout_seconds',
    'embedding_model', 'reranker_model', 'nli_model', 'nli_entailment_threshold', 'nli_contradiction_threshold',
    'chunk_size', 'chunk_overlap', 'embedding_batch_size', 'top_k', 'ask_min_relevance', 'max_file_mb',
)


def settings_record(settings) -> dict:
    from backend.generation.ollama import TEMPERATURE
    from backend.indexing import embeddings
    from backend.retrieval import reranker
    from backend.retrieval.search import CANDIDATE_LIMIT, RRF_CONSTANT
    from backend.verification import nli

    models = (('embedding', embeddings), ('reranker', reranker), ('nli', nli))
    for name, model in models:
        directory = model.model_directory(settings)
        missing = [file for file in model.MODEL_FILES if not (directory / file).is_file()]
        if missing:
            raise EvaluationError(f'Missing {name} model files in {directory}: {", ".join(missing)}.')
    return {
        **{key: getattr(settings, key) for key in PUBLIC_SETTINGS},
        **{f'{name}_revision': module.MODEL_REVISION for name, module in models},
        'onnx_device': 'CPU', 'ollama_temperature': TEMPERATURE, 'capacity_sizes': SCALES,
        'metric_k': TOP_K, 'mrr_rank_depth': RANK_DEPTH, 'candidate_limit': CANDIDATE_LIMIT,
        'rrf_constant': RRF_CONSTANT, 'chroma_distance': 'cosine', 'hnsw_threads': HNSW_THREADS,
        'python_hash_seed': '0', 'warmup_queries_per_mode': 1,
        'cpu': os.environ.get('PROCESSOR_IDENTIFIER') or platform.processor() or platform.machine(),
        'logical_cpus': os.cpu_count(), 'platform': platform.platform(), 'python': platform.python_version(),
        'versions': {name: importlib.metadata.version(name) for name in
                     ('chromadb', 'numpy', 'onnxruntime', 'rank-bm25', 'tokenizers', 'pymupdf', 'python-docx', 'matplotlib')},
    }


def workload(temp: Path, spec: dict, files: list[dict], quality: bool) -> dict:
    # A fresh process resets the OS working-set high-water mark and frees Chroma handles on Windows.
    print(f'Running the {len(files)}-document workload' + (' and scoring the labelled data' if quality else ''), flush=True)
    env = {**os.environ, 'PYTHONHASHSEED': '0', 'PYTHONIOENCODING': 'utf-8'}
    with tempfile.TemporaryDirectory(prefix=f'docs-{len(files)}-', dir=temp) as directory:
        folder = Path(directory)
        control = folder / 'request.json'
        request = {**spec, 'folder': str(folder / 'index'), 'files': files, 'quality': quality}
        control.write_text(json.dumps(request, ensure_ascii=False), encoding='utf-8')
        process = subprocess.run([sys.executable, '-m', 'eval.workload', str(control)], cwd=ROOT.parent, env=env)
        if process.returncode:
            raise EvaluationError(f'The {len(files)}-document workload exited with status {process.returncode}.')
        return json.loads(control.with_suffix('.result.json').read_text(encoding='utf-8'))


def fingerprint(provenance: dict) -> str:
    payload = json.dumps(provenance, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def stable_retrieval(rows: list[dict]) -> list[dict]:
    columns = ('mode', 'question_id', *RETRIEVAL_METRICS)
    return [{key: row[key] for key in columns} for row in rows if row['answerable']]


def run(args) -> Path:
    question_path, claim_path = args.questions.resolve(), args.claims.resolve()
    missing = [str(path) for path in (question_path, claim_path) if not path.is_file()]
    if missing:
        raise EvaluationError(f'Missing hand-labelled CSV file(s): {", ".join(missing)}. See eval/protocol.md.')
    digests = [digest(path) for path in (question_path, claim_path)]
    questions, claims = read_questions(question_path), read_claims(claim_path)
    if [digest(path) for path in (question_path, claim_path)] != digests:
        raise EvaluationError('The hand-labelled CSVs changed while they were being read.')

    from backend.config import load_settings

    settings = load_settings()
    source_dir = args.documents.resolve()
    files = corpus(source_dir, questions, settings.max_file_bytes)
    configured = settings_record(settings)
    if settings.llm_provider != 'ollama' and any(not question.answerable for question in questions):
        raise EvaluationError('Set LLM_PROVIDER=ollama in .env to evaluate refusals with the local answer pipeline.')

    spec = {'questions': str(question_path), 'claims': str(claim_path), 'label_digests': digests,
            'documents': str(source_dir), 'settings_digest': fingerprint(configured)}
    provenance = {'settings': configured, 'questions_sha256': digests[0], 'claims_sha256': digests[1], 'files': files}
    key = fingerprint(provenance)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    baseline = output / f'retrieval-{key}.json'

    with tempfile.TemporaryDirectory(prefix='.work-', dir=output) as directory:
        temp = Path(directory)
        os.environ.setdefault('MPLCONFIGDIR', str(temp / 'matplotlib'))
        from .report import write_report

        full = workload(temp, spec, files, quality=True)
        scores = stable_retrieval(full['retrieval'])
        if baseline.is_file() and json.loads(baseline.read_text(encoding='utf-8')) != scores:
            raise EvaluationError('Retrieval scores differ from the previous run with these inputs and settings.')
        repeating = baseline.is_file() and bool(scores)
        batches = [full if count == len(files) else workload(temp, spec, files[:count], quality=False) for count in SCALES]
        report = temp / 'report'
        report.mkdir()
        write_report(report, full, batches, provenance, key, len(questions), len(claims), repeating)
        run_name = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
        destination = output / run_name
        shutil.move(report, destination)
        if not baseline.is_file():
            pending = temp / 'baseline.json'
            pending.write_text(json.dumps(scores, allow_nan=False), encoding='utf-8')
            pending.replace(baseline)

    if repeating:
        print('Retrieval scores match the previous run with the same inputs and settings.')
    return destination / 'report.md'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Evaluate the local RAG pipeline using hand-labelled CSVs.')
    parser.add_argument('--questions', type=Path, default=ROOT / 'questions.csv')
    parser.add_argument('--claims', type=Path, default=ROOT / 'claims.csv')
    parser.add_argument('--documents', type=Path, default=ROOT / 'documents')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    try:
        report = run(parser.parse_args(argv))
    except (OSError, ValueError, ImportError) as exc:
        print(f'Evaluation failed. {exc}', file=sys.stderr)
        return 1
    print(f'Report saved to {report}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
