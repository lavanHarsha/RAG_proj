import csv
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from .inputs import LABELS
from .metrics import MODES, RETRIEVAL_METRICS, average, classification, fraction

METRIC_NAMES = ('Precision@5', 'Recall@5', 'MRR', 'nDCG@5')
COLORS = ('#267369', '#496bb2', '#b46c2d', '#875190')


def write_csv(path: Path, columns, rows) -> None:
    def cell(value):
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
            return "'" + value
        return value

    with path.open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows([cell(row[key]) for key in columns] for row in rows)


def summaries(full: dict, batches: list[dict]):
    retrieval_rows, refusal_rows, benchmark_rows, benchmark_queries = [], [], [], []
    for mode in MODES:
        retrieved = [row for row in full['retrieval'] if row['mode'] == mode]
        eligible = [row for row in full['refusals'] if row['mode'] == mode]
        refused = sum(row['refused'] for row in eligible)
        refusal_rows.append({'mode': mode, 'unanswerable': len(eligible), 'correctly_refused': refused,
                             'refusal_rate': fraction(refused, len(eligible))})
        retrieval_rows.append({'mode': mode, 'answerable_questions': sum(row['answerable'] for row in retrieved),
                               'timed_questions': len(retrieved),
                               **{metric: average(row[metric] for row in retrieved) for metric in RETRIEVAL_METRICS},
                               'average_latency_ms': average(row['latency_ms'] for row in retrieved)})

    for batch in batches:
        for mode in MODES:
            timed = [row for row in batch['search'] if row['mode'] == mode]
            latency = [row['latency_ms'] for row in timed]
            benchmark_queries.extend({'documents': batch['documents'], **row} for row in timed)
            benchmark_rows.append({
                **{key: batch[key] for key in ('documents', 'chunks', 'corpus_bytes', 'indexing_seconds', 'peak_working_set_mib')},
                'mode': mode, 'timed_questions': len(timed), 'average_search_ms': average(latency),
                'median_search_ms': median(latency), 'p95_search_ms': sorted(latency)[(95 * len(latency) + 99) // 100 - 1],
            })
    return retrieval_rows, refusal_rows, benchmark_rows, benchmark_queries


def plots(folder: Path, retrieval_rows, benchmark_rows, matrix):
    def save(figure, name):
        figure.savefig(folder / name, dpi=160)
        plt.close(figure)

    fig, axis = plt.subplots(figsize=(9, 4), layout='constrained')
    if any(row['answerable_questions'] for row in retrieval_rows):
        for index, (metric, name, color) in enumerate(zip(RETRIEVAL_METRICS, METRIC_NAMES, COLORS, strict=True)):
            axis.bar([x + (index - 1.5) * .18 for x in range(len(MODES))],
                     [row[metric] for row in retrieval_rows], .18, color=color, label=name)
        axis.set_xticks(range(len(MODES)), MODES)
        axis.legend(ncols=4, loc='upper center', bbox_to_anchor=(.5, -.12), frameon=False)
    else:
        axis.text(.5, .5, 'No answerable questions', ha='center', transform=axis.transAxes)
        axis.set_xticks([])
    axis.set(title='Retrieval quality', ylabel='Score', ylim=(0, 1))
    axis.grid(axis='y', alpha=.25)
    axis.set_axisbelow(True)
    save(fig, 'retrieval.png')

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    for index, (mode, color) in enumerate(zip(MODES, COLORS, strict=True)):
        subset = [row for row in benchmark_rows if row['mode'] == mode]
        sizes = [row['documents'] for row in subset]
        axes[1].plot(sizes, [row['average_search_ms'] for row in subset], 'o-', color=color, label=mode)
        if index == 0:
            axes[0].plot(sizes, [row['indexing_seconds'] for row in subset], 'o-', color=COLORS[0])
            axes[2].plot(sizes, [row['peak_working_set_mib'] for row in subset], 'o-', color=COLORS[0])
    for axis, title, ylabel in zip(axes, ('Indexing', 'Search', 'Peak working set'), ('Seconds', 'Milliseconds', 'MiB'), strict=True):
        axis.set(title=title, xlabel='Documents', ylabel=ylabel, xticks=sizes, ylim=(0, None))
        axis.grid(alpha=.25)
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, 'capacity.png')

    fig, axis = plt.subplots(figsize=(7, 4.5), layout='constrained')
    counts = [[matrix[actual][prediction] for prediction in LABELS] for actual in LABELS]
    axis.imshow(counts, cmap='Blues', vmin=0, vmax=max(max(map(max, counts)), 1))
    for i, row in enumerate(counts):
        for j, count in enumerate(row):
            axis.text(j, i, str(count), ha='center', va='center', color='black',
                      bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85, 'pad': 3})
    axis.set(title='NLI confusion matrix', xlabel='Predicted label', ylabel='Hand label')
    axis.set_xticks(range(len(LABELS)), LABELS, rotation=20, ha='right')
    axis.set_yticks(range(len(LABELS)), LABELS)
    save(fig, 'nli_confusion.png')


def display(value) -> str:
    return 'undefined' if value is None else f'{value:.3f}'


def md_row(*cells) -> str:
    return '| ' + ' | '.join(map(str, cells)) + ' |'


def write_report(folder: Path, full: dict, batches: list[dict], provenance: dict, fingerprint: str,
                 question_count: int, claim_count: int, repeating: bool) -> None:
    retrieval_rows, refusal_rows, benchmark_rows, benchmark_queries = summaries(full, batches)
    accuracy, classes, matrix = classification((row['true_label'], row['predicted_label']) for row in full['nli'])
    tables = {
        'retrieval_summary': (tuple(retrieval_rows[0]), retrieval_rows),
        'retrieval_questions': (('mode', 'question_id', 'answerable', 'gold_count', *RETRIEVAL_METRICS, 'latency_ms'), full['retrieval']),
        'retrieval_ranks': (('mode', 'question_id', 'rank', 'filename', 'chunk_id', 'page_start', 'page_end',
                             'char_start', 'char_end', 'score', 'covers_gold'), full['ranks']),
        'gold_locations': (('question_id', 'annotation_line', 'filename', 'page', 'char_start', 'char_end'), full['gold_locations']),
        'nli_predictions': (('annotation_line', 'true_label', 'predicted_label', 'entailment', 'contradiction', 'neutral'), full['nli']),
        'nli_summary': (('accuracy', 'pairs'), [{'accuracy': accuracy, 'pairs': claim_count}]),
        'nli_per_class': (tuple(classes[0]), classes),
        'nli_confusion': (('true_label', *LABELS), [{'true_label': label, **matrix[label]} for label in LABELS]),
        'refusal_summary': (tuple(refusal_rows[0]), refusal_rows),
        'refusal_questions': (('mode', 'question_id', 'refused', 'generation_called', 'latency_ms'), full['refusals']),
        'capacity': (tuple(benchmark_rows[0]), benchmark_rows),
        'capacity_search': (('documents', 'mode', 'question_id', 'latency_ms'), benchmark_queries),
        'corpus': (('filename', 'bytes', 'sha256'), provenance['files']),
    }
    for name, (columns, rows) in tables.items():
        write_csv(folder / f'{name}.csv', columns, rows)
    metadata = {key: value for key, value in provenance.items() if key != 'files'}
    (folder / 'settings.json').write_text(json.dumps({**metadata, 'fingerprint': fingerprint}, indent=2) + '\n', encoding='utf-8')
    plots(folder, retrieval_rows, benchmark_rows, matrix)

    settings = provenance['settings']
    search_by_size = {(row['documents'], row['mode']): row['average_search_ms'] for row in benchmark_rows}
    lines = [
        '# Local RAG evaluation', '',
        f'{full["documents"]} documents, {question_count} unique questions and {claim_count} hand-labelled claim–evidence pairs.',
        f'Run fingerprint `{fingerprint}`. [Settings and model revisions](settings.json) · [File hashes](corpus.csv)', '',
        f'Chunk size **{settings["chunk_size"]} tokens**, overlap **{settings["chunk_overlap"]} tokens**. '
        f'NLI thresholds **{settings["nli_entailment_threshold"]}** for support and '
        f'**{settings["nli_contradiction_threshold"]}** for contradiction. '
        f'Local answer model `{settings["ollama_model"]}` with relevance cutoff `{settings["ask_min_relevance"]}`.', '',
        '## Retrieval', '',
        md_row('Mode', 'Answerable questions', *METRIC_NAMES, 'Mean search (ms)'),
        md_row(*(['---'] * 7)),
        *(md_row(row['mode'], row['answerable_questions'], *(display(row[key]) for key in RETRIEVAL_METRICS),
                 display(row['average_latency_ms'])) for row in retrieval_rows), '',
        'MRR uses up to 20 ranks. Quality averages use answerable questions only. Mean search latency includes all queries.',
        'A retrieved chunk must cover the entire labelled quote in its source. Repeated coverage earns no additional credit.',
        ('Per-question retrieval metrics match the previous run with these inputs and settings.' if repeating else
         'The runner checks per-question retrieval metrics against this run on a repeat with identical inputs and settings.'
         if any(row['answerable_questions'] for row in retrieval_rows) else 'There were no labelled answerable questions to compare.'), '',
        '![Retrieval quality](retrieval.png)', '',
        '## NLI', '',
        f'Accuracy **{display(accuracy)}** across {claim_count} pairs. Each hand-labelled evidence passage is the premise.', '',
        md_row('Class', 'True count', 'Predicted count', 'Precision', 'Recall'), md_row(*(['---'] * 5)),
        *(md_row(row['label'], row['true_count'], row['predicted_count'], display(row['precision']), display(row['recall']))
          for row in classes), '',
        '![Confusion matrix with hand labels on rows](nli_confusion.png)', '',
        '## Refusals', '',
        md_row('Mode', 'Unanswerable questions', 'Correct refusals', 'Rate'), md_row(*(['---'] * 4)),
        *(md_row(row['mode'], row['unanswerable'], row['correctly_refused'], display(row['refusal_rate'])) for row in refusal_rows), '',
        'A correct refusal is an abstention from the normal `/ask` pipeline on a question you marked unanswerable.', '',
        '## Capacity', '',
        'Search columns show mean milliseconds per question.', '',
        md_row('Documents', 'Chunks', 'Indexing (s)', 'Peak working set (MiB)', *MODES), md_row(*(['---'] * 8)),
        *(md_row(row['documents'], row['chunks'], display(row['indexing_seconds']), display(row['peak_working_set_mib']),
                 *(display(search_by_size[row['documents'], mode]) for mode in MODES))
          for row in benchmark_rows if row['mode'] == MODES[0]), '',
        'Indexing covers extraction through ready status and includes first embedding model use. It excludes file staging.',
        'Search timings use one warmup per mode and exclude HTTP and queue wait. Peak memory is the indexing and search process high-water mark, including native model allocations.',
        'Ollama and standalone NLI scoring are outside the capacity timings and memory measurement.', '',
        '![Indexing time, search time and peak memory](capacity.png)', '',
        '[Capacity measurements and search timings](capacity.csv) · [Per-question scores](retrieval_questions.csv) · [Returned ranks](retrieval_ranks.csv) · [Resolved quotes](gold_locations.csv)', '',
    ]
    (folder / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
