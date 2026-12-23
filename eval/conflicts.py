import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .inputs import EvaluationError, digest, rows
from .metrics import fraction

COLUMNS = ('aspect', 'left_evidence', 'right_evidence', 'left_context', 'right_context', 'true_conflict')
ROOT = Path(__file__).resolve().parent


def annotations(path: Path):
    if not path.is_file():
        raise EvaluationError(f'Missing hand-labelled CSV {path}. See eval/protocol.md.')
    checksum = digest(path)
    cases = []
    for line, row in rows(path, COLUMNS):
        if not all(row[key] for key in COLUMNS[:3]) or row['true_conflict'].casefold() not in {'true', 'false'}:
            raise EvaluationError(f'{path}:{line} needs an aspect, both evidence quotes and true or false.')
        row['true_conflict'] = row['true_conflict'].casefold() == 'true'
        cases.append((line, row))
    if digest(path) != checksum:
        raise EvaluationError('The conflict CSV changed while it was being read.')
    return cases, checksum


def metrics(pairs):
    counts = dict.fromkeys(('tp', 'fp', 'fn', 'tn'), 0)
    for actual, predicted in pairs:
        counts[('t' if actual == predicted else 'f') + ('p' if predicted else 'n')] += 1
    tp, fp, fn, tn = (counts[key] for key in ('tp', 'fp', 'fn', 'tn'))
    return {**counts, 'cases': tp + fp + fn + tn, 'precision': fraction(tp, tp + fp),
            'recall': fraction(tp, tp + fn), 'f1': fraction(2 * tp, 2 * tp + fp + fn)}


def score(cases, model, settings):
    from backend.verification.conflicts import compare_passages

    predictions = []
    for line, row in cases:
        decision = compare_passages(model, settings, *(row[key] for key in COLUMNS[1:5]))
        predictions.append({'annotation_line': line, 'true_conflict': row['true_conflict'],
                            'predicted_conflict': decision.status == 'possible_conflict', **asdict(decision)})
    return predictions


def run(path: Path, output: Path) -> Path:
    cases, checksum = annotations(path)

    from backend.config import load_settings
    from backend.verification.nli import MODEL_REVISION, NliModel, model_directory

    settings = load_settings()
    predictions = score(cases, NliModel(model_directory(settings)), settings)
    summary = metrics((row['true_conflict'], row['predicted_conflict']) for row in predictions)
    folder = output / datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True)
    with (folder / 'conflict_predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    (folder / 'settings.json').write_text(json.dumps({
        'conflicts_sha256': checksum, 'nli_model': settings.nli_model, 'nli_revision': MODEL_REVISION,
        'nli_contradiction_threshold': settings.nli_contradiction_threshold, 'metrics': summary,
    }, indent=2) + '\n', encoding='utf-8')
    display = lambda value: 'undefined' if value is None else f'{value:.3f}'
    missed = [str(row['annotation_line']) for row in predictions if row['true_conflict'] and not row['predicted_conflict']]
    spurious = [str(row['annotation_line']) for row in predictions if not row['true_conflict'] and row['predicted_conflict']]
    report = folder / 'report.md'
    report.write_text('\n'.join([
        '# Local conflict evaluation', '', f'Hand-labelled passage pairs scored · {summary["cases"]}', '',
        '| Precision | Recall | F1 |', '| --- | --- | --- |',
        '| ' + ' | '.join(display(summary[key]) for key in ('precision', 'recall', 'f1')) + ' |', '',
        '| Hand label | Flagged | Unflagged |', '| --- | --- | --- |',
        f'| Conflict | {summary["tp"]} | {summary["fn"]} |',
        f'| No conflict | {summary["fp"]} | {summary["tn"]} |', '',
        f'Missed flags on CSV lines {", ".join(missed)}.' if missed else 'No missed flags.',
        f'False flags on CSV lines {", ".join(spurious)}.' if spurious else 'No false flags.', '',
        'Both passages are supplied by the annotator. These measurements cover the conflict decision on labelled evidence pairs.', '',
        '[Per-pair predictions](conflict_predictions.csv) · [Settings and data fingerprint](settings.json)', '',
    ]), encoding='utf-8')
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Score conflict flags on hand-labelled source pairs.')
    parser.add_argument('--conflicts', type=Path, default=ROOT / 'conflicts.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'conflicts')
    args = parser.parse_args(argv)
    try:
        report = run(args.conflicts.resolve(), args.output.resolve())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'Conflict evaluation failed. {exc}', file=sys.stderr)
        return 1
    print(f'Report saved to {report}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
