import csv
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


class EvaluationError(ValueError):
    pass


QUESTION_COLUMNS = ('question', 'relevant_document', 'page', 'quoted_evidence', 'answerable')
CLAIM_COLUMNS = ('claim', 'evidence', 'true_label')
LABELS = ('SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT')
FILE_TYPES = {'.pdf', '.docx', '.txt'}


@dataclass(frozen=True)
class Quote:
    filename: str
    page: int | None
    text: str
    line: int


@dataclass
class Question:
    id: int
    text: str
    answerable: bool
    quotes: list[Quote] = field(default_factory=list)


@dataclass(frozen=True)
class ClaimPair:
    line: int
    claim: str
    evidence: str
    label: str


def rows(path: Path, columns: tuple[str, ...]):
    try:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            if len(reader.fieldnames or ()) != len(columns) or set(reader.fieldnames or ()) != set(columns):
                raise EvaluationError(f'{path} requires columns {", ".join(columns)}.')
            found = False
            for row in reader:
                found = True
                if None in row or any(value is None for value in row.values()):
                    raise EvaluationError(f'{path}:{reader.line_num} has the wrong number of fields.')
                yield reader.line_num, {name: value.strip() for name, value in row.items()}
            if not found:
                raise EvaluationError(f'{path} has no hand-labelled rows.')
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EvaluationError(f'Cannot read {path} as UTF-8 CSV. {exc}') from exc


def read_questions(path: Path) -> list[Question]:
    questions = {}
    for line, row in rows(path, QUESTION_COLUMNS):
        text, flag = row['question'], row['answerable'].casefold()
        if not 1 <= len(text) <= 2000 or flag not in {'true', 'false'}:
            raise EvaluationError(f'{path}:{line} needs a question of 1–2000 characters and true or false.')
        answerable = flag == 'true'
        if text not in questions:
            questions[text] = Question(line, text, answerable)
        question = questions[text]
        if question.answerable != answerable:
            raise EvaluationError(f'{path}:{line} gives this question conflicting answerability labels.')
        filename, page, quote = (row[key] for key in ('relevant_document', 'page', 'quoted_evidence'))
        if not answerable:
            if filename or page or quote or question.id != line:
                raise EvaluationError(f'{path}:{line} needs one row with blank evidence fields for an unanswerable question.')
            continue
        suffix = Path(filename).suffix.casefold()
        if not quote or suffix not in FILE_TYPES or '/' in filename or '\\' in filename:
            raise EvaluationError(f'{path}:{line} needs a corpus filename and an evidence quote.')
        if suffix == '.pdf' and not re.fullmatch(r'[1-9][0-9]{0,8}', page):
            raise EvaluationError(f'{path}:{line} needs a 1-based PDF page number.')
        if suffix != '.pdf' and page:
            raise EvaluationError(f'{path}:{line} must leave page blank for DOCX or TXT.')
        question.quotes.append(Quote(filename, int(page) if page else None, quote, line))
    return list(questions.values())


def read_claims(path: Path) -> list[ClaimPair]:
    claims = []
    seen = set()
    for line, row in rows(path, CLAIM_COLUMNS):
        claim, evidence, label = row['claim'], row['evidence'], row['true_label'].upper()
        if not claim or not evidence or label not in LABELS:
            raise EvaluationError(f'{path}:{line} needs a claim, evidence and one of {", ".join(LABELS)}.')
        pair = (claim, evidence)
        if pair in seen:
            raise EvaluationError(f'{path}:{line} repeats a claim–evidence pair.')
        seen.add(pair)
        claims.append(ClaimPair(line, claim, evidence, label))
    return claims


def digest(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def corpus(directory: Path, questions: list[Question], max_bytes: int) -> list[dict]:
    if not directory.is_dir():
        raise EvaluationError(f'Missing document folder {directory}. Add your PDF, DOCX and TXT files.')
    paths = sorted((path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in FILE_TYPES),
                   key=lambda path: (path.name.casefold(), path.name))
    missing = sorted({quote.filename for question in questions for quote in question.quotes} - {path.name for path in paths})
    if missing:
        raise EvaluationError(f'Documents named in questions.csv are missing from {directory}: {", ".join(missing)}.')
    if len(paths) < 100:
        raise EvaluationError(f'The 100-document benchmark requires at least 100 source files. Found {len(paths)} in {directory}.')

    files = []
    known = {}
    for path in paths:
        size = path.stat().st_size
        if not 0 < size <= max_bytes:
            raise EvaluationError(f'{path} is empty or exceeds the configured file size limit.')
        checksum = digest(path)
        if checksum in known:
            raise EvaluationError(f'{path.name} and {known[checksum]} have identical contents. Use distinct documents.')
        known[checksum] = path.name
        files.append({'filename': path.name, 'bytes': size, 'sha256': checksum})
    return files
