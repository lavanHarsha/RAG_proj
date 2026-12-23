import codecs
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import pymupdf
from docx import Document
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph

PDF_HEADER = re.compile(rb"(?m)^%PDF-\d\.\d(?:[\r\n]|$)")
TEXT_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]")
DOCX_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)
ZIP_MANIFEST = "[Content_Types].xml"
MAX_DOCX_EXPANDED_BYTES = 256 * 1024**2
MAX_TXT_LINE_CHARS = 1_000_000


class UnsupportedFile(ValueError):
    pass


class ExtractionError(ValueError):
    pass


@dataclass(frozen=True)
class SourceSegment:
    text: str
    page: int | None = None
    heading: str | None = None
    paragraph_no: int | None = None
    line_start: int | None = None
    line_end: int | None = None


@dataclass(frozen=True)
class ExtractionBatch:
    segments: tuple[SourceSegment, ...]
    processed: int
    total: int | None = None


def identify_file(path: Path) -> tuple[str, str | None]:
    with path.open("rb") as source:
        header = source.read(1024)
    if PDF_HEADER.search(header):
        return "pdf", None
    if header.startswith(b"PK\x03\x04"):
        validate_docx(path)
        return "docx", None
    if header.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise UnsupportedFile("Save the text file as UTF-8 and upload it again.")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            validate_text(path, encoding)
        except UnicodeDecodeError:
            continue
        return "txt", encoding
    raise UnsupportedFile("Upload a text-based PDF, a DOCX document, or a UTF-8 text file.")


def validate_text(path: Path, encoding: str) -> None:
    decoder = codecs.getincrementaldecoder(encoding)()
    with path.open("rb") as source:
        while data := source.read(1024 * 1024):
            if TEXT_CONTROLS.search(decoder.decode(data)):
                raise UnsupportedFile("The file contains binary data. Upload a PDF, DOCX, or TXT file.")
        decoder.decode(b"", final=True)


def validate_docx(path: Path) -> None:
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if (
                len(entries) > 4096
                or sum(entry.file_size for entry in entries) > MAX_DOCX_EXPANDED_BYTES
                or any(entry.flag_bits & 1 for entry in entries)
            ):
                raise UnsupportedFile("The DOCX is encrypted or exceeds the expanded size limit.")
            if archive.getinfo(ZIP_MANIFEST).file_size > 256 * 1024:
                raise UnsupportedFile("The DOCX manifest exceeds the supported size.")
            manifest = archive.read(ZIP_MANIFEST)
            if b"<!DOCTYPE" in manifest.upper():
                raise UnsupportedFile("The DOCX manifest contains an unsupported document type declaration.")
            root = ElementTree.fromstring(manifest)
            names = set(archive.namelist())
            if any(
                entry.get("ContentType") == DOCX_CONTENT_TYPE
                and entry.get("PartName", "").lstrip("/") in names
                for entry in root
            ):
                return
    except (BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise UnsupportedFile("The file is not a readable DOCX document.") from exc
    raise UnsupportedFile("This archive does not contain a DOCX document.")


def extract_batches(path: Path, kind: str, encoding: str | None) -> Iterator[ExtractionBatch]:
    if kind == "pdf":
        yield from pdf_batches(path)
    elif kind == "docx":
        yield from docx_batches(path)
    else:
        yield from txt_batches(path, encoding or "utf-8-sig")


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def pdf_batches(path: Path) -> Iterator[ExtractionBatch]:
    try:
        with pymupdf.open(path, filetype="pdf") as document:
            if document.needs_pass or document.is_encrypted or document.metadata.get("encryption"):
                raise ExtractionError("This PDF is encrypted. Upload an unencrypted copy.")
            for index, page in enumerate(document, 1):
                text = read_pdf_page(page)
                segments = (SourceSegment(text, page=index),) if text.strip() else ()
                if index % 12 == 0:
                    pymupdf.TOOLS.store_shrink(100)
                yield ExtractionBatch(segments, index, len(document))
    finally:
        pymupdf.TOOLS.store_shrink(100)


@dataclass(frozen=True)
class PdfLine:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


def read_pdf_page(page: pymupdf.Page) -> str:
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    lines = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            text = "".join(span["text"] for span in line["spans"])
            if text.strip():
                lines.append(PdfLine(*line["bbox"], text))
    if not lines:
        return ""

    center = page.cropbox.width / 2
    left = [line for line in lines if line.x1 <= center]
    right = [line for line in lines if line.x0 >= center]
    if not left or not right:
        return "\n".join(line.text for line in sorted(lines, key=lambda line: (line.y0, line.x0)))
    overlap = min(max(line.y1 for line in left), max(line.y1 for line in right)) - max(
        min(line.y0 for line in left), min(line.y0 for line in right)
    )
    if overlap <= 0:
        return "\n".join(line.text for line in sorted(lines, key=lambda line: (line.y0, line.x0)))

    # A line crossing the gutter divides the page into separate reading bands.
    spanning = sorted(
        (line for line in lines if line.x0 < center < line.x1),
        key=lambda line: line.y0,
    )
    column_lines = sorted(left + right, key=lambda line: (line.y0, line.x0))
    ordered = []
    start = 0
    for divider in [*spanning, None]:
        end = start
        while end < len(column_lines) and (divider is None or column_lines[end].y0 < divider.y0):
            end += 1
        ordered.extend(sorted(column_lines[start:end], key=lambda line: (line.x0 >= center, line.y0, line.x0)))
        if divider is not None:
            ordered.append(divider)
        start = end
    return "\n".join(line.text for line in ordered)


def docx_paragraphs(container) -> Iterator[Paragraph]:
    for block in container.iter_inner_content():
        if isinstance(block, Paragraph):
            yield block
        elif isinstance(block, Table):
            for row in block.rows:
                # Walk physical cells so merged cells are visited only once.
                for cell in row._tr.tc_lst:
                    yield from docx_paragraphs(_Cell(cell, block))


def docx_batches(path: Path) -> Iterator[ExtractionBatch]:
    document = Document(str(path))
    heading = None
    segments = []
    number = 0
    for number, paragraph in enumerate(docx_paragraphs(document), 1):
        text = normalize_newlines(paragraph.text)
        if text.strip():
            if re.fullmatch(r"Heading\s*[1-9]", paragraph.style.style_id, re.IGNORECASE):
                heading = text
            segments.append(SourceSegment(text, heading=heading, paragraph_no=number))
        if number % 50 == 0:
            yield ExtractionBatch(tuple(segments), number)
            segments.clear()
    yield ExtractionBatch(tuple(segments), number, number)


def txt_batches(path: Path, encoding: str) -> Iterator[ExtractionBatch]:
    with path.open("r", encoding=encoding, newline=None) as source:
        lines = []
        count = 0
        first = 1
        chars = 0
        while line := source.readline(MAX_TXT_LINE_CHARS + 1):
            if len(line) > MAX_TXT_LINE_CHARS:
                raise ExtractionError("A text line exceeds one million characters. Split the long line and retry.")
            count += 1
            lines.append(line)
            chars += len(line)
            if chars >= 64 * 1024 or len(lines) == 128:
                yield ExtractionBatch(
                    (SourceSegment("".join(lines), line_start=first, line_end=count),), count
                )
                lines.clear()
                chars = 0
                first = count + 1
        tail = (SourceSegment("".join(lines), line_start=first, line_end=count),) if lines else ()
        yield ExtractionBatch(tail, count, count)
