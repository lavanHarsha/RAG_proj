import hashlib
import re
import shutil
from collections.abc import AsyncIterator, Callable
from pathlib import Path, PureWindowsPath
from typing import BinaryIO
from uuid import uuid4

from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.concurrency import run_in_threadpool

from ..storage.documents import DocumentError, DocumentStore
from .extract import UnsupportedFile, identify_file

PART_HEADER_LIMIT = 16 * 1024
DISK_CHECK_INTERVAL = 4 * 1024**2
DISK_HEADROOM = 256 * 1024**2
UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]')


def safe_filename(value: bytes) -> str:
    decoded = value.decode("utf-8", errors="replace")
    name = UNSAFE_FILENAME_CHARS.sub("_", PureWindowsPath(decoded).name).strip(" .")
    if not name:
        return "upload"
    suffix = Path(name).suffix[:12]
    stem = name[:-len(suffix)] if suffix else name
    safe_name = f"{stem[:180 - len(suffix)]}{suffix}"
    return f"_{safe_name}" if PureWindowsPath(safe_name).is_reserved() else safe_name


class UploadBatch:
    def __init__(
        self, store: DocumentStore, user_id: str, collection_id: str, notify: Callable[[], None]
    ):
        self.store = store
        self.user_id = user_id
        self.collection_id = collection_id
        self.notify = notify
        self.results: list[dict] = []
        self.filename = ""
        self.file: BinaryIO | None = None
        self.path: Path | None = None
        self.part_error: DocumentError | None = None
        self.complete = False
        self.header_name = bytearray()
        self.header_value = bytearray()
        self.headers: dict[bytes, bytes] = {}
        self.header_size = 0
        self.digest = hashlib.sha256()
        self.size = 0
        self.next_disk_check = 0

    def start_part(self) -> None:
        if len(self.results) >= self.store.settings.max_files_per_upload:
            raise DocumentError(413, "too_many_files", "This upload exceeds the number of files allowed per request.")
        self.header_name.clear()
        self.header_value.clear()
        self.headers.clear()
        self.header_size = 0
        self.part_error = None
        self.digest = hashlib.sha256()
        self.size = 0
        self.next_disk_check = 0

    def append_header(self, target: bytearray, data: bytes, start: int, end: int) -> None:
        self.header_size += end - start
        if self.header_size > PART_HEADER_LIMIT:
            raise DocumentError(400, "invalid_upload", "A multipart header exceeds the supported size.")
        target.extend(data[start:end])

    def header_finished(self) -> None:
        self.headers[bytes(self.header_name).lower()] = bytes(self.header_value)
        self.header_name.clear()
        self.header_value.clear()

    def headers_finished(self) -> None:
        _, options = parse_options_header(self.headers.get(b"content-disposition", b""))
        if options.get(b"name") not in {b"file", b"files"} or b"filename" not in options:
            raise DocumentError(400, "invalid_upload", "Send one or more files in multipart field 'files'.")
        self.filename = safe_filename(options[b"filename"])
        self.path = self.store.staging / f"{uuid4()}.part"
        self.file = self.path.open("xb")

    def data(self, data: bytes, start: int, end: int) -> None:
        if self.part_error is not None:
            return
        length = end - start
        self.size += length
        if self.size > self.store.settings.max_file_bytes:
            self.part_error = DocumentError(
                413, "file_too_large", f"This file exceeds {self.store.settings.max_file_mb} MB."
            )
        elif self.size >= self.next_disk_check:
            if shutil.disk_usage(self.store.staging).free < DISK_HEADROOM + length:
                self.part_error = DocumentError(507, "disk_full", "The server is low on disk space.")
            self.next_disk_check = self.size + DISK_CHECK_INTERVAL
        if self.part_error is not None:
            self.discard()
            return
        chunk = memoryview(data)[start:end]
        self.file.write(chunk)
        self.digest.update(chunk)

    def end_part(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
        try:
            if self.part_error is not None:
                raise self.part_error
            if not self.size:
                raise DocumentError(422, "empty_file", "The file is empty.")
            kind, encoding = identify_file(self.path)
            if Path(self.filename).suffix.lower() != f".{kind}":
                raise UnsupportedFile(f"The file contents do not match its extension. Use .{kind} for this file.")
            document, duplicate = self.store.admit(
                self.user_id, self.collection_id, self.path, self.filename, kind, encoding,
                self.size, self.digest.hexdigest(),
            )
            self.results.append(
                {"filename": self.filename, "document": dict(document), "duplicate": duplicate}
            )
            self.notify()
        except UnsupportedFile as exc:
            self.reject_part(DocumentError(415, "unsupported_file", str(exc)))
        except DocumentError as exc:
            self.reject_part(exc)
        finally:
            self.discard()

    def end(self) -> None:
        self.complete = True

    def reject_part(self, error: DocumentError) -> None:
        self.results.append(
            {"filename": self.filename, "error": {"code": error.code, "message": str(error)}}
        )

    def discard(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
        if self.path is not None:
            self.path.unlink(missing_ok=True)
            self.path = None

    async def parse(self, content_type: str, stream: AsyncIterator[bytes]) -> dict:
        media_type, options = parse_options_header(content_type)
        boundary = options.get(b"boundary", b"")
        if media_type.lower() != b"multipart/form-data" or not 1 <= len(boundary) <= 70:
            raise DocumentError(415, "invalid_upload", "Use multipart/form-data with a files field.")
        parser = MultipartParser(boundary, {
            "on_part_begin": self.start_part,
            "on_header_field": lambda data, start, end: self.append_header(self.header_name, data, start, end),
            "on_header_value": lambda data, start, end: self.append_header(self.header_value, data, start, end),
            "on_header_end": self.header_finished,
            "on_headers_finished": self.headers_finished,
            "on_part_data": self.data,
            "on_part_end": self.end_part,
            "on_end": self.end,
        })
        batch_error = None
        received = 0
        body_limit = self.store.settings.max_files_per_upload * (
            self.store.settings.max_file_bytes + 2 * PART_HEADER_LIMIT
        )
        try:
            async for chunk in stream:
                received += len(chunk)
                if received > body_limit:
                    raise DocumentError(413, "upload_too_large", "The upload request exceeds its total size limit.")
                await run_in_threadpool(parser.write, chunk)
            parser.finalize()
            if not self.complete or not self.results:
                raise DocumentError(400, "invalid_upload", "The multipart upload is empty or incomplete.")
        except (DocumentError, MultipartParseError) as exc:
            error = exc if isinstance(exc, DocumentError) else DocumentError(
                400, "invalid_upload", "The multipart upload is incomplete or malformed."
            )
            if not self.results:
                raise error from None
            batch_error = {"code": error.code, "message": str(error)}
        finally:
            self.discard()
        return {"files": self.results, "error": batch_error}
