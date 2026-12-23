import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class Database:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(f"BEGIN IMMEDIATE;\n{schema}\nCOMMIT;")
            connection.execute("BEGIN IMMEDIATE")
            add_columns(connection, "documents", {
                "processed_units": "INTEGER NOT NULL DEFAULT 0",
                "total_units": "INTEGER",
                "indexed_chunks": "INTEGER NOT NULL DEFAULT 0 CHECK (indexed_chunks >= 0)",
                "total_chunks": "INTEGER CHECK (total_chunks >= indexed_chunks)",
                "index_version": "TEXT",
            })
            add_columns(connection, "chunks", {
                "page_start": "INTEGER CHECK (page_start >= 1)",
                "page_end": "INTEGER CHECK (page_end >= page_start)",
                "paragraph_end": "INTEGER CHECK (paragraph_end >= paragraph_no)",
                "segment_end_id": "TEXT",
            })
            add_columns(connection, "answers", {
                "response_json": "TEXT CHECK (json_type(response_json) = 'object')",
                "task": "TEXT NOT NULL DEFAULT 'question' CHECK (task IN ('question', 'summary', 'comparison'))",
                "comparison_json": "TEXT CHECK (json_valid(comparison_json))",
            })


def add_columns(connection: sqlite3.Connection, table: str, definitions: dict[str, str]) -> None:
    columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
    for name, definition in definitions.items():
        if name not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
