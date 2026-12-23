CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY NOT NULL,
    username_norm TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    token_digest TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    csrf_binding TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    last_seen_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    CHECK (created_at <= last_seen_at AND last_seen_at < expires_at)
);

CREATE INDEX IF NOT EXISTS sessions_owner ON sessions(user_id);
CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires_at);
CREATE INDEX IF NOT EXISTS sessions_last_seen ON sessions(last_seen_at);

CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL CHECK (length(trim(name)) BETWEEN 1 AND 120),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (user_id, id)
);

CREATE INDEX IF NOT EXISTS collections_owner_created ON collections(user_id, created_at, id);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('pdf', 'docx', 'txt')),
    file_hash TEXT NOT NULL,
    stored_bytes INTEGER NOT NULL CHECK (stored_bytes >= 0),
    status TEXT NOT NULL CHECK (status IN ('uploaded', 'extracting', 'indexing', 'ready', 'failed')),
    processed_units INTEGER NOT NULL DEFAULT 0,
    total_units INTEGER,
    indexed_chunks INTEGER NOT NULL DEFAULT 0 CHECK (indexed_chunks >= 0),
    total_chunks INTEGER CHECK (total_chunks >= indexed_chunks),
    index_version TEXT,
    error TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (user_id, collection_id, file_hash),
    UNIQUE (user_id, id),
    UNIQUE (user_id, collection_id, id),
    FOREIGN KEY (user_id, collection_id) REFERENCES collections(user_id, id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL,
    text TEXT NOT NULL,
    page INTEGER CHECK (page >= 1),
    heading TEXT,
    paragraph_no INTEGER CHECK (paragraph_no >= 1),
    line_start INTEGER CHECK (line_start >= 1),
    line_end INTEGER CHECK (line_end >= line_start),
    char_start INTEGER NOT NULL CHECK (char_start >= 0),
    char_end INTEGER NOT NULL CHECK (char_end >= char_start),
    UNIQUE (user_id, id),
    UNIQUE (user_id, document_id, id),
    FOREIGN KEY (user_id, document_id) REFERENCES documents(user_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS segments_document_offset ON segments(user_id, document_id, char_start);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    text TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    token_count INTEGER NOT NULL CHECK (token_count BETWEEN 1 AND 512),
    page INTEGER CHECK (page >= 1),
    page_start INTEGER CHECK (page_start >= 1),
    page_end INTEGER CHECK (page_end >= page_start),
    heading TEXT,
    paragraph_no INTEGER CHECK (paragraph_no >= 1),
    paragraph_end INTEGER CHECK (paragraph_end >= paragraph_no),
    segment_end_id TEXT,
    line_start INTEGER CHECK (line_start >= 1),
    line_end INTEGER CHECK (line_end >= line_start),
    char_start INTEGER NOT NULL CHECK (char_start >= 0),
    char_end INTEGER NOT NULL CHECK (char_end > char_start),
    UNIQUE (user_id, id),
    UNIQUE (document_id, chunk_index),
    FOREIGN KEY (user_id, collection_id, document_id)
        REFERENCES documents(user_id, collection_id, id) ON DELETE CASCADE,
    FOREIGN KEY (user_id, document_id, segment_id)
        REFERENCES segments(user_id, document_id, id) ON DELETE CASCADE,
    FOREIGN KEY (user_id, document_id, segment_end_id)
        REFERENCES segments(user_id, document_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chunks_scope ON chunks(user_id, collection_id, document_id);
CREATE INDEX IF NOT EXISTS chunks_segment ON chunks(user_id, document_id, segment_id);

CREATE TABLE IF NOT EXISTS bm25_chunks (
    chunk_id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL,
    word_count INTEGER NOT NULL CHECK (word_count >= 0),
    term_counts TEXT NOT NULL CHECK (json_type(term_counts) = 'object'),
    FOREIGN KEY (user_id, chunk_id) REFERENCES chunks(user_id, id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS answers (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL,
    document_ids TEXT NOT NULL CHECK (json_type(document_ids) = 'array'),
    question TEXT NOT NULL,
    text TEXT NOT NULL,
    provider TEXT NOT NULL CHECK (provider IN ('ollama', 'gemini', 'nvidia')),
    retrieval_mode TEXT NOT NULL,
    task TEXT NOT NULL DEFAULT 'question' CHECK (task IN ('question', 'summary', 'comparison')),
    comparison_json TEXT CHECK (json_valid(comparison_json)),
    response_json TEXT CHECK (json_type(response_json) = 'object'),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (user_id, id),
    UNIQUE (user_id, collection_id, id),
    FOREIGN KEY (user_id, collection_id) REFERENCES collections(user_id, id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS claims (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    answer_id TEXT NOT NULL,
    text TEXT NOT NULL,
    cited_chunk_ids TEXT NOT NULL CHECK (json_type(cited_chunk_ids) = 'array'),
    label TEXT NOT NULL CHECK (label IN ('SUPPORTED', 'INSUFFICIENT', 'CONTRADICTED')),
    scores TEXT NOT NULL CHECK (json_valid(scores)),
    evidence_sentence TEXT,
    UNIQUE (user_id, id),
    FOREIGN KEY (user_id, answer_id) REFERENCES answers(user_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS claims_answer ON claims(user_id, answer_id);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('index', 'search', 'ask')),
    collection_id TEXT NOT NULL,
    document_ids TEXT NOT NULL CHECK (json_type(document_ids) = 'array'),
    request_json TEXT NOT NULL CHECK (json_valid(request_json)),
    state TEXT NOT NULL DEFAULT 'queued'
        CHECK (state IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    started_at TEXT,
    finished_at TEXT,
    error TEXT,
    result_json TEXT CHECK (json_valid(result_json)),
    answer_id TEXT,
    UNIQUE (user_id, id),
    FOREIGN KEY (user_id, collection_id) REFERENCES collections(user_id, id) ON DELETE CASCADE,
    FOREIGN KEY (user_id, collection_id, answer_id)
        REFERENCES answers(user_id, collection_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(state, created_at, id);
CREATE INDEX IF NOT EXISTS jobs_owner_state ON jobs(user_id, state);
CREATE INDEX IF NOT EXISTS jobs_scope ON jobs(user_id, collection_id, answer_id);

CREATE TABLE IF NOT EXISTS upload_reservations (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL,
    reserved_bytes INTEGER NOT NULL CHECK (reserved_bytes > 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (user_id, id),
    FOREIGN KEY (user_id, collection_id) REFERENCES collections(user_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS reservations_scope ON upload_reservations(user_id, collection_id);

CREATE TABLE IF NOT EXISTS pending_cleanup (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL,
    private_path TEXT NOT NULL,
    stored_bytes INTEGER NOT NULL CHECK (stored_bytes >= 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (user_id, id)
);

CREATE TABLE IF NOT EXISTS rate_counters (
    operation TEXT NOT NULL,
    subject_key TEXT NOT NULL,
    window_start INTEGER NOT NULL,
    count INTEGER NOT NULL CHECK (count > 0),
    PRIMARY KEY (operation, subject_key, window_start)
);

CREATE INDEX IF NOT EXISTS rate_counters_expiry ON rate_counters(window_start);
