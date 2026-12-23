# Multi-Document RAG with Claim Verification and Source Traceability

**What the student should be able to show:** upload two versions of a policy, ask which notice period applies to a particular group, and click each claim to see the exact wording, date and group in its source. If the two rules apply at the same time to the same group and disagree, show both passages. If the documents omit the answer, say so.

This English-language website serves multiple accounts from one Windows laptop. FastAPI authenticates the reader, then searches only that reader’s files. SQLite stores the text, Chroma and BM25 find passages, and a single shared worker drafts and checks answers. The same user ID and chunk ID follow a passage from upload to a citation click.

## 1. Review objectives and agreed scope

| Zeroth Review objective (p. 2) | Feature that meets it | Evidence of completion |
|---|---|---|
| 1. Ingest PDF, DOCX and TXT with source locations | Collection uploads, format-specific extraction, token-sized chunks with exact offsets | Click a result from each format and recover its PDF page, DOCX heading and paragraph, or TXT lines, with the source text highlighted. |
| 2. Answer across documents using hybrid retrieval and exact citations | Filter by collection and selected documents, combine BM25 and dense rankings, optionally rerank, validate every cited chunk ID | A question needing two files yields two inspectable passages. Excluding a file excludes its chunks from search and citations. |
| 3. Summarise and compare documents, flagging conflicts | Verified summaries and a side-by-side table of rule, value, effective period, covered group and source. Flag possible disagreement only after checking applicability. | Demonstrate a revision and a possible conflict. The reader can open the passages on both sides and see why the cases differ. |
| 4. Verify each claim and evaluate retrieval, citation accuracy and conflict detection | Local natural language inference (NLI), human-labelled evidence and claim judgements, and the student's hand-labelled conflict examples | Produce a report comparing retrieval modes, claim support, citation correctness, conflict detection and latency, with examples of mistakes. |

**Scope decisions confirmed by the student.** The original spec treated comparison as optional. Summaries, source-linked comparisons and conflict flags are now required in phase 7, after claim verification. Phase 8 evaluates conflict detection using the student’s examples. Structured extraction with CSV/JSON export is optional. The review describes a local-first prototype. The revised delivery target keeps the models and files on the laptop and adds accounts and remote HTTPS access through a Cloudflare Tunnel. Record this scope change for the guide, as the review requests on pp. 6–7.

The two sources also use different claim labels. Use the agreed mapping consistently in the database, UI and evaluation.

| Stored claim label | UI label | Meaning for this claim and its cited evidence |
|---|---|---|
| `SUPPORTED` | Supported | The passage supports the claim, including its conditions. |
| `INSUFFICIENT` | Unsupported | The passage leaves part or all of the claim unestablished. |
| `CONTRADICTED` | Conflicting | The cited evidence contradicts the claim. |

**“Sources disagree”** is a separate flag on two applicable statements from different documents. Two individually supported claims can earn this flag. A contradicted generated claim alone cannot establish disagreement between documents.

**Repository baseline.** The project has a plan, rules, specification and review PDF. The four code directories below are proposed. OCR, images, non-English text and model training remain outside scope. [Project rules](AGENTS.md) · [Project spec](docs/PROJECT_SPEC.md) · [Zeroth Review, objectives on pp. 2–3 and milestones on p. 7](docs/24BCS0176_Zeroth_Review_final2.pdf)

## 2. Follow a file, then follow a question

```text
Session owner + quota reservation → private original file → located segments → token-sized chunks in SQLite
                                                 ├─ CPU embeddings → Chroma vectors
                                                 └─ chunk words → BM25 search

Session owner + question → queued job → owner-scoped search → selected chunk IDs → passages from SQLite
                 → draft with IDs → validate citations → NLI checks → answer + labels

Citation click → session owner + chunk ID → SQLite chunk + source segment range → highlighted source
```

### From the public website to a private session

1. Browser → public HTTPS hostname → Cloudflare Tunnel → FastAPI at `127.0.0.1:8000`. FastAPI serves `frontend/dist` and mounts the API at `/api`. Endpoint paths below are relative to that prefix. Serve the React entry page for recognised frontend navigation only. Unknown API paths keep their API error. Static routes can read only build assets. Disable shared caching for API responses, including job results and citations (`Cache-Control: private, no-store`). [Cloudflare Tunnel](https://developers.cloudflare.com/tunnel/) · [FastAPI static files](https://fastapi.tiangolo.com/tutorial/static-files/)
2. POST `/auth/signup` creates a user with a unique normalised username and a library-generated, salted Argon2id hash. POST `/auth/login` verifies the hash, gives generic failure messages, and issues a fresh opaque session token. Store its digest server-side. Put the random token only in a `__Host-session` cookie with `Secure`, `HttpOnly`, `SameSite=Lax`, `Path=/` and no Domain attribute. Proposed expiry is 30 minutes idle and 12 hours absolute, enforced on the server. [OWASP password storage](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html) · [OWASP session management](https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html)
3. GET `/auth/me` restores the signed-in view and supplies the session-bound CSRF token. Require the configured public Origin on browser writes, including login/signup, and the CSRF header on authenticated writes. POST `/auth/logout` revokes the session, expires the cookie, stops polling and clears private React state. The backend derives the owner on every request. Missing or expired session → 401. Foreign and missing resource → identical 404. [OWASP CSRF prevention](https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html)
4. Only the model worker can request generation from loopback Ollama at `127.0.0.1:11434`. Use one tunnel hostname with one FastAPI origin and a default deny/404 for other ingress. Keep Ollama, Chroma, the Vite dev server and data paths out of the tunnel, firewall inbound allowances, router forwarding and generic FastAPI proxy routes. Trust proxy scheme/client-IP information only from the configured local connector. [Ollama network binding](https://docs.ollama.com/faq#how-can-i-expose-ollama-on-my-network)

### Upload

1. **Choose the collection.** React lists or creates the signed-in user’s collections through GET or POST `/collections`. Show the server-storage notice from the spec, a delete control and current usage/limits from GET `/usage` before file selection. Upload each file with a separate POST `/collections/{id}/documents`.
2. **Receive each file.** Authenticate, validate CSRF, check collection ownership, then apply the upload rate and quota limits below. Stage the bounded byte stream outside the web root. Validate the actual format, compute its hash, and finalise it under a generated owner/document path. Store actual bytes and `uploaded` in SQLite with the indexing job. Duplicate detection is confined to the same owner and collection. Return the existing document on an exact repeat and release the extra reservation.
3. **Extract located segments.** The queue worker rechecks the job owner and document, then sets `extracting`. Read a text PDF page by page, a DOCX in reading order with heading and paragraph numbers (including text in table cells), and a TXT file as consecutive numbered lines. Preserve the extracted text used for display. Use one predictable newline between source units and record document-wide character offsets. Textless scans, unreadable files and unsupported encodings get `failed` with a reason.
4. **Make addressable passages.** Set `indexing`. Prefer headings, paragraph breaks and then sentence endings. Use the BGE tokenizer and target 350 tokens including special tokens, with 50 overlapping content tokens within a section. Enforce the 512-token model limit. Slice the canonical extracted text and save the starting and ending source segment and coordinates. A chunk can span pages within a document. [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
5. **Build both search paths.** Embed passages with the local CPU BGE model in small batches. Upsert normalized vectors into persistent cosine Chroma using SQLite chunk IDs and owner, collection and document metadata. Build the disk-backed BM25 corpus from SQLite chunks and rebuild it at startup. Upload and deletion update the affected entries.
6. **Publish readiness.** Check each vector batch before recording its checkpoint. Commit `ready` once every expected chunk is indexed. The UI polls GET `/documents/{id}/status` and lists files through GET `/collections/{id}/documents`. Only this user’s ready documents enter search. After interruption, reuse confirmed batches and upsert unconfirmed vectors under the same IDs. A failed file leaves other files usable.

### Question and citation click

1. **Submit with a frozen scope.** POST `/search` and POST `/ask` validate the session, collection and every selected document before queuing work. Omitted IDs select this owner’s ready documents in this collection at submission. An empty selection yields no evidence. Mixed or foreign IDs fail as a whole. Both requests wait for the shared worker. Search returns ranked passages with retrieval time, and ask returns an answer ID and the saved answer.
2. **Find candidates inside the scope.** Dense search embeds the question on CPU and queries Chroma for similar vectors. BM25 ranks the eligible texts by query terms. Each method also runs alone as a baseline. Restrict both indexes to the job owner, collection and allowed ready documents before top-k. Validate all returned IDs against that same SQLite scope, including cache hits and reranked results. A search result belongs to its submitting user.
3. **Combine and select.** Hybrid search adds reciprocal rank contributions, `1 / (60 + rank)` per list, starting at rank 1. A missing chunk contributes zero. Dense and BM25 each retrieve up to 20 candidates within scope. Hybrid reranking sends up to 20 fused candidates to the CPU MS MARCO MiniLM-L6-v2 cross-encoder. Search returns top_k passages with exact SQLite text and locations, defaulting to five. For question answering, fit the selected passages and output allowance into the generation context and record the IDs actually sent.
4. **Draft from evidence.** Use the local Ollama generator. Ask defaults to hybrid reranking and checks up to five passages against `ASK_MIN_RELEVANCE`, a cross-encoder logit cutoff. Weak or empty evidence yields “The documents do not contain the answer.” Send passing passages as structured data with their chunk IDs. Ask for one factual assertion per sentence, each ending in its citations, and give both versions with their citations when evidence differs.
5. **Validate the citations.** Split the draft into sentences and retain citations from the exact set sent for this question. Remove unknown IDs and flag sentences with no valid citation. Save the answer and its cited source details. A valid ID identifies the cited passage. Claim verification checks what it says.
6. **Check the claims.** Split clearly independent clauses and retain the rest of each sentence as one claim. Rerank one- to three-sentence windows from cited and other retrieved passages. Run CPU DeBERTa NLI with each exact window as premise and the claim as hypothesis. Read label order from the model config. Store scored windows and the displayed evidence. Strong entailment or contradiction passes the configured threshold. Mixed evidence yields insufficient and displays both sides. Mark “Sources disagree” separately when opposing passages from different documents also contradict one another directly and their explicit applicability markers agree. The labels and disagreement flag are model predictions. Tune thresholds on development labels during evaluation.
7. **Save and show.** In one SQLite transaction revalidate the owner, job state and frozen scope, then save the owned answer, claims and validated evidence and mark the job succeeded. Discard results if deletion invalidated the job. React shows the answer and agreed UI label beside each claim. Clicking `[c12]` calls GET `/chunks/{id}`. The backend selects the chunk by session owner and ID and joins its same-owner segment and document, returning filename, location, surrounding text and the highlight bounds. The reader can check the original wording without depending on the model to supply a page number.

### Capacity and job lifecycle

These are proposed, configurable starting limits for the 4 GB laptop. Measure wait times and disk use before adjusting them. The UI reads the active values from the backend.

| Resource | Initial limit and behaviour |
|---|---|
| Upload storage | 10 MiB per file, 100 MiB of originals and 25 files per account across all collections. In a short SQLite transaction reserve one file slot and a byte allowance before spooling. Count pending reservations and failed documents with retained originals. Enforce the actual body size while reading, finalise actual usage, and release unused reservations on duplicates, errors, disconnects and recovery. Return 413 for oversize files and 409 for exhausted account quota. |
| Processing budget | Cap expanded DOCX contents and extracted characters/chunks per file. Stop oversized parses with a clear failure. Check global disk headroom before admission so uploads from many accounts cannot fill the laptop. |
| Request rates | Start with 5 signups/hour per trusted client IP, 10 login attempts/10 minutes per IP and per normalised username, 10 uploads/minute per user, 6 combined search/ask submissions/minute per user and 60 status polls/minute per user. Enforce before expensive work. Return 429 with `Retry-After`. Requests for deletion have an independent budget so a full job queue cannot prevent cleanup. |
| Shared model queue | FIFO SQLite jobs, one active model job across the entire server, 4 pending per user and 32 pending globally. Apply admission atomically, including upload indexing. Full user queue → 429, full server queue → 503 with retry guidance. Refused uploads release staging and reservations. One FastAPI process starts one exclusive worker. Indexing, searches, answers and comparisons all enter this queue. CPU embeddings, reranking, NLI and all provider calls run serially inside the active job. |
| Completion and recovery | Queued → running → succeeded, failed or cancelled. Claim the oldest job atomically and release the slot on every terminal path. Store the owner and request scope with the job. A browser disconnect only stops polling. After restart, resume queued work, rebuild interrupted indexing idempotently and fail interrupted generation with a retry option. An old worker must stop before a replacement claims work. Recheck scope before dispatch and before committing a result. |

### Summaries and comparisons in phase 7

Use the same `/ask` pipeline with an optional task choice (question by default). For a summary, traverse the selected document's sections in bounded batches, produce cited candidate claims, then condense and recheck the final claims. For a comparison, gather evidence from **each** selected document for the requested topic. One high-ranking version must not crowd out the other. Keep the contributing IDs through every batch. Expose incomplete coverage if a section or document could not be processed.

The comparison uses one row per requested aspect and one column per document. Each cell is a short, exact passage with a source link or “Not found”. Show explicit period, version and condition markers when present. Different markers suppress a flag, and one-sided markers yield “Scope unclear”. If both passages match on explicit applicability markers, flag a **Possible inconsistency** only when NLI predicts strong contradiction in both directions. Persist the snapshot, paired decision and citations in the normal answer store. New summary and comparison tasks use `POST /ask` and poll `GET /ask/jobs/{job_id}`. Ordinary question requests retain their existing response flow.

## 3. Planned folder structure

Each line names one planned file and its responsibility. Use Python's standard library for SQLite, hashing, file paths, timing and JSON.

```text
backend/
  main.py                Same-origin build and API routing, worker lifecycle and minimal GET /health.
  auth.py                Signup/login/logout, password hashing, session lookup and CSRF.
  limits.py              Atomic upload reservations, usage reporting and request throttling.
  jobs.py                Bounded queue, exclusive worker, owner-only polling and recovery.
  config.py              Paths, provider from .env, model IDs, device settings and limits.
  schemas.py             Request/response fields, retrieval modes and internal claim labels.
  routes.py              Collection, document, status, chunk, search and ask endpoints.
  db.py                  SQLite transactions, scoped reads, writes and deletion.
  schema.sql             Tables, indexes, foreign keys and allowed status/label values.
  ingest.py              File staging, duplicate detection, status changes and recovery.
  extract.py             PDF, DOCX and TXT readers with canonical text and locations.
  chunk.py               Token windows and exact character spans inside a segment.
  retrieval.py           CPU embeddings, Chroma, BM25, fusion and optional CPU reranking.
  generation/ollama.py   Local Ollama chat, model name, context budget, timeouts and errors.
  answer.py              Evidence budgeting, prompting, claim splitting and citation checks.
  verify.py              CPU NLI scores, evidence selection and claim label assignment.
  compare.py             Section summaries, source-linked rows and cross-document flags.
frontend/
  package.json           Exact JavaScript dependencies and Vite build/dev commands.
  vite.config.js         React and Tailwind plugins and local API proxy.
  index.html             Browser entry document.
  src/main.jsx           Mount the React app.
  src/App.jsx            Active collection, selected files and question/summary/compare view.
  src/api.js             Same-origin CSRF requests, owner job/status polling, backoff and session expiry.
  src/Documents.jsx      Storage notice, usage/limits, file and collection deletion, scope selection.
  src/Auth.jsx           Signup, login, current session and logout controls.
  src/Question.jsx       Question input, retrieval mode, task selection and submit state.
  src/Answer.jsx         Render claim text, label mapping, abstentions and citation buttons.
  src/Passage.jsx        Show the source name, location, surrounding text and highlight.
  src/Comparison.jsx     Side-by-side rule rows, applicability and paired evidence links.
  src/styles.css         Tailwind entry and accessible claim, flag and highlight styles.
eval/
  protocol.md            Annotation guide, split policy, settings and metric definitions.
  questions.csv          Hand-labelled question answerability and source quotes. See the header-only template.
  claims.csv             Hand-labelled claim–evidence pairs. See the header-only template.
  documents/             Source corpus supplied by the student.
  run.py                 Replay the annotations in isolated local workloads and check repeatability.
  metrics.py             Compute ranked retrieval and per-class verification measures.
  results/               Timestamped CSVs, charts, report and run settings. Kept local.
tests/
  conftest.py            Temporary stores, small source fixtures and deterministic model doubles.
  test_auth.py           Password storage, session rotation/expiry/revocation, cookie and CSRF checks.
  test_ownership.py      Two accounts exercise every data endpoint and all four retrieval modes.
  test_limits.py         Quota boundaries, parallel reservations, rate buckets and release after failure.
  test_jobs.py           Cross-account contention, maximum one active call, deletion races and restart.
  test_serving.py        Built UI, private API caching, API 404s and public-route boundaries.
  test_ingest.py         Formats, offset round trips, token limits, duplicates and recovery.
  test_retrieval.py      Scope before top-k, individual rankings, fusion and reranker ordering.
  test_answer.py         Abstention, invalid citations, conflicting evidence and provider failure.
  test_verify.py         Premise direction, evidence attribution and all three claim labels.
  test_compare.py        Date/group applicability, revisions, unknown scope and paired citations.
  test_api.py            API contracts and upload-to-citation flow, including deletion.
  test_eval.py           Metric denominators, empty cases and leakage between data splits.
```

During implementation, keep originals, the SQLite database and the persistent Chroma index under a private local `data/` directory outside the static mount, with owner/document subdirectories for originals. Keep tunnel credentials outside the repository. Ignore runtime data, caches, model weights and `.env` in Git. Supply an `.env.example` with names and defaults only. A Python lock and `frontend/package-lock.json` belong with the eventual build.

## 4. Database and passage identity

SQLite owns the following tables. IDs are primary keys, timestamps are UTC, counts and offsets are integers, and inapplicable location fields are nullable. Chroma contains derived vectors keyed by chunk ID. BM25 is rebuilt from SQLite.

| Table | Fields | Relationships and constraints |
|---|---|---|
| `users` | `id, username_norm, password_hash, created_at` | Unique normalised username. Only the encoded salted password hash is stored. |
| `sessions` | `token_digest, user_id, csrf_binding, created_at, last_seen_at, expires_at` | Token digest is the key. FK to user. Delete the session on logout. |
| `jobs` | `id, user_id, kind, collection_id, document_ids, request_json, state, created_at, started_at, finished_at, error, result_json, answer_id` | A search job stores the owner’s ranked IDs and scores. Ask jobs link to same-owner answers. Index jobs identify the uploaded document. Index queue order and owner/status. |
| `upload_reservations` | `id, user_id, collection_id, reserved_bytes, created_at` | Each live row reserves one document slot and bytes. Reclaim abandoned staging on restart. |
| `rate_counters` | `operation, subject_key, window_start, count` | Composite key. Expire old windows. Use account keys after authentication and short-lived keyed IP/username identifiers before authentication. |
| `pending_cleanup` | `id, user_id, document_id, private_path, stored_bytes, created_at` | Store removal work under the owner after the document row is deleted. Keep its bytes charged until file and index cleanup succeeds. |
| `collections` | `id, user_id, name, created_at` | FK to user. One account owns many collections. |
| `documents` | `id, user_id, collection_id, filename, type, file_hash, stored_bytes, status, error, created_at` | FK to collection. Unique `(user_id, collection_id, file_hash)`. Status is uploaded, extracting, indexing, ready or failed. Store an actionable reason on failure. |
| `segments` | `id, user_id, document_id, text, page, heading, paragraph_no, line_start, line_end, char_start, char_end` | FK to document. A segment is a PDF page, DOCX paragraph or contiguous TXT line block. Index by document and start offset. |
| `chunks` | `id, user_id, document_id, collection_id, segment_id, segment_end_id, text, chunk_index, token_count, page, page_start, page_end, heading, paragraph_no, paragraph_end, line_start, line_end, char_start, char_end` | The start and end segments belong to the same document and collection. Unique `(document_id, chunk_index)`. Narrow source locations to the actual slice. |
| `bm25_chunks` | `chunk_id, user_id, word_count, term_counts` | Stores word counts and term frequencies derived from the chunk text. Removed with its owned chunk. |
| `answers` | `id, user_id, question, text, provider, retrieval_mode, created_at`, plus `collection_id, document_ids, task, comparison_json, response_json` | FK to collection. Save the effective document scope and task. Answer response JSON stores sentences, source details, model and timings. Comparison JSON holds ordered comparison rows, claim IDs and paired flags. |
| `claims` | `id, user_id, answer_id, text, cited_chunk_ids, label, scores, evidence_sentence` | FK to answer. Keep validated chunk IDs in an ordered JSON array, with per-ID NLI scores and quotations in JSON. Keep the decisive sentence separately for display. |

**Owner consistency.** Each user-owned resource has a non-null user FK. Define unique parent keys `(user_id, id)` and composite child foreign keys so another account’s collection, document, segment, job or answer cannot be attached. Check array/JSON references against the same owner and collection in the transaction. Include the owner in list, lookup, update and delete predicates. Only the worker may scan the global queue, and it processes each payload under its stored owner.

**Location convention.** Pages, paragraphs and lines start at 1. Character offsets count Unicode code points from the start of the canonical extracted document, starting at 0 and excluding the end offset. Normalise line endings once before assigning offsets. For TXT, narrow the line range at both chunk boundaries. For DOCX, retain the current heading when one exists. A highlight spanning segments uses the character range in the canonical text. Use code-point-aware slicing in the UI or return the three pre-sliced strings from the backend. Show extracted-text highlights for PDFs without promising original-page bounding boxes.

**Deletion and restart.** DELETE `/documents/{id}` or `/collections/{id}` first verifies the session owner. In one transaction remove the selected document rows (and collection row for a collection delete), their segments and chunks. Invalidate jobs, saved searches and answers whose frozen scope included a deleted file, removing their payloads and claims. Limit each removal to the verified owner and affected IDs. Record pending file/vector cleanup durably before committing. Stop an active job at its next safe boundary and discard any late result. Remove originals, staging, vectors and matching BM25 caches, then release storage usage. Retry unfinished cleanup on restart. Polling a deleted result cannot reveal its content. The delete control explains which saved results will disappear.

## 5. Exact versions for this laptop

Target **64-bit Windows, CPython 3.11.15, Node.js 24.13.1 and npm 11.8.0**. These runtimes were found on the laptop. The selected Python interpreter reports SQLite **3.53.2** through the standard-library `sqlite3` module. The original RAG pins resolved together for that interpreter. The multi-user revision adds the password library below. Recreate the full lock, review public-facing dependency advisories and run compatibility tests before exposing the site. Use an isolated environment for the project.

| Purpose | Exact direct pins |
|---|---|
| API, settings and HTTP clients | `fastapi==0.121.3`, `uvicorn==0.38.0`, `pydantic==2.12.4`, `python-multipart==0.0.20`, `python-dotenv==1.2.1`, `httpx==0.28.1` |
| Password hashing | `argon2-cffi==25.1.0` for Argon2id via its high-level password hasher. Session tokens use Python’s `secrets` module. [Library release](https://pypi.org/project/argon2-cffi/25.1.0/) |
| File readers | `pypdf==6.3.0`, `python-docx==1.2.0`; TXT uses the standard library |
| Index and ranking | `chromadb==1.3.5`, `rank-bm25==0.2.2`, `numpy==1.26.4` |
| Local models on CPU | `torch==2.8.0+cpu`, `sentence-transformers==5.1.2`, `transformers==4.57.3`, `tokenizers==0.22.1` |
| Tests and evaluation | `pytest==8.4.2`, Matplotlib for charts and the Python standard library for scoring and reporting |
| Frontend | `react@19.2.3`, `react-dom@19.2.3`, `vite@7.3.1`, `@vitejs/plugin-react@5.1.2`, `tailwindcss@4.1.18`, `@tailwindcss/vite@4.1.18` |

Use the official CPU-only CPython 3.11 Windows wheel for Torch. Chroma publishes a Windows x86-64 stable-ABI wheel compatible with 3.11. Pass computed embeddings to Chroma for both indexing and searching. Ollama **0.13.5** is the proposed standalone Windows runtime and uses its own GPU support. The three providers share the pinned HTTP client. [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu/torch/) · [Chroma release files](https://pypi.org/project/chromadb/1.3.5/#files) · [Sentence Transformers release](https://pypi.org/project/sentence-transformers/5.1.2/) · [Ollama release](https://github.com/ollama/ollama/releases/tag/v0.13.5) · [Vite runtime requirements](https://vite.dev/guide/)

| Job | Starting model | Device |
|---|---|---|
| Generation | [qwen2.5:3b](https://ollama.com/library/qwen2.5:3b) | Local Ollama on GPU, 8,192-token context and 1,024-token output budget by default |
| Dense search | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | CPU via the published ONNX export. Prefix queries with the model card’s retrieval instruction. |
| Reranking | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | CPU |
| Claim checks | [nli-deberta-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small) | CPU via the published ONNX export. Read label order from the pinned model config. |

An npm dry run also resolved all six frontend pins together on Windows. At setup, record the resolved model revisions, Ollama digest, dependency locks and runtime versions. Test imports, a Chroma write/read after restart, one inference per model and a frontend production build on this machine. Those runtime checks remain open.

## 6. Laptop risks and handling

| Risk on Ryzen 5 5600H / RTX 3050 Laptop (4,096 MiB) | Handling and check |
|---|---|
| Display and generation share VRAM. Context and simultaneous requests can exhaust it. | Reserve GPU inference for one quantised Ollama model and one request. Start with the context cap above. Check GPU residency with `ollama ps` and peak memory with `nvidia-smi`. Shorten the prompt/output budget if needed and report local failure explicitly. |
| CPU models, the vector index and BM25 compete for RAM. | Stream uploads, index one file at a time, batch embeddings, limit rerank candidates and lazily load models. Measure available RAM, working set and per-stage times on the actual corpus before increasing limits. |
| Slow verification makes the UI appear stalled. | Show upload status and a pending-answer indicator. Bound provider timeouts and the number of claims per generation batch. Record cold-start and warm timings separately. |
| Small generators can overlook a qualification or invent a citation. | Preserve version/date/group text, limit context, validate IDs, show NLI evidence and abstain on missing facts. Include revisions and unanswered questions in the human-labelled evaluation. |
| Windows file locks, abrupt restarts and low disk space can leave partial data. | Stage files on the same volume, close reader handles before rename/delete, keep SQLite writes short, check disk before indexing and reconcile at restart. Test interruption before and after vector writes. |
| A local model or network connection can be unavailable at demo time. | Cache weights for local inference. A tunnel outage makes the remote website unavailable. Keep admitted jobs on disk and let users resume polling when the connection returns. Read the local Ollama model and timeout from `.env`. Give a clear message when Ollama is stopped, the model is missing, or inference times out. |
| PDF reading order, DOCX headings or TXT encoding may give misleading locations. | Verify extracted snippets against representative originals, retain original files and fail clearly on unreadable or textless input. Test repeated text and non-ASCII punctuation in English files. |
| One account could consume disk, inference time or password-hashing memory. | Use the admission limits above, bound simultaneous password hash checks, and confirm a second account can poll and delete while the worker is busy. |
| Shared caches, obsolete jobs or a mistaken public route could disclose private passages. | Scope each store by owner, disable caching of private responses at FastAPI and the edge, and verify the tunnel exposes only the built site and intended API. |

## 7. Evaluation protocol

Use educational materials, research papers and policy or technical documents, including version families. The student supplies the corpus, hand-labelled conflict examples and human judgements. Record evidence by file hash and source spans so re-chunking does not erase the gold reference. Mark the relevant passages, answerability, claim support and conflict pairs with date/group rationale. Keep a development split for thresholds and a held-out split for reporting. Keep versions of the same document family together. Record missing labels as missing and report denominators.

| Question for the report | Measurement |
|---|---|
| Which search mode finds the evidence? | Compare dense, BM25, hybrid RRF and hybrid plus reranking on identical queries and chunking. At a fixed k, report mean gold-passage recall@k and first-relevant reciprocal rank. Credit a gold passage once when a retrieved chunk covers its annotated supporting span. |
| Do filtering and reranking help? | Pair runs with/without the task's document filter **within the same collection**, and with/without reranking at fixed candidate depth. Keep generation settings constant. Record retrieval and end-to-end time on this laptop. |
| Do citations and answers hold up? | Separately report valid location links, human-judged citation accuracy (supporting claim–citation pairs / inspected pairs), citation coverage (cited factual claims / factual claims), and faithfulness (fully supported claims / assessed claims). Compare NLI predictions to human claim labels with a three-class confusion matrix. Score abstentions separately on answerable and unanswerable cases. |
| Are document disagreements detected? | Use the student's held-out hand-labelled pairs. Score the paired “Sources disagree” flag with precision, recall and F1. Include revisions, distinct groups and unclear scope among the reviewed cases where available. Show a missed flag and a false flag if observed. Do not substitute claim NLI labels for gold conflict labels. |
| What did each improvement cost? | Record model revisions, CPU/GPU placement, corpus size and settings, per-stage timings, cold startup and warm median/p95 latency with run counts. Explain retrieval and verification errors using actual source passages. Report undefined metrics as such if a denominator is zero. |

### Two-account and deployment acceptance tests

- Create users A and B with independent cookie jars. Upload distinct text and an identical file under each. Confirm separate quota and deduplication, that each owner can complete the normal flow, and that a logged-out client receives 401.
- As B, use known A resource IDs in collection/document lists and uploads, file status, deletion, chunk lookup, search, ask, job polling and answer lookup. Expect the same response as for missing IDs and no mutation. Include mixed owner document selections. B’s own results, snippets, labels, error messages and counts must reveal none of A’s content.
- Exercise all four retrieval modes with a warmed cache. Inspect candidate IDs, reranker inputs, provider context, returned claims and clickable citations for owner consistency. Delete A’s file while A’s job is queued and while running. Check that no late result reappears and B’s identical file still works.
- Test cookie attributes, CSRF rejection, expired sessions and logout replay with application test clients. Race parallel uploads against the final quota slot. Verify 413/409/429 handling, retry guidance, reservation cleanup, independent per-user budgets and server-queue backpressure.
- Submit overlapping jobs from both accounts, including upload embeddings and comparisons. A model double must record a maximum of one active invocation. Check FIFO order, terminal failures, recovery and owner-only polling without SSE.
- In the built deployment verify the public hostname serves React and authorised API results, private responses bypass shared caches, unknown API URLs stay 404 and no public route serves uploads, model APIs or the Vite server. Inspect listener bindings and tunnel configuration on the laptop. Check that deleting files removes their stored and derived data and restores quota.

## 8. Phase checklist and acceptance evidence

The first four milestones follow the review's 30-day commitment. Later phases have acceptance evidence rather than invented dates. Run the relevant tests after each implementation change.

- [ ] **1 · Days 1–7 — Research and baselines.** Update the literature matrix and write the rationale for comparing dense and hybrid retrieval. Identify versioned documents that exercise the research question.
- [ ] **2 · Days 8–14 — Architecture.** Review the upload/question diagram, location schema and evaluation protocol. Review session ownership, queue admission, quota and deletion flows. Trace one format from upload to citation aloud and record the guide discussion.
- [ ] **3 · Days 15–21 — Local setup.** Lock the dependencies in a clean environment. Build the React app, serve it from loopback FastAPI, implement sessions and demonstrate signup, login, logout and two-account isolation. Run real sample inputs through generation, embedding, reranking and NLI. Record devices, model revisions, available RAM and timings.
- [ ] **4 · Days 22–30 — Ingestion demo.** Create a collection, upload all three formats, demonstrate status transitions and show matching text at a PDF page, DOCX paragraph and TXT line range. Show the storage notice and quota. Demonstrate two-owner uploads, a failed file, deletion and recovery, with ingestion routed through the serial worker.
- [ ] **5 · Retrieval and grounded Q&A.** Implement the four retrieval modes and collection/document filters. Demonstrate bounded job submission and JSON polling with two accounts. Show a multi-file answer with clickable citations, an abstention and rejection of an invalid citation.
- [ ] **6 · Claim verification.** Persist atomic claims, per-source scores and evidence sentences. Demonstrate all three label mappings, including the difference between missing evidence and contradiction. Check deletion and restart.
- [ ] **7 · Required summaries, comparisons and conflict flags.** Produce a cited summary and a comparison table with date, group and source links. Demonstrate a revision and a same-scope disagreement using development examples. Freeze the method before evaluation.
- [ ] **8 · Evaluation and final demonstration.** Run the frozen comparisons on the held-out annotations, including the student's conflict examples. Run the two-account and public-route checks before sharing the tunnel hostname. Deliver the laptop-hosted website, source-linked tables, annotated test set and report with measured errors and times. Walk through one upload, one question and one disagreement from the UI back to the source.
