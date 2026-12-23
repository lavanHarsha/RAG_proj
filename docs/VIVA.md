# Viva notes

## What problem does it solve?

When an answer uses several documents, a reader needs to see where each fact came from. For example, two versions of an archive policy may list different closing times. This project retrieves the relevant passages, asks a local language model to answer from them, and shows where its answer can be checked.

**Retrieval-augmented generation**, or RAG, means searching the documents first and placing the best matches in the question prompt. This project keeps the original location of the matches so a reader can follow the citation back to the document.

## Follow one document

1. The browser sends the file to FastAPI. The server checks the account, limits and real file contents. A file hash detects a repeat upload in the same collection.
2. The background worker extracts readable text. Each PDF segment keeps a page number, each DOCX segment keeps a paragraph number and its heading, and TXT segments keep line ranges. The worker saves one canonical document text with predictable newlines.
3. The chunker takes pieces of that text using the BGE tokenizer. It prefers natural boundaries and keeps a little overlap. Each chunk records its original document and start and end character offsets. Python can recover its exact text with `full_text[char_start:char_end]`.
4. BGE turns the chunks into vectors and Chroma stores them. SQLite stores the chunks, source locations and BM25 word counts. Once the expected chunks and vectors are present, the document becomes ready.

## Follow one question

1. The API freezes the user's collection and chosen documents for that job. The worker searches only the ready files in that scope.
2. Dense search compares the meanings of the query and chunks using vectors. BM25 gives weight to matching words. Hybrid search combines both rankings by adding `1 / (60 + rank)` for each appearance. Hybrid rerank checks those candidates again with MiniLM reading each question and passage together.
3. The application checks the top passages for relevance. If they are too weak, it can abstain without calling Ollama. Otherwise it sends the question and the passages, clearly marked as data, to the loopback model.
4. Ollama drafts the answer with chunk IDs. The answer parser accepts only IDs from the passages actually sent, and it marks missing citations. A valid citation links to a real passage. Verification separately checks whether that passage supports the wording of the claim.
5. The verifier separates clearly independent claims and reranks one- to three-sentence evidence windows. DeBERTa scores each passage as the premise and the claim as the hypothesis. It reads the label order from the model config. The backend applies the configured thresholds and saves the exact windows and scores.
6. The UI shows **Supported**, **Unsupported** or **Conflicting**. When strong support and contradiction both appear, it shows both. **Sources disagree** additionally requires opposing passages from different documents and a direct contradiction check with matching explicit applicability markers. The predictions can be wrong. The passage panel lets the reader check the text.

## Which module does what?

| Module | Role |
| --- | --- |
| `backend/main.py`, `config.py` | Create FastAPI, start a single worker, load `.env`, and serve the built React app. |
| `backend/api/auth.py`, `auth_limits.py` | Create accounts, hash passwords, check login rates, manage sessions and require CSRF tokens on signed-in writes. |
| `backend/api/collections.py`, `documents.py` | Manage the signed-in owner's collections and document uploads, status, retry and deletion. |
| `backend/api/search.py`, `ask.py` | Validate search or answer requests, queue them and return the completed result. |
| `backend/api/workspace.py`, `schemas.py`, `errors.py` | Return model status and owner-checked citation passages. Define shared response fields and JSON errors. |
| `backend/ingestion/upload.py` | Stream a multipart upload to disk, limiting file size, detecting types and keeping a result per file. |
| `backend/ingestion/extract.py`, `worker.py` | Read PDF, DOCX and TXT. The worker writes canonical text and segments, advances the queue and records progress or failures. |
| `backend/indexing/chunks.py`, `service.py` | Split the extracted text into token-sized chunks, keep source spans and checkpoint vector writes. |
| `backend/indexing/embeddings.py`, `vectors.py`, `bm25.py` | Run BGE on CPU, store vectors in Chroma with cosine distance, and score matching terms from SQLite. |
| `backend/retrieval/scope.py`, `search.py` | Enforce owner and document filters, run the four ranking modes and validate the resulting chunk IDs. |
| `backend/retrieval/reranker.py`, `jobs.py` | Score question–passage pairs with MiniLM and manage queued search results. |
| `backend/generation/ollama.py`, `__main__.py` | Call the installed Ollama model over loopback, report connection or model errors, and provide a command-line model check. |
| `backend/generation/answer.py`, `jobs.py` | Build the prompt, validate citations, run the answer job and save the answer and claims in a transaction. |
| `backend/generation/document_tasks.py` | Summarise bounded batches, check the combined summary against cited text, and retrieve each comparison table cell within one document. |
| `backend/verification/claims.py`, `nli.py`, `verify.py` | Find exact evidence windows, score premise–hypothesis pairs on CPU and decide which evidence and label to show. |
| `backend/verification/conflicts.py` | Check explicit dates, versions and conditions, then test the two passages for contradiction in both directions. |
| `backend/storage/db.py`, `schema.sql`, `documents.py` | Store user-owned records, define their relationships and coordinate file/index cleanup and recovery. |
| `frontend/src/main.jsx`, `App.jsx`, `api.js` | Mount React, handle login and collection state, and call the same-origin FastAPI endpoints. |
| `frontend/src/LibraryPanel.jsx`, `QuestionPanel.jsx` | Upload files, show progress, select documents and display the answer with citations. |
| `frontend/src/ClaimChecks.jsx`, `PassagePanel.jsx`, `styles.css` | Render the model's labels and evidence, highlight source text and style the workspace. |
| `frontend/src/DocumentTools.jsx` | Offer Ask, Summarise and Compare. Poll document jobs and send a clicked table citation to the existing passage panel. |
| `eval/inputs.py`, `metrics.py`, `workload.py` | Read human annotations, find quotes by source and score the real pipeline in fresh local indexes. |
| `eval/run.py`, `report.py` | Run evaluation workloads and write CSVs, charts, settings and a repeatability check. |
| `eval/conflicts.py` | Score conflict predictions against hand-labelled passage pairs and report precision, recall, F1 and the confusion matrix. |
| `tests/`, `setup.ps1`, `start.bat` | Verify behavior, install desktop dependencies and models, then launch the built app. |

## Questions worth practising

- **Why save characters as well as pages?** A page is a useful navigation hint. Character offsets locate the precise substring, including when a chunk crosses a page boundary. DOCX preserves logical document structure, so its citations use paragraphs.
- **What happens if a file is removed during an answer?** Deletion invalidates work whose saved scope contained that file. The worker checks job state before publishing and drops the result if it was cancelled.
- **Why use both keyword and dense search?** Exact terms such as codes and dates can be important. Dense search can match paraphrases. Keeping the methods separate makes the comparison measurable.
- **What does the confidence score mean?** It is a model output used with a threshold. A claim or disagreement still needs to be checked against dates, groups and other conditions in the sources.
- **What can we claim from the demo?** A working upload-to-citation path, cited summaries and source-linked comparisons. The evaluation runners report research scores only after you provide annotations. Citation accuracy is a separate human review task.
