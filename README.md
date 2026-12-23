# Multi-Document RAG with Claim Verification and Source Traceability

Ask questions across PDF, DOCX and TXT files and inspect the passages behind each answer. The app combines keyword and semantic search, reranks the results, and uses local models to draft and check answers. Citations open the extracted text with a page, paragraph or line range.

```mermaid
flowchart LR
    Browser[React workspace] <-->|Same-origin API| API[FastAPI and account sessions]
    API --> Worker[Background worker]
    Worker --> Extract[Extract text and source offsets]
    Extract --> Chunk[Split text into passages]
    Chunk --> SQLite[(SQLite text, locations and BM25)]
    Chunk --> Chroma[(Chroma CPU embeddings)]
    Worker --> Search[Hybrid retrieval and CPU reranking]
    SQLite --> Search
    Chroma --> Search
    Search --> Ollama[Local Ollama answer]
    Ollama --> Verify[CPU claim verification]
    Verify --> SQLite
    API -->|Citation lookup| SQLite
```

## Set up on Windows

Install Git, 64-bit Python 3.11, Node.js 24 LTS with npm, and Ollama for Windows. Open a new PowerShell window so those programs are on `PATH`. The first setup needs internet access and several gigabytes of free disk space. [Git for Windows](https://git-scm.com/install/windows) · [Python for Windows](https://www.python.org/downloads/windows/) · [Node.js](https://nodejs.org/en/download) · [Ollama for Windows](https://docs.ollama.com/windows)

```powershell
git clone https://github.com/lavanHarsha/RAG_proj.git
Set-Location .\RAG_proj
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Use a checkout containing this README and both scripts. If you already have that folder, run the setup command from its root. To select a Python installation explicitly, add `-PythonExe 'C:\path\to\python.exe'`. The execution policy argument applies to that PowerShell process.

Setup creates `.env` from `.env.example` on first run, installs pinned dependencies into `.venv`, builds the React app, downloads the BGE embedding, MiniLM reranker and DeBERTa verification weights, then pulls the configured local Ollama model. The default is `qwen2.5:3b`. If setup is interrupted, rerun the same command.

## Run the demo

1. Open Ollama for Windows if it is closed. Run `.\start.bat` from the project folder.
2. Open [http://localhost:8000/](http://localhost:8000/) in Edge or Chrome. FastAPI serves the built React app and the API on the same port. Use the `localhost` URL so the default origin check accepts sign-in and uploads.
3. Create an account and a collection. Drop a text-based PDF, a DOCX and a TXT file into the left panel, upload them and wait for **Ready**.
4. Ask a question whose answer is explicitly stated in a file. Click a numbered citation and compare the highlighted passage with the original. Repeat with the document filter, then ask a question that needs two files.
5. Open **Evidence** below a claim to inspect the text and scores behind its label. Delete a demo document with confirmation, then sign out and sign back in to see your collections.

Use **Summarise** to read a ready document in sections and open its summary citations. Use **Compare** to choose two ready documents and up to five aspects. Each filled table cell opens the exact quoted passage. A **Possible inconsistency** flag means the local model predicted contradiction in both directions and the applicability checks found no differing qualifiers. Review both passages before relying on the flag.

Stop FastAPI with **Ctrl+C** in its terminal. The API reference is [http://localhost:8000/docs](http://localhost:8000/docs). The test suite runs with `& .\.venv\Scripts\python.exe -m pytest -q` from the project root.

### Offline check on a second laptop

Complete setup while connected. Close the app, disconnect Wi-Fi and Ethernet on that laptop, then open Ollama and run `.\start.bat`. Repeat the three-format upload, answer and citation flow in the React workspace. The interactive API reference at `/docs` uses CDN assets. After restarting FastAPI, sign in, open the existing collection and ask again. Record the Windows version, model status and observed outcomes. Second-laptop verification is pending.

## Privacy and storage

- FastAPI listens on `127.0.0.1` and the default launch uses a browser on the same laptop. Ollama receives the question and selected passages over loopback. The installed CPU models run in the backend process. Setup downloads models and packages over the internet.
- Originals, extracted text, the database, the vector index and saved answers live under the configured `DATA_FOLDER`, default `data/`. The web server serves the built frontend and owner-checked API resources. File and collection deletion remove their derived records and queue physical cleanup.
- Accounts use Argon2id password hashes, expiring session cookies and CSRF checks. Backend ownership checks apply to documents, retrieval and citation lookups. Keep `.env` and the data folder private. Anyone with filesystem access to that folder can read its contents.
- The supplied launcher binds to loopback. Public tunnel configuration and validation remain open. Ollama is the implemented generation provider.

## Demo checks on the development laptop

On December 23, 2026, the Windows setup completed in a clean local clone with the current working changes copied in. The folder started without a virtual environment, frontend build, app data or CPU model files. Setup installed the packages, built React and downloaded all three CPU models. The `ollama pull` step completed using the laptop's existing Ollama installation and model store. All 67 pytest tests passed in that folder.

| Check | Observed result |
| --- | --- |
| Real answers and citations for PDF, DOCX and TXT | Edge opened the highlighted extracted passage with page, paragraph and line metadata. Claim labels appeared for the generated answers. One hybrid-rerank answer cited both the PDF and DOCX. |
| Wrong type and scanned PDF | A text file named `.pdf` was rejected. An image-only PDF reached **Failed** with a message explaining that it had no selectable text. |
| File size limit | A 200,000,001-byte input was rejected. A 199,000,982-byte PDF reached **Ready**. Most of the PDF's size came from an uncompressed stream, with a small amount of extractable text. |
| 50 files in one upload | The browser submitted one multipart batch. All 50 distinct TXT files reached **Ready**. |
| Ollama stopped and model missing | The API returned `503` with separate `ollama_unavailable` and `model_not_downloaded` responses. This used a separate local Ollama process with an empty model directory. |
| Empty collection | The question button was disabled in the browser. A direct API request returned an abstention with an empty source list and no generation call. |
| Restart | A restart through `start.bat` preserved both collections and the 50 indexed files. A new question still opened a PDF citation. |

The browser test allowed only loopback requests and the Python test process blocked non-loopback connections. This was on the development laptop.

## Evaluation results

The hand-labelled evaluation is pending. This checkout has header-only annotation templates. Precision, recall, NLI accuracy, refusal rates and the 10/50/100-document benchmark require the annotated corpus. Use `python -m eval.conflicts` to score the conflict decision on hand-labelled passage pairs. The [evaluation protocol](eval/protocol.md) explains both commands and the input formats.

The functional tests check source offsets, isolation between accounts, retrieval ranking, abstention and claim labels. The retrieval repeatability smoke check rebuilt two indexes of the project PDF and returned identical ranks and scores in all four modes. It used no research labels.

## Zeroth Review objectives

| Objective | Status | Proof and remaining work |
| --- | --- | --- |
| 1. Ingest PDF, DOCX and TXT with source locations | Done | The clean-clone browser test showed page, paragraph and line ranges. [Ingestion tests](tests/test_ingestion.py) check exact offsets, two-column PDF order and DOCX table order. [Index tests](tests/test_indexing.py) check chunk locations and persistence. |
| 2. Answer across documents using hybrid retrieval and cite exact source passages | Done | The clean-clone browser test opened PDF and DOCX citations from one hybrid-rerank answer. [Retrieval tests](tests/test_retrieval.py) check all modes and collection filters. [Answer tests](tests/test_ask.py) and [passage tests](tests/test_workspace.py) check citation validation, highlights and ownership. |
| 3. Summarise and compare documents, flagging conflicts | Done | An Edge test opened both filled comparison cells and a DOCX summary citation using the local models. The comparison showed a simulated policy inconsistency. [Document task tests](tests/test_document_tasks.py) check bounded prompts, independently retrieved evidence and applicability checks. |
| 4. Verify each claim and evaluate retrieval, citation accuracy and conflict detection | Partial | [Claim tests](tests/test_verification.py) cover support, contradiction, unrelated evidence and mixed evidence. The [evaluation runner](eval/run.py) and [conflict scorer](eval/conflicts.py) accept human labels. Hand-labelled results and citation accuracy scoring remain open. |

The four objectives are listed on page 2 of the [Zeroth Review](docs/24BCS0176_Zeroth_Review_final2.pdf).

## Limitations

- PDFs need a readable text layer. Scans require OCR outside this app. DOCX citations use headings and paragraph numbers because page numbers depend on layout.
- Defaults allow 200 MB per file, 50 files per upload, 100 documents per collection and 250 per account. Input size and extracted text length also affect extraction and indexing time. The laptop runs model jobs serially.
- A small model can omit citations, miss relevant text or misread a qualification. Claim labels are model predictions. Check the quoted source before relying on an answer.
- Long summaries sample across the document when it exceeds the section-processing budget. The UI reports the number of indexed passages considered. Comparison uses text-based checks for explicit applicability markers, which can miss implied conditions or overlook that different date ranges overlap.
- The project is a local prototype for English documents. See [Viva notes](docs/VIVA.md) for how each module works.
