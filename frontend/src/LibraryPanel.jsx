import { useEffect, useRef, useState } from "react";
import { sendFiles } from "./api.js";

const units = { pdf: "pages", docx: "paragraphs", txt: "lines" };

function DocumentRow({ document, onDelete, onRetry }) {
  const [pending, setPending] = useState(false);
  const { status, filename, type, processed_units: processed, total_units: total,
    indexed_chunks: indexed, total_chunks: chunks } = document;

  async function act(action) {
    setPending(true);
    try {
      await action(document.id);
    } finally {
      setPending(false);
    }
  }

  return (
    <li className="document-item">
      <div className="flex items-start justify-between gap-2">
        <strong className="document-name wrap">{filename}</strong>
        <span className={`state state-${status}`}>{status === "uploaded" ? "Queued" : status}</span>
      </div>
      {status === "extracting" && <>
        <p className="muted">{processed}{total ? ` / ${total}` : ""} {units[type]}</p>
        <progress value={total ? processed : undefined} max={total || undefined} aria-label={`Extracting ${filename}`} />
      </>}
      {status === "indexing" && <>
        <p className="muted">{chunks ? `${indexed} / ${chunks} chunks` : "Preparing chunks"}</p>
        <progress value={chunks ? indexed : undefined} max={chunks || undefined} aria-label={`Indexing ${filename}`} />
      </>}
      {document.error && <p className="error" role="status">{document.error}</p>}
      <div className="document-actions flex flex-wrap gap-3">
        {document.can_retry && <button type="button" className="text-button" disabled={pending}
          aria-label={`Retry indexing ${filename}`} onClick={() => act(onRetry)}>Retry</button>}
        <button type="button" className="text-button destructive" disabled={pending}
          aria-label={`Delete ${filename}`} onClick={() => {
            if (window.confirm(`Delete ${filename}? Answers based on this document will also be removed.`)) act(onDelete);
          }}>Delete</button>
      </div>
    </li>
  );
}

function UploadForm({ collection, limits, csrf, onBusy, onRefresh, onUnauthorized }) {
  const [files, setFiles] = useState([]);
  const [progress, setProgress] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [feedback, setFeedback] = useState([]);
  const [error, setError] = useState("");
  const input = useRef(null);
  const request = useRef(null);
  const dragDepth = useRef(0);
  const busy = progress !== null;

  useEffect(() => () => request.current?.abort(), []);

  function choose(chosen) {
    if (busy) return;
    setFiles(Array.from(chosen));
    setFeedback([]);
    setError("");
  }

  async function submit(event) {
    event.preventDefault();
    if (!files.length || !limits || busy) return;
    setError("");
    setFeedback([]);
    if (files.length > limits.max_files_per_upload) {
      setError(`Choose at most ${limits.max_files_per_upload} files per upload.`);
      return;
    }
    const controller = new AbortController();
    request.current = controller;
    setProgress(0);
    onBusy(true);
    try {
      const result = await sendFiles(collection.id, files, csrf, setProgress, controller.signal);
      setFeedback(result.files.filter((item) => item.error || item.duplicate));
      if (result.error) setError(result.error.message);
      setFiles([]);
      input.current.value = "";
      onRefresh();
    } catch (failure) {
      if (failure.name === "AbortError") return;
      if (failure.status === 401) onUnauthorized();
      else setError(failure.message);
      onRefresh();
    } finally {
      if (!controller.signal.aborted) {
        setProgress(null);
        onBusy(false);
      }
    }
  }

  return (
    <form className="upload-form" onSubmit={submit}>
      <div className={`drop-zone${dragging ? " dragging" : ""}`}
        onDragEnter={(event) => {
          event.preventDefault();
          if (!busy && event.dataTransfer.types.includes("Files")) {
            dragDepth.current += 1;
            setDragging(true);
          }
        }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={(event) => {
          event.preventDefault();
          dragDepth.current = Math.max(0, dragDepth.current - 1);
          if (!dragDepth.current) setDragging(false);
        }}
        onDrop={(event) => {
          event.preventDefault();
          dragDepth.current = 0;
          setDragging(false);
          if (event.dataTransfer.files.length) choose(event.dataTransfer.files);
        }}>
        <p>Drop files here</p>
        <p id="upload-help" className="muted">PDF, DOCX or TXT</p>
        <input id="files" ref={input} type="file" multiple accept=".pdf,.docx,.txt" className="sr-only"
          aria-label="Upload files" aria-describedby="upload-help" tabIndex={-1} disabled={busy}
          onChange={(event) => choose(event.target.files)} />
        <button type="button" className="secondary" disabled={busy} onClick={() => input.current.click()}>Choose files</button>
      </div>
      {files.length > 0 && <>
        <ul className="upload-files" aria-label="Files selected for upload">
          {files.map((file, index) => <li className="wrap" key={`${file.name}-${index}`}>{file.name}</li>)}
        </ul>
        <button className="primary" disabled={busy || !limits}>
          {busy ? "Uploading…" : `Upload ${files.length} ${files.length === 1 ? "file" : "files"}`}
        </button>
      </>}
      {busy && <div className="upload-meter" aria-live="polite">
        <span className="muted">{progress === 100 ? "Finishing upload…" : `Sending files · ${progress}%`}</span>
        <progress value={progress} max={100} aria-label="Batch upload progress" />
      </div>}
      {error && <p className="error notice" role="alert">{error}</p>}
      {feedback.length > 0 && <ul className="upload-feedback" aria-live="polite">
        {feedback.map((item, index) => <li className={item.error ? "error" : "muted"} key={index}>
          <strong className="wrap">{item.filename}</strong> {item.error?.message || "Already in this collection."}
        </li>)}
      </ul>}
    </form>
  );
}

export function LibraryPanel({ collections, collection, documents, limits, csrf, initialLoading,
  uploading, onBusy, onSelect, onCreate, onDeleteCollection, onDeleteDocument, onRetryDocument,
  onRefresh, onUnauthorized, documentsError }) {
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [pending, setPending] = useState(false);
  const showCreate = creating || (!initialLoading && collections.length === 0);

  async function create(event) {
    event.preventDefault();
    if (!name.trim() || pending) return;
    setPending(true);
    try {
      if (await onCreate(name.trim())) {
        setName("");
        setCreating(false);
      }
    } finally {
      setPending(false);
    }
  }

  return (
    <aside className="panel library min-w-0" aria-labelledby="collections-title">
      <div className="panel-heading flex items-center justify-between gap-2">
        <h2 id="collections-title">Collections</h2>
        {!showCreate && <button type="button" className="text-button" disabled={uploading || initialLoading}
          onClick={() => setCreating(true)}>New collection</button>}
      </div>
      <div className="library-section">
        {initialLoading ? <p className="muted">Loading collections…</p> : (
          <nav className="collection-list" aria-label="Collections">
            {collections.map((item) => <button type="button" className="collection" key={item.id}
              disabled={uploading} aria-current={item.id === collection?.id ? "true" : undefined}
              onClick={() => onSelect(item.id)}>{item.name}</button>)}
          </nav>
        )}
        {showCreate && <form className="collection-form" onSubmit={create}>
          <label htmlFor="collection-name">Collection name</label>
          <input id="collection-name" required maxLength={120} value={name}
            onChange={(event) => setName(event.target.value)} />
          <div className="flex flex-wrap gap-2">
            <button className="primary" disabled={pending || uploading || !name.trim()}>Create collection</button>
            {collections.length > 0 && <button type="button" className="text-button" onClick={() => {
              setCreating(false); setName("");
            }}>Cancel</button>}
          </div>
        </form>}
      </div>
      {collection && <section className="library-section documents-block" aria-labelledby="documents-title">
        <div className="flex items-center justify-between gap-2">
          <h2 id="documents-title">Documents</h2>
          <button type="button" className="text-button destructive" disabled={uploading}
            onClick={() => {
              if (window.confirm(`Delete ${collection.name} and all its documents and answers?`)) onDeleteCollection(collection.id);
            }}>Delete collection</button>
        </div>
        {limits && <p className="muted limits">
          {limits.max_file_mb} MB per file · {limits.max_files_per_upload} files per upload<br />
          {documents?.length ?? "…"} / {limits.max_docs_per_collection} in collection · {limits.documents_used} / {limits.max_docs_per_user} in account
        </p>}
        <UploadForm key={collection.id} collection={collection} limits={limits} csrf={csrf}
          onBusy={onBusy} onRefresh={onRefresh} onUnauthorized={onUnauthorized} />
        {documentsError && <p className="error notice" role="alert">{documentsError}</p>}
        {!documents && !documentsError && <p className="muted">Loading documents…</p>}
        {documents?.length === 0 && <p className="muted">No documents in this collection yet.</p>}
        {documents?.length > 0 && <ul className="document-list">
          {documents.map((document) => <DocumentRow key={document.id} document={document}
            onDelete={onDeleteDocument} onRetry={onRetryDocument} />)}
        </ul>}
      </section>}
    </aside>
  );
}
