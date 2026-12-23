import { useEffect, useState } from "react";
import { api, sendFiles } from "./api.js";

const inProgress = new Set(["uploaded", "extracting", "indexing"]);
const unitNames = { pdf: "pages", docx: "paragraphs", txt: "lines" };

function AccountForm({ onLogin }) {
  const [signup, setSignup] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  async function submit(event) {
    event.preventDefault();
    const credentials = Object.fromEntries(new FormData(event.currentTarget));
    setPending(true);
    setError("");
    try {
      if (signup) await api("/auth/signup", { method: "POST", data: credentials });
      onLogin(await api("/auth/login", { method: "POST", data: credentials }));
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  return (
    <main className="auth panel">
      <h1>{signup ? "Create an account" : "Sign in"}</h1>
      <form onSubmit={submit}>
        <label>Username<input name="username" required minLength={3} maxLength={64} autoComplete="username" /></label>
        <label>Password<input name="password" type="password" required minLength={signup ? 15 : 1}
          autoComplete={signup ? "new-password" : "current-password"} maxLength={128} /></label>
        {signup && <p className="muted">Use at least 15 characters for your password.</p>}
        {error && <p className="error" role="alert">{error}</p>}
        <button disabled={pending}>{signup ? "Create account" : "Sign in"}</button>
      </form>
      <button className="quiet" onClick={() => { setSignup(!signup); setError(""); }}>
        {signup ? "Already have an account? Sign in" : "Create an account"}
      </button>
    </main>
  );
}

function DocumentRow({ document, onDelete, onRetry }) {
  const { status, type, processed_units: processed, total_units: total,
    indexed_chunks: indexed, total_chunks: chunkCount } = document;
  const [pending, setPending] = useState(false);

  async function remove() {
    if (!window.confirm(`Delete ${document.filename}?`)) return;
    setPending(true);
    try {
      await onDelete(document.id);
    } finally {
      setPending(false);
    }
  }

  async function retry() {
    setPending(true);
    try {
      await onRetry(document.id);
    } finally {
      setPending(false);
    }
  }

  return (
    <li className="document-item">
      <div className="document-name">
        <strong>{document.filename}</strong>
        <span className="muted">{type.toUpperCase()} · {new Intl.NumberFormat(undefined, {
          maximumFractionDigits: 1,
        }).format(document.stored_bytes / 1_000_000)} MB</span>
      </div>
      <div className="document-progress">
        <span className={`state state-${status}`}>{status === "uploaded" ? "Queued" : status}</span>
        {document.error && <p className="error">{document.error}</p>}
        {(status === "extracting" || status === "ready") && (
          <p className="muted">{processed}{total && status === "extracting" ? ` / ${total}` : ""} {unitNames[type]}</p>
        )}
        {status === "extracting" && (total
          ? <progress value={processed} max={total} aria-label={`Extracting ${document.filename}`} />
          : <progress aria-label={`Extracting ${document.filename}`} />)}
        {status === "indexing" && (chunkCount
          ? <>
            <p className="muted">{indexed} / {chunkCount} chunks</p>
            <progress value={indexed} max={chunkCount} aria-label={`Indexing ${document.filename}`} />
          </>
          : <><p className="muted">Preparing chunks</p><progress aria-label={`Preparing ${document.filename}`} /></>)}
        {status === "ready" && <p className="muted">{indexed} indexed chunks</p>}
      </div>
      <div className="document-actions">
        {document.can_retry && <button type="button" className="quiet" disabled={pending}
          aria-label={`Retry indexing ${document.filename}`} onClick={retry}>Retry</button>}
        <button type="button" className="quiet remove" disabled={pending}
          aria-label={`Delete ${document.filename}`} onClick={remove}>Delete</button>
      </div>
    </li>
  );
}

function Workspace({ session, onLogout }) {
  const [collections, setCollections] = useState([]);
  const [activeId, setActiveId] = useState("");
  const [limits, setLimits] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [files, setFiles] = useState([]);
  const [upload, setUpload] = useState(null);
  const [feedback, setFeedback] = useState([]);
  const [error, setError] = useState("");
  const csrf = session.csrf_token;
  const active = collections.find((collection) => collection.id === activeId);

  function report(failure) {
    if (failure.status === 401) onLogout();
    else setError(failure.message);
  }

  useEffect(() => {
    let current = true;
    Promise.all([api("/collections"), api("/usage")]).then(([list, usage]) => {
      if (!current) return;
      setCollections(list);
      setActiveId(list[0]?.id || "");
      setLimits(usage);
    }).catch((failure) => { if (current) report(failure); });
    return () => { current = false; };
  }, []);

  useEffect(() => {
    if (!activeId) return;
    let current = true;
    async function poll() {
      try {
        const list = await api(`/collections/${activeId}/documents`);
        if (current) setDocuments(list);
      } catch (failure) {
        if (current) report(failure);
      }
    }
    poll();
    const timer = setInterval(poll, 1600);
    return () => { current = false; clearInterval(timer); };
  }, [activeId]);

  function select(id) {
    setActiveId(id);
    setDocuments([]);
    setFiles([]);
    setFeedback([]);
    setError("");
  }

  async function create(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const name = new FormData(form).get("name");
    try {
      const collection = await api("/collections", { method: "POST", data: { name }, csrf });
      setCollections((list) => [...list, collection]);
      select(collection.id);
      form.reset();
    } catch (failure) {
      report(failure);
    }
  }

  async function submitUpload(event) {
    event.preventDefault();
    const form = event.currentTarget;
    setError("");
    setFeedback([]);
    if (!files.length || !limits) return;
    if (files.length > limits.max_files_per_upload) {
      setError(`Choose at most ${limits.max_files_per_upload} files per upload.`);
      return;
    }
    setUpload(0);
    try {
      const result = await sendFiles(activeId, files, csrf, setUpload);
      setFeedback(result.files.filter((file) => file.error || file.duplicate));
      if (result.error) setError(result.error.message);
      setDocuments(await api(`/collections/${activeId}/documents`));
      setLimits(await api("/usage"));
      setFiles([]);
      form.reset();
    } catch (failure) {
      report(failure);
    } finally {
      setUpload(null);
    }
  }

  async function deleteDocument(id) {
    try {
      await api(`/documents/${id}`, { method: "DELETE", csrf });
      setDocuments((list) => list.filter((document) => document.id !== id));
      setLimits(await api("/usage"));
    } catch (failure) {
      report(failure);
    }
  }

  async function retryDocument(id) {
    try {
      const updated = await api(`/documents/${id}/retry`, { method: "POST", csrf });
      setDocuments((list) => list.map((document) => document.id === id ? updated : document));
    } catch (failure) {
      report(failure);
    }
  }

  async function logout() {
    try {
      await api("/auth/logout", { method: "POST", csrf });
      onLogout();
    } catch (failure) {
      report(failure);
    }
  }

  return (
    <>
      <header className="masthead">
        <span className="wordmark">Document Workspace</span>
        <div><span>{session.username}</span><button className="quiet" onClick={logout}>Sign out</button></div>
      </header>
      <main className="workspace">
        <aside className="panel sidebar">
          <h2>Collections</h2>
          <nav aria-label="Collections">
            {collections.map((collection) => <button className="collection" key={collection.id}
              disabled={upload !== null} aria-current={collection.id === activeId ? "true" : undefined}
              onClick={() => select(collection.id)}>{collection.name}</button>)}
          </nav>
          <form onSubmit={create}>
            <label>New collection<input name="name" required maxLength={120} /></label>
            <button disabled={upload !== null}>Create collection</button>
          </form>
        </aside>
        <section className="main-column" aria-label="Document management">
          <h1>{active?.name || "Documents"}</h1>
          {limits && <dl className="limits">
            <div><dt>File size</dt><dd>{limits.max_file_mb} MB</dd></div>
            <div><dt>Files per upload</dt><dd>{limits.max_files_per_upload}</dd></div>
            <div><dt>Collection documents</dt><dd>{documents.length} / {limits.max_docs_per_collection}</dd></div>
            <div><dt>Account documents</dt><dd>{limits.documents_used} / {limits.max_docs_per_user}</dd></div>
          </dl>}
          {error && <p className="error notice" role="alert">{error}</p>}
          {active ? <>
            <form key={activeId} className="panel upload" onSubmit={submitUpload}>
              <label htmlFor="files">Upload documents</label>
              <p className="muted" id="upload-help">Choose PDF, DOCX, or TXT files. Originals are stored privately on this server.</p>
              <div className="upload-controls">
                <input id="files" type="file" multiple accept=".pdf,.docx,.txt" aria-describedby="upload-help"
                  disabled={upload !== null} onChange={(event) => setFiles(Array.from(event.target.files))} />
                <button disabled={!files.length || upload !== null || !limits}>Upload{files.length ? ` ${files.length}` : ""}</button>
              </div>
              {upload !== null && <div className="upload-meter" aria-live="polite">
                <span>{upload === 100 ? "Finishing upload" : `Sending files · ${upload}%`}</span>
                <progress value={upload} max="100" aria-label="Upload progress" />
              </div>}
            </form>
            {feedback.length > 0 && <ul className="panel feedback" aria-live="polite">
              {feedback.map((item, index) => <li key={index} className={item.error ? "error" : "muted"}>
                <strong>{item.filename}</strong> {item.error ? item.error.message : "Already in this collection."}
              </li>)}
            </ul>}
            <section className="panel documents">
              <h2>Documents <span>{documents.some((document) => inProgress.has(document.status))
                ? `${documents.filter((document) => inProgress.has(document.status)).length} in progress` : ""}</span></h2>
              {documents.length
                ? <ul>{documents.map((document) => <DocumentRow key={document.id} document={document}
                    onDelete={deleteDocument} onRetry={retryDocument} />)}</ul>
                : <p className="muted empty">This collection has no documents yet.</p>}
            </section>
          </> : <p className="panel empty">Create a collection to start uploading documents.</p>}
        </section>
      </main>
    </>
  );
}

export function App() {
  const [session, setSession] = useState(undefined);
  useEffect(() => { api("/auth/me").then(setSession).catch(() => setSession(null)); }, []);
  if (session === undefined) return <main className="auth panel">Loading…</main>;
  if (!session) return <AccountForm onLogin={setSession} />;
  return <Workspace session={session} onLogout={() => setSession(null)} />;
}
