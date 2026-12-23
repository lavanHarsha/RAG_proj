import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { LibraryPanel } from "./LibraryPanel.jsx";
import { PassagePanel } from "./PassagePanel.jsx";
import { DocumentTools } from "./DocumentTools.jsx";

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
      <p className="wordmark">Document Workspace</p>
      <h1>{signup ? "Create an account" : "Sign in"}</h1>
      <form className="grid gap-3" onSubmit={submit}>
        <label htmlFor="username">Username</label>
        <input id="username" name="username" required minLength={3} maxLength={64} autoComplete="username" />
        <label htmlFor="password">Password</label>
        <input id="password" name="password" type="password" required minLength={signup ? 15 : 1}
          autoComplete={signup ? "new-password" : "current-password"} maxLength={128} />
        {signup && <p className="muted">Use at least 15 characters.</p>}
        {error && <p className="error notice" role="alert">{error}</p>}
        <button className="primary" disabled={pending}>{signup ? "Create account" : "Sign in"}</button>
      </form>
      <button type="button" className="text-button" disabled={pending}
        onClick={() => { setSignup(!signup); setError(""); }}>
        {signup ? "Already have an account? Sign in" : "Create an account"}
      </button>
    </main>
  );
}

function ModelStatus({ onUnauthorized }) {
  const [status, setStatus] = useState(null);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const next = await api("/model/status", { signal: controller.signal });
        if (!controller.signal.aborted) {
          setStatus(next);
          setUnavailable(false);
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          if (error.status === 401) onUnauthorized();
          else setUnavailable(true);
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 15000);
    }
    poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [onUnauthorized]);

  if (unavailable) return <p className="model-status muted" role="status">Model status unavailable</p>;
  if (!status) return <p className="model-status muted" role="status">Checking local model…</p>;
  return (
    <div className="model-status" role="status" title={status.detail || undefined}>
      <span className="status-pill"><span className={`dot ${status.ollama_running ? "dot-ready" : "dot-warning"}`} />
        {status.ollama_running ? "Ollama running" : "Ollama unavailable"}</span>
      <span className="status-pill"><span className={`dot ${status.model_downloaded ? "dot-ready" : "dot-warning"}`} />
        {status.model} {status.model_downloaded ? "downloaded" : "unavailable"}</span>
      {status.detail && <span className="muted model-detail">{status.detail}</span>}
    </div>
  );
}

function Workspace({ session, onLogout }) {
  const [collections, setCollections] = useState([]);
  const [activeId, setActiveId] = useState("");
  const [limits, setLimits] = useState(null);
  const [documents, setDocuments] = useState(null);
  const [documentsError, setDocumentsError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [initialLoading, setInitialLoading] = useState(true);
  const [loadFailed, setLoadFailed] = useState(false);
  const [initialVersion, reload] = useState(0);
  const [documentVersion, refreshDocuments] = useState(0);
  const [answerVersion, resetAnswer] = useState(0);
  const [error, setError] = useState("");
  const [passage, setPassage] = useState(null);
  const passageRequest = useRef(null);
  const csrf = session.csrf_token;
  const collection = collections.find(({ id }) => id === activeId);

  const report = useCallback((failure) => {
    if (failure.status === 401) onLogout();
    else setError(failure.message);
  }, [onLogout]);

  useEffect(() => {
    const controller = new AbortController();
    const signal = controller.signal;
    setInitialLoading(true);
    setLoadFailed(false);
    setError("");
    Promise.all([api("/collections", { signal }), api("/usage", { signal })]).then(([list, usage]) => {
      if (!signal.aborted) {
        setCollections(list);
        setActiveId(list[0]?.id || "");
        setLimits(usage);
      }
    }).catch((failure) => {
      if (!signal.aborted) {
        setLoadFailed(true);
        report(failure);
      }
    }).finally(() => { if (!signal.aborted) setInitialLoading(false); });
    return () => controller.abort();
  }, [initialVersion, report]);

  useEffect(() => {
    if (!activeId) return;
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const list = await api(`/collections/${activeId}/documents`, { signal: controller.signal });
        if (!controller.signal.aborted) {
          setDocuments(list);
          setDocumentsError("");
        }
      } catch (failure) {
        if (!controller.signal.aborted) {
          if (failure.status === 401) onLogout();
          else setDocumentsError(failure.message);
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1400);
    }
    poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [activeId, documentVersion, onLogout]);

  useEffect(() => () => passageRequest.current?.abort(), []);

  function clearPassage() {
    passageRequest.current?.abort();
    setPassage(null);
  }

  function select(id) {
    if (id === activeId) return;
    setActiveId(id);
    setDocuments(null);
    setDocumentsError("");
    setError("");
    clearPassage();
  }

  async function create(name) {
    try {
      const item = await api("/collections", { method: "POST", data: { name }, csrf });
      setCollections((list) => [...list, item]);
      select(item.id);
      return true;
    } catch (failure) {
      report(failure);
      return false;
    }
  }

  function refresh() {
    refreshDocuments((version) => version + 1);
    api("/usage").then(setLimits).catch(report);
  }

  async function removeCollection(id) {
    try {
      await api(`/collections/${id}`, { method: "DELETE", csrf });
      const remaining = collections.filter((item) => item.id !== id);
      setCollections(remaining);
      select(remaining[0]?.id || "");
      refresh();
    } catch (failure) {
      report(failure);
    }
  }

  async function removeDocument(id) {
    try {
      await api(`/documents/${id}`, { method: "DELETE", csrf });
      setDocuments((list) => list?.filter((document) => document.id !== id) || []);
      clearPassage();
      resetAnswer((version) => version + 1);
      refresh();
    } catch (failure) {
      report(failure);
    }
  }

  async function retryDocument(id) {
    try {
      await api(`/documents/${id}/retry`, { method: "POST", csrf });
      refreshDocuments((version) => version + 1);
    } catch (failure) {
      report(failure);
    }
  }

  async function openCitation(citation) {
    passageRequest.current?.abort();
    const controller = new AbortController();
    passageRequest.current = controller;
    setPassage({ ...citation, loading: true });
    try {
      const result = await api(`/chunks/${citation.source.chunk_id}`, { signal: controller.signal });
      if (!controller.signal.aborted) setPassage({ ...citation, passage: result });
    } catch (failure) {
      if (controller.signal.aborted) return;
      if (failure.status === 401) onLogout();
      else setPassage({ ...citation, error: failure.message });
    }
  }

  async function signOut() {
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
        <div className="header-content">
          <span className="wordmark">Document Workspace</span>
          <ModelStatus onUnauthorized={onLogout} />
          <div className="account flex items-center gap-3">
            <span className="wrap">{session.username}</span>
            <button type="button" className="secondary" onClick={signOut}>Sign out</button>
          </div>
        </div>
      </header>
      <main className="workspace">
        <p className="privacy-notice">Documents are stored and processed on this device.</p>
        {error && <div className="notice error flex flex-wrap items-center gap-3" role="alert">
          <span>{error}</span>
          {loadFailed && <button type="button" className="text-button" onClick={() => reload((version) => version + 1)}>Retry</button>}
        </div>}
        <div className="workspace-grid">
          <LibraryPanel collections={collections} collection={collection} documents={documents}
            limits={limits} csrf={csrf} initialLoading={initialLoading || loadFailed} uploading={uploading}
            onBusy={setUploading} onSelect={select} onCreate={create} onDeleteCollection={removeCollection}
            onDeleteDocument={removeDocument} onRetryDocument={retryDocument} onRefresh={refresh}
            onUnauthorized={onLogout} documentsError={documentsError} />
          <DocumentTools key={`${activeId}:${answerVersion}`} collection={collection} documents={documents || []}
            csrf={csrf} onCitation={openCitation} onClearPassage={clearPassage} onUnauthorized={onLogout} />
          <PassagePanel selection={passage} onClose={clearPassage} />
        </div>
      </main>
    </>
  );
}

export function App() {
  const [session, setSession] = useState(undefined);
  const [startupError, setStartupError] = useState("");
  const [version, reload] = useState(0);
  const logout = useCallback(() => setSession(null), []);

  useEffect(() => {
    const controller = new AbortController();
    setStartupError("");
    api("/auth/me", { signal: controller.signal }).then(setSession).catch((error) => {
      if (controller.signal.aborted) return;
      if (error.status === 401) setSession(null);
      else setStartupError(error.message);
    });
    return () => controller.abort();
  }, [version]);

  if (startupError) return <main className="auth panel">
    <h1>Workspace unavailable</h1>
    <p className="error" role="alert">{startupError}</p>
    <button type="button" className="primary" onClick={() => reload((value) => value + 1)}>Retry</button>
  </main>;
  if (session === undefined) return <main className="auth panel" role="status">Loading workspace…</main>;
  if (!session) return <AccountForm onLogin={setSession} />;
  return <Workspace session={session} onLogout={logout} />;
}
