import { useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { ClaimChecks } from "./ClaimChecks.jsx";

export function QuestionPanel({ collection, documents, csrf, onCitation, onClearPassage, onUnauthorized }) {
  const [question, setQuestion] = useState("");
  const [selected, setSelected] = useState(null);
  const [answer, setAnswer] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const request = useRef(null);
  const ready = documents.filter((document) => document.status === "ready");
  const selectedIds = ready.filter((document) => selected === null || selected.includes(document.id)).map(({ id }) => id);
  const sources = new Map(answer?.sources.map((source, index) => [source.chunk_id, { source, number: index + 1 }]));

  useEffect(() => () => request.current?.abort(), []);

  function toggle(documentId) {
    setSelected(selectedIds.includes(documentId)
      ? selectedIds.filter((id) => id !== documentId)
      : [...selectedIds, documentId]);
  }

  async function submit(event) {
    event.preventDefault();
    if (!collection || !selectedIds.length || !question.trim() || pending) return;
    const controller = new AbortController();
    request.current = controller;
    onClearPassage();
    setAnswer(null);
    setError("");
    setPending(true);
    try {
      const data = { question: question.trim(), collection_id: collection.id };
      if (selected !== null) data.document_ids = selectedIds;
      setAnswer(await api("/ask", { method: "POST", data, csrf, signal: controller.signal }));
    } catch (failure) {
      if (failure.name === "AbortError") return;
      if (failure.status === 401) onUnauthorized();
      else setError(failure.message);
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }

  return (
    <section className="panel question-panel min-w-0" aria-labelledby="question-title">
      <div className="panel-heading">
        <h1 id="question-title">Ask your documents</h1>
        {collection && <p className="muted wrap">{collection.name}</p>}
      </div>
      <form className="question-form grid gap-4" onSubmit={submit}>
        <label htmlFor="question">Question</label>
        <textarea id="question" rows={4} placeholder="What is the deadline stated in the policy?"
          required maxLength={2000} disabled={!collection || pending}
          value={question} onChange={(event) => setQuestion(event.target.value)} />
        <details className="document-filter">
          <summary>Document filter <span>{selected === null ? "All ready documents" : `${selectedIds.length} selected`}</span></summary>
          <fieldset disabled={pending}>
            <legend className="sr-only">Choose documents for this question</legend>
            {ready.length === 0 ? <p className="muted">Ready documents will appear here.</p> : <>
              <label className="filter-option"><input type="checkbox" checked={selected === null}
                onChange={(event) => setSelected(event.target.checked ? null : [])} /> All ready documents</label>
              {ready.map((document) => <label className="filter-option wrap" key={document.id}>
                <input type="checkbox" checked={selectedIds.includes(document.id)}
                  onChange={() => toggle(document.id)} /> {document.filename}
              </label>)}
            </>}
          </fieldset>
        </details>
        <div className="flex flex-wrap items-center gap-3">
          <button className="primary" disabled={!collection || pending || !selectedIds.length || !question.trim()}>
            {pending ? "Answering…" : "Ask question"}
          </button>
          {collection && !selectedIds.length && <span className="muted">
            {ready.length ? "Select at least one document." : "Upload a document and wait for it to be ready."}
          </span>}
        </div>
      </form>
      <div className="answer-panel" aria-live="polite" aria-busy={pending}>
        <h2>Answer</h2>
        {pending && <p className="muted loading"><span className="spinner" /> Finding evidence, answering, and checking claims…</p>}
        {error && <p className="error notice" role="alert">{error}</p>}
        {!pending && !error && !answer && <p className="muted">
          {collection ? "Ask a question to see an answer and its citations." : "Create a collection to get started."}
        </p>}
        {answer && (answer.sentences.length ? <div className="answer-text">
          {answer.claims?.length > 0 && <p className="muted prediction-notice">
            Claim labels are model predictions. Use the source passages to check the answer.
          </p>}
          {answer.sentences.map((sentence, index) => <div className="answer-statement" key={index}>
            <p>
              {sentence.text}
              {sentence.chunk_ids.map((id) => {
                const citation = sources.get(id);
                return citation && <button type="button" className="citation" key={id}
                  aria-label={`Open citation ${citation.number}`} onClick={() => onCitation(citation)}>
                  {citation.number}
                </button>;
              })}
              {sentence.missing_citation && <span className="missing">Citation missing</span>}
            </p>
            <ClaimChecks claims={(answer.claims || []).filter((claim) => claim.sentence_index === index)}
              sentence={sentence} sources={sources} onCitation={onCitation} />
          </div>)}
        </div> : <p className="answer-text">{answer.answer}</p>)}
      </div>
    </section>
  );
}
