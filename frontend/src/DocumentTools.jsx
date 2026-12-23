import { useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { QuestionPanel } from "./QuestionPanel.jsx";

const scopeLabels = { period: "Effective period", version: "Version", conditions: "Conditions" };
const conflictLabels = {
  possible_conflict: "Possible inconsistency",
  different_scope: "Different applicability",
  scope_unclear: "Scope unclear",
};

function SourceButtons({ item, sources, onCitation, context }) {
  return item.chunk_ids.map(id => {
    const source = sources.get(id);
    if (!source) return null;
    return <button key={id} type="button" className="citation" onClick={() => onCitation({ ...source, evidence: item.evidence })}
      aria-label={`Open source ${source.number}${context ? ` for ${context}` : ""}`}>
      {source.number}
    </button>;
  });
}

function Comparison({ result, sources, onCitation }) {
  return <>
    <p className="muted">Possible inconsistencies are model predictions. Open both passages to check their context.</p>
    <div className="comparison-scroll">
      <table className="comparison-table">
        <thead><tr><th scope="col">Aspect</th>{result.documents.map(doc =>
          <th key={doc.id} scope="col" className="wrap">{doc.filename}</th>)}</tr></thead>
        <tbody>{result.rows.map(row => <tr key={row.aspect}>
          <th scope="row" className="wrap">{row.aspect}
            {conflictLabels[row.conflict.status] && <div className="comparison-status">
              <span className={`claim-label ${row.conflict.status === "possible_conflict" ? "disagreement-label" : "mixed-label"}`}>
                {conflictLabels[row.conflict.status]}
              </span>
              {row.conflict.reason && <small className="muted">{row.conflict.reason}</small>}
            </div>}
          </th>
          {row.cells.map((cell, index) => <td key={result.documents[index].id} className="wrap">
            {cell ? <>
              <p>{cell.text}<SourceButtons item={cell} sources={sources} onCitation={onCitation}
                context={`${row.aspect} in ${result.documents[index].filename}`} /></p>
              {Object.entries(scopeLabels).map(([key, label]) => cell.scope[key]?.length > 0 &&
                <small className="muted comparison-qualifier" key={key}>{label} · {cell.scope[key].join(", ")}</small>)}
            </> : <span className="muted">Not found</span>}
          </td>)}
        </tr>)}</tbody>
      </table>
    </div>
  </>;
}

function Summary({ result, sources, onCitation }) {
  return <>
    {result.covered_chunks < result.total_chunks && <p className="muted">
      Section coverage was limited to {result.covered_chunks} of {result.total_chunks} indexed passages.
    </p>}
    {result.sentences.length ? <ul className="summary-list">
      {result.sentences.map((sentence, index) => <li className="wrap" key={index}>
        {sentence.text}<SourceButtons item={sentence} sources={sources} onCitation={onCitation} />
      </li>)}
    </ul> : <p>{result.answer}</p>}
  </>;
}

function waitForPoll(signal) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    function abort() {
      clearTimeout(timer);
      reject(signal.reason);
    }
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, 800);
    signal.addEventListener("abort", abort, { once: true });
  });
}

function TaskPanel({ task, collection, documents, csrf, onCitation, onClearPassage, onUnauthorized }) {
  const [selected, setSelected] = useState(["", ""]);
  const [aspects, setAspects] = useState([""]);
  const [result, setResult] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const request = useRef(null);
  const comparing = task === "comparison";
  const ready = documents.filter(doc => doc.status === "ready");
  const names = aspects.map(aspect => aspect.trim());
  const count = comparing ? 2 : 1;
  const chosen = selected.slice(0, count);
  const sources = new Map((result?.sources ?? []).map((source, i) => [source.chunk_id, { source, number: i + 1 }]));
  const canSubmit = collection && chosen.every(id => ready.some(doc => doc.id === id)) &&
    (!comparing || (chosen[0] !== chosen[1] && names.every(Boolean) && new Set(names.map(name => name.toLowerCase())).size === names.length));

  useEffect(() => () => request.current?.abort(), []);

  async function submit(event) {
    event.preventDefault();
    if (!canSubmit || pending) return;
    const controller = new AbortController();
    const signal = controller.signal;
    request.current = controller;
    onClearPassage();
    setResult(null);
    setError("");
    setPending(true);
    try {
      const data = { task, collection_id: collection.id, document_ids: chosen };
      if (comparing) data.aspects = names;
      const { job_id: jobId } = await api("/ask", { method: "POST", data, csrf, signal });
      while (true) {
        await waitForPoll(signal);
        const next = await api(`/ask/jobs/${jobId}`, { signal });
        if (next.answer_id) {
          setResult(next);
          break;
        }
      }
    } catch (failure) {
      if (signal.aborted) return;
      if (failure.status === 401) onUnauthorized();
      else setError(failure.message);
    } finally {
      if (!signal.aborted) setPending(false);
    }
  }

  return <section className="panel question-panel min-w-0" aria-labelledby="document-task-title">
    <div className="panel-heading"><h1 id="document-task-title">{comparing ? "Compare documents" : "Summarise a document"}</h1></div>
    <form className="question-form grid gap-4" onSubmit={submit}>
      {chosen.map((id, i) => <div className="task-field" key={i}>
        <label htmlFor={`task-document-${i}`}>{comparing ? `Document ${i + 1}` : "Document"}</label>
        <select id={`task-document-${i}`} value={id} disabled={pending || !collection} onChange={event => setSelected(current =>
          current.map((value, index) => index === i ? event.target.value : value))}>
          <option value="">Choose a ready document</option>
          {ready.filter(doc => !comparing || selected[1 - i] !== doc.id).map(doc =>
            <option key={doc.id} value={doc.id}>{doc.filename}</option>)}
        </select>
      </div>)}
      {ready.length < count && <p className="muted">{comparing ? "Two ready documents are needed." : "Upload a document and wait for it to be ready."}</p>}
      {comparing && <fieldset className="grid gap-2" disabled={pending}>
        <legend>Aspects to compare</legend>
        {aspects.map((name, i) => <div className="aspect-input" key={i}>
          <input aria-label={`Aspect ${i + 1}`} value={name} maxLength={140} placeholder={i === 0 ? "e.g. Method" : "Enter an aspect"}
            onChange={event => setAspects(current => current.map((value, index) => index === i ? event.target.value : value))} />
          {aspects.length > 1 && <button type="button" className="text-button" aria-label={`Remove aspect ${i + 1}`}
            onClick={() => setAspects(current => current.filter((_, index) => index !== i))}>Remove</button>}
        </div>)}
        {aspects.length < 5 && <button type="button" className="text-button add-aspect" onClick={() => setAspects(current => [...current, ""])}>
          Add aspect
        </button>}
      </fieldset>}
      <div><button className="primary" disabled={!canSubmit || pending}>
        {comparing ? "Compare selected documents" : "Create summary"}</button></div>
    </form>
    <div className="answer-panel" aria-live="polite" aria-busy={pending}>
      <h2>{comparing ? "Comparison" : "Summary"}</h2>
      {pending && <p className="muted loading"><span className="spinner" />
        {comparing ? "Finding passages for each document…" : "Reading sections and checking citations…"}</p>}
      {error && <p role="alert" className="error notice">{error}</p>}
      {result && (comparing ? <Comparison result={result} sources={sources} onCitation={onCitation} /> :
        <Summary result={result} sources={sources} onCitation={onCitation} />)}
    </div>
  </section>;
}

export function DocumentTools(props) {
  const [task, setTask] = useState("question");
  return <div className="min-w-0">
    <nav aria-label="Document tools" className="document-tools">
      {Object.entries({ question: "Ask", summary: "Summarise", comparison: "Compare" }).map(([id, label]) =>
        <button key={id} type="button" aria-pressed={id === task} onClick={() => {
          if (id === task) return;
          props.onClearPassage();
          setTask(id);
        }}>{label}</button>)}
    </nav>
    {task === "question" ? <QuestionPanel {...props} /> : <TaskPanel key={task} task={task} {...props} />}
  </div>;
}
