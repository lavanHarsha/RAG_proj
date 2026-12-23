import { useEffect, useRef } from "react";

function range(label, start, end) {
  if (start == null) return null;
  return end > start ? `${label}s ${start}–${end}` : `${label} ${start}`;
}

function highlightPassage(passage, evidence) {
  if (!evidence) return passage;
  const first = evidence.char_start - passage.char_start;
  const last = evidence.char_end - passage.char_start;
  const characters = Array.from(passage.text);
  if (first < 0 || last <= first || last > characters.length) return passage;
  return {
    ...passage,
    before: passage.before + characters.slice(0, first).join(""),
    text: characters.slice(first, last).join(""),
    after: characters.slice(last).join("") + passage.after,
  };
}

export function PassagePanel({ selection, onClose }) {
  const panel = useRef(null);
  const selectedId = selection?.source.chunk_id;
  const selectedStart = selection?.evidence?.char_start;
  useEffect(() => {
    if (selectedId && window.matchMedia("(max-width: 1050px)").matches) {
      panel.current?.scrollIntoView({ block: "nearest" });
    }
  }, [selectedId, selectedStart]);

  const passage = selection?.passage && highlightPassage(selection.passage, selection.evidence);
  return (
    <aside className="panel passage-panel min-w-0" ref={panel} aria-labelledby="passage-title" aria-live="polite">
      <div className="panel-heading flex items-center justify-between gap-2">
        <h2 id="passage-title">Source passage</h2>
        {selection && <button type="button" className="text-button" onClick={onClose}>Clear passage</button>}
      </div>
      <div className="passage-body">
        {!selection ? <p className="muted">Open a numbered citation in an answer to see its source text.</p> : <>
          <div className="passage-file">{selection.number && <span className="citation-number">{selection.number}</span>}
            <strong className="wrap">{selection.source.filename}</strong></div>
          {selection.loading && <p className="muted loading"><span className="spinner" /> Loading passage…</p>}
          {selection.error && <p className="error notice" role="alert">{selection.error}</p>}
          {passage && <>
            <p className="muted">{range("Page", passage.page_start, passage.page_end)
              || range("Line", passage.line_start, passage.line_end)
              || range("Paragraph", passage.paragraph_no, passage.paragraph_end)}</p>
            {passage.heading && <p className="passage-heading wrap">{passage.heading}</p>}
            <blockquote><span>{passage.before}</span><mark>{passage.text}</mark><span>{passage.after}</span></blockquote>
          </>}
        </>}
      </div>
    </aside>
  );
}
