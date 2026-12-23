const labels = { SUPPORTED: "Supported", INSUFFICIENT: "Unsupported", CONTRADICTED: "Conflicting" };
const evidenceLabels = {
  SUPPORTED: "Supporting passage",
  INSUFFICIENT: "Most relevant passage",
  CONTRADICTED: "Contradicting passage",
};

function Evidence({ evidence, source, onCitation }) {
  const percent = (value) => `${Math.round(value * 100)}%`;
  return (
    <li className="claim-evidence">
      <strong>{evidenceLabels[evidence.label]}</strong>
      <blockquote>{evidence.text}</blockquote>
      <p className="muted">
        Entailment {percent(evidence.scores.entailment)} · Contradiction {percent(evidence.scores.contradiction)}
        {" · "}Neutral {percent(evidence.scores.neutral)}
      </p>
      {source && <button type="button" className="text-button wrap"
        onClick={() => onCitation({ source, evidence })}>Open evidence in {source.filename}</button>}
    </li>
  );
}

export function ClaimChecks({ claims, sentence, sources, onCitation }) {
  if (!claims.length) return null;
  return (
    <div className="claim-checks">
      {claims.map((claim) => (
        <div className="claim-check" key={claim.id}>
          {claim.text !== sentence.text && <p className="claim-text">{claim.text}</p>}
          <div className="flex flex-wrap items-center gap-2">
            <span className={`claim-label label-${claim.label.toLowerCase()}`}>{labels[claim.label]}</span>
            {claim.mixed_evidence && <span className="claim-label mixed-label">Mixed evidence</span>}
            {claim.sources_disagree && <span className="claim-label disagreement-label">Sources disagree</span>}
          </div>
          {claim.evidence.length > 0 && (
            <details className="claim-details" open={claim.mixed_evidence || undefined}>
              <summary>Evidence</summary>
              <ul>
                {claim.evidence.map((item) => <Evidence key={`${item.chunk_id}:${item.char_start}:${item.char_end}`}
                  evidence={item} source={sources.get(item.chunk_id)?.source} onCitation={onCitation} />)}
              </ul>
            </details>
          )}
        </div>
      ))}
    </div>
  );
}
