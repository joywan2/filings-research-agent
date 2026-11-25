"use client";

// Shows the exact source passage behind a citation, with the quoted span highlighted.

import type { Evidence } from "@/lib/types";

function highlight(passage: string, quote: string) {
  const norm = (s: string) => s.replace(/\s+/g, " ");
  const text = norm(passage);
  const q = norm(quote).trim();
  const at = text.toLowerCase().indexOf(q.toLowerCase());
  if (!q || at < 0) return <>{text}</>;
  return (
    <>
      {text.slice(0, at)}
      <mark>{text.slice(at, at + q.length)}</mark>
      {text.slice(at + q.length)}
    </>
  );
}

export function PassagePanel({ evidence, number, onClose }: {
  evidence: Evidence;
  number?: number;
  onClose: () => void;
}) {
  return (
    <aside className="passage" role="dialog" aria-label="Source passage">
      <div className="passage-head">
        <strong>[{number ?? evidence.id}] {evidence.label}</strong>
        <button className="link" onClick={onClose}>Close</button>
      </div>
      <p className="muted">
        {evidence.ticker} · fiscal {evidence.fiscal_year} · Item {evidence.section} · chunk {evidence.chunk_id}
        {evidence.url && (
          <>
            {" · "}
            <a href={evidence.url} target="_blank" rel="noopener noreferrer">filing on SEC EDGAR</a>
          </>
        )}
      </p>
      <div className="passage-text">{highlight(evidence.passage, evidence.quote)}</div>
    </aside>
  );
}
