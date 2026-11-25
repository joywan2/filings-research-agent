"use client";

import type { Progress } from "@/lib/progress";

export function ProgressPanel({ p }: { p: Progress }) {
  return (
    <section className="card">
      <div className="report-head">
        <h2>Progress</h2>
        <span className="muted">
          {p.phase} · ${p.costUsd.toFixed(4)}
        </span>
      </div>
      {p.branches.length === 0 && p.status === "running" && <p className="muted">Planning sub-questions…</p>}
      <ol className="branches">
        {p.branches.map((b) => {
          const last = b.rounds.at(-1);
          const done = last?.sufficient || (b.rounds.length > 0 && b.quotes.length > 0 && p.draft !== null);
          return (
            <li key={b.sub.id}>
              <div>
                <strong>{b.sub.id}</strong> {b.sub.question}
              </div>
              <div className="tags">
                {b.sub.company && <span className="tag">{b.sub.company}</span>}
                {b.sub.fiscal_year && <span className="tag">FY{b.sub.fiscal_year}</span>}
                {b.sub.section && <span className="tag">Item {b.sub.section}</span>}
                {b.rounds.length > 0 && (
                  <span className="tag">
                    round {last?.round}
                    {done ? " · done" : ""}
                  </span>
                )}
              </div>
              {b.rounds.length > 1 && (
                <div className="muted small">
                  retried with rewritten queries: {b.rounds.slice(1).map((r) => `“${r.query}”`).join(", ")}
                </div>
              )}
              {b.quotes.length > 0 && (
                <ul className="quotes">
                  {b.quotes.map((q, i) => (
                    <li key={i}>
                      <span className="muted small">{q.label}</span>
                      <div>“{q.quote}”</div>
                    </li>
                  ))}
                </ul>
              )}
            </li>
          );
        })}
      </ol>
      {p.claims.length > 0 && p.status === "running" && (
        <p className="muted">
          Verified {p.claims.filter((c) => c.supported).length}/{p.claims.length} claims
          {p.revisions > 0 && ` after ${p.revisions} revision(s)`}
        </p>
      )}
      {p.error && <p className="error">Error: {p.error}</p>}
    </section>
  );
}
