"use client";

// Renders the report markdown (headings, bullets, paragraphs: all the writer is asked
// to produce) and turns [E12] markers into numbered, clickable citations.

import type { ReactNode } from "react";
import type { Evidence, Report } from "@/lib/types";

const CITATION = /\[(E\d+(?:\s*[,;]\s*E\d+)*)\]/g;

/** Number evidence ids by first appearance in the report: E7 -> 1, E2 -> 2, ... */
export function citationNumbers(markdown: string): Map<string, number> {
  const numbers = new Map<string, number>();
  for (const match of markdown.matchAll(CITATION)) {
    for (const id of match[1].split(/\s*[,;]\s*/)) {
      if (!numbers.has(id)) numbers.set(id, numbers.size + 1);
    }
  }
  return numbers;
}

function Inline({ text, numbers, onCite }: {
  text: string;
  numbers: Map<string, number>;
  onCite: (id: string) => void;
}) {
  const parts: ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    parts.push(text.slice(last, match.index).replace(/\*\*/g, ""));
    for (const id of match[1].split(/\s*[,;]\s*/)) {
      parts.push(
        <button key={`${match.index}-${id}`} className="cite" onClick={() => onCite(id)}
          title={`Show source passage ${id}`}>
          {numbers.get(id) ?? "?"}
        </button>,
      );
    }
    last = (match.index ?? 0) + match[0].length;
  }
  parts.push(text.slice(last).replace(/\*\*/g, ""));
  return <>{parts}</>;
}

export function Markdown({ markdown, onCite }: { markdown: string; onCite: (id: string) => void }) {
  const numbers = citationNumbers(markdown);
  const blocks: ReactNode[] = [];
  let list: string[] = [];
  const flushList = () => {
    if (list.length) {
      blocks.push(
        <ul key={`ul-${blocks.length}`}>
          {list.map((item, i) => <li key={i}><Inline text={item} numbers={numbers} onCite={onCite} /></li>)}
        </ul>,
      );
      list = [];
    }
  };
  for (const raw of markdown.split("\n")) {
    const line = raw.trim();
    const bullet = line.match(/^([-*+]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      list.push(bullet[2]);
      continue;
    }
    flushList();
    if (!line) continue;
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      blocks.push(<h3 key={blocks.length}>{heading[2]}</h3>);
    } else {
      blocks.push(<p key={blocks.length}><Inline text={line} numbers={numbers} onCite={onCite} /></p>);
    }
  }
  flushList();
  return <div className="markdown">{blocks}</div>;
}

export function ReportView({ report, onCite }: { report: Report; onCite: (id: string) => void }) {
  const numbers = citationNumbers(report.report);
  const byId = new Map<string, Evidence>(report.evidence.map((e) => [e.id, e]));
  return (
    <section className="card">
      <div className="report-head">
        <h2>Report</h2>
        <span className={report.supported_claims === report.total_claims ? "pill ok" : "pill warn"}>
          {report.supported_claims}/{report.total_claims} claims verified
        </span>
      </div>
      <Markdown markdown={report.report} onCite={onCite} />
      {report.stopped_reason && (
        <p className="note">Some claims could not be verified ({report.stopped_reason}); they are marked below.</p>
      )}
      <h3>Sources</h3>
      <ol className="sources">
        {[...numbers.entries()].map(([id, n]) => {
          const e = byId.get(id);
          return (
            <li key={id} value={n}>
              <button className="link" onClick={() => onCite(id)}>{e ? e.label : id}</button>
            </li>
          );
        })}
      </ol>
      <details>
        <summary>Verification details ({report.checks.length} claims)</summary>
        <ul className="checks">
          {report.claims.map((c, i) => {
            const check = report.checks[i];
            return (
              <li key={c.id} className={check?.supported ? "ok" : "bad"}>
                <strong>{check?.supported ? "supported" : "failed"}</strong>{" "}
                <Inline text={c.text} numbers={numbers} onCite={onCite} />
                {check && check.reasons.length > 0 && <div className="reason">{check.reasons.join("; ")}</div>}
              </li>
            );
          })}
        </ul>
      </details>
      <p className="muted">
        Cost ${report.total_cost_usd.toFixed(4)} · revise loops {report.revise_count}
      </p>
    </section>
  );
}
