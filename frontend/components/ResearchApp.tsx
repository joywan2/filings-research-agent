"use client";

import { useEffect, useReducer, useRef, useState } from "react";
import { PassagePanel } from "@/components/PassagePanel";
import { ProgressPanel } from "@/components/ProgressPanel";
import { citationNumbers, ReportView } from "@/components/ReportView";
import { initialProgress, reduce } from "@/lib/progress";
import { fetchEvidence, listReplays, liveStatus, playReplay, runLive } from "@/lib/sources";
import type { AgentEvent, Evidence, ReplayIndexEntry } from "@/lib/types";

const EXAMPLES = [
  "Compare NVIDIA's and AMD's data-center revenue growth in their most recent fiscal year and the main risks each one lists.",
  "How did Microsoft's Intelligent Cloud revenue change over the last two fiscal years?",
  "What does Intel list as its main risk factors related to manufacturing?",
  "What was Apple's gross margin percentage in its most recent fiscal year?",
];

type Mode = "replay" | "live";

export function ResearchApp() {
  const [progress, dispatch] = useReducer(
    (p: typeof initialProgress, e: AgentEvent | null) => (e ? reduce(p, e) : initialProgress),
    initialProgress,
  );
  const [replays, setReplays] = useState<ReplayIndexEntry[]>([]);
  const [current, setCurrent] = useState<ReplayIndexEntry | null>(null);
  const [live, setLive] = useState<{ access_code_required: boolean } | null>(null);
  const [mode, setMode] = useState<Mode>("replay");
  const [question, setQuestion] = useState("");
  const [accessCode, setAccessCode] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [open, setOpen] = useState<Evidence | null>(null);
  const stop = useRef<(() => void) | null>(null);

  useEffect(() => {
    listReplays().then(setReplays).catch(() => setReplays([]));
    liveStatus().then(setLive);
    return () => stop.current?.();
  }, []);

  function reset() {
    stop.current?.();
    dispatch(null);
    setOpen(null);
    setError(null);
  }

  async function startReplay(entry: ReplayIndexEntry) {
    reset();
    setCurrent(entry);
    setRunId(null);
    try {
      stop.current = await playReplay(entry.slug, dispatch);
    } catch (e) {
      setError(String(e));
    }
  }

  async function startLive(q: string) {
    reset();
    setCurrent(null);
    try {
      stop.current = await runLive(q, accessCode, (e) => {
        if (e.type === "run_started" && e.run_id) setRunId(e.run_id);
        dispatch(e);
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function openCitation(id: string) {
    const fromReport = progress.report?.evidence.find((e) => e.id === id);
    if (fromReport) return setOpen(fromReport);
    if (runId) setOpen(await fetchEvidence(runId, id).catch(() => null));
  }

  const numbers = progress.report ? citationNumbers(progress.report.report) : new Map();
  const running = progress.status === "running";

  return (
    <main className="container">
      <header>
        <h1>Filings Research Agent</h1>
        <p className="muted">
          Ask about public companies&apos; SEC 10-K filings. A LangGraph agent plans sub-questions,
          researches them in parallel over a hybrid search index, writes a report where every claim
          cites its source, and checks those citations (numbers are checked in code) before answering.
        </p>
      </header>

      <nav className="tabs">
        <button className={mode === "replay" ? "active" : ""} onClick={() => setMode("replay")}>
          Recorded runs
        </button>
        <button className={mode === "live" ? "active" : ""} onClick={() => setMode("live")}>
          Live (access code)
        </button>
      </nav>

      {mode === "replay" && (
        <section className="card">
          <p className="muted">
            Replays of research runs recorded from the real agent, played back with their original
            event timing (sped up). No backend is needed to watch them.
          </p>
          {replays.length === 0 && <p className="muted">No recorded runs yet.</p>}
          <ul className="examples">
            {replays.map((r) => (
              <li key={r.slug}>
                <button className="example" onClick={() => startReplay(r)} disabled={running}>
                  {r.question}
                </button>{" "}
                <span className={r.kind === "recorded" ? "pill ok" : "pill warn"}>
                  {r.kind === "recorded" ? "recorded real run" : "synthetic demo (fictional data)"}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {mode === "live" && (
        <section className="card">
          {!live && (
            <p className="muted">
              Live mode is not available here: no backend is configured or it is offline
              (set NEXT_PUBLIC_API_URL).
            </p>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (question.trim()) startLive(question.trim());
            }}
          >
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g. Compare NVIDIA's and AMD's data-center revenue growth…"
              rows={3}
              maxLength={500}
              disabled={!live}
            />
            <div className="row">
              {live?.access_code_required && (
                <input
                  type="password"
                  placeholder="Access code"
                  value={accessCode}
                  onChange={(e) => setAccessCode(e.target.value)}
                />
              )}
              <button type="submit" disabled={!live || running || question.trim().length < 5}>
                {running ? "Researching…" : "Research"}
              </button>
            </div>
          </form>
          <div className="examples-inline">
            {EXAMPLES.map((q) => (
              <button key={q} className="example" onClick={() => setQuestion(q)} disabled={!live}>
                {q}
              </button>
            ))}
          </div>
        </section>
      )}

      {error && <p className="error">{error}</p>}

      {progress.status !== "idle" && (
        <>
          <h2 className="question">{progress.question}</h2>
          {current && (
            <p className={current.kind === "recorded" ? "banner" : "banner warn"}>
              {current.kind === "recorded"
                ? `Recorded real run (${current.recorded_at}), replayed.`
                : "Synthetic demo: offline fake LLM over FICTIONAL fixture filings. Not real company data."}
            </p>
          )}
          <div className="grid">
            <ProgressPanel p={progress} />
            {progress.report && <ReportView report={progress.report} onCite={openCitation} />}
          </div>
        </>
      )}

      {open && <PassagePanel evidence={open} number={numbers.get(open.id)} onClose={() => setOpen(null)} />}

      <footer className="muted small">
        Built with Next.js, FastAPI, LangGraph and SQLite. Not investment advice.
      </footer>
    </main>
  );
}
