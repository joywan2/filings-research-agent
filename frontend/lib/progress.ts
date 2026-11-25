// Folds the event stream into what the UI shows. The same reducer serves live runs and
// replays, so a replay looks exactly like the run it was recorded from.

import type { AgentEvent, Report, SubQuestion } from "./types";

export type BranchView = {
  sub: SubQuestion;
  rounds: { round: number; query: string; found: number; sufficient?: boolean }[];
  quotes: { label: string; quote: string }[];
};

export type ClaimView = { id: number; text: string; supported: boolean; reasons: string[] };

export type Progress = {
  status: "idle" | "running" | "done" | "error";
  question: string;
  branches: BranchView[];
  phase: string;
  draft: string | null;
  claims: ClaimView[]; // checks of the latest verify pass
  revisions: number;
  costUsd: number;
  report: Report | null;
  error: string | null;
};

export const initialProgress: Progress = {
  status: "idle",
  question: "",
  branches: [],
  phase: "",
  draft: null,
  claims: [],
  revisions: 0,
  costUsd: 0,
  report: null,
  error: null,
};

export function reduce(p: Progress, e: AgentEvent): Progress {
  switch (e.type) {
    case "run_started":
      return { ...initialProgress, status: "running", question: e.question, phase: "Planning" };
    case "plan_created":
      return {
        ...p,
        phase: "Researching sub-questions in parallel",
        branches: e.sub_questions.map((sub) => ({ sub, rounds: [], quotes: [] })),
      };
    case "subquestion_started":
      return {
        ...p,
        branches: p.branches.map((b) =>
          b.sub.id === e.sub_question_id
            ? { ...b, rounds: [...b.rounds, { round: e.round, query: e.query, found: 0 }] }
            : b,
        ),
      };
    case "evidence_found":
      return {
        ...p,
        branches: p.branches.map((b) =>
          b.sub.id === e.sub_question_id
            ? {
                ...b,
                quotes: [...b.quotes, ...e.items],
                rounds: b.rounds.map((r) =>
                  r.round === e.round ? { ...r, found: e.items.length, sufficient: e.sufficient } : r,
                ),
              }
            : b,
        ),
      };
    case "draft_written":
      return { ...p, draft: e.draft, phase: "Verifying citations", claims: [] };
    case "claim_checked": {
      // A new verify pass (after a revision) replaces the previous pass's results.
      const claims = e.revision === p.revisions ? p.claims : [];
      return {
        ...p,
        claims: [...claims.filter((c) => c.id !== e.claim_id),
          { id: e.claim_id, text: e.text, supported: e.supported, reasons: e.reasons }],
      };
    }
    case "revised":
      return { ...p, draft: e.draft, revisions: e.revise_count, claims: [],
        phase: `Revised failed claims (loop ${e.revise_count}), re-verifying` };
    case "cost_update":
      return { ...p, costUsd: e.total_usd ?? p.costUsd + e.usd };
    case "report_done":
      return { ...p, status: "done", phase: "Done", report: e.report, costUsd: e.report.total_cost_usd };
    case "error":
      return { ...p, status: "error", error: e.message };
  }
}
