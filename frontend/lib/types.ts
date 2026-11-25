// Mirrors backend/app/agent/events.py and nodes.build_report. Keep the two in sync.

export type SubQuestion = {
  id: string;
  question: string;
  company: string | null;
  fiscal_year: number | null;
  section: string | null;
  search_query: string;
};

export type Evidence = {
  id: string;
  sub_question_id: string;
  chunk_id: string;
  label: string;
  url: string;
  ticker: string;
  fiscal_year: number;
  section: string;
  quote: string;
  passage: string;
};

export type Claim = { id: number; text: string; citations: string[] };
export type ClaimCheck = {
  claim_id: number;
  supported: boolean;
  reasons: string[];
  numbers_checked: number;
};

export type Report = {
  question: string;
  report: string;
  sub_questions: SubQuestion[];
  evidence: Evidence[];
  claims: Claim[];
  checks: ClaimCheck[];
  supported_claims: number;
  total_claims: number;
  revise_count: number;
  costs: Record<string, { calls: number; input_tokens: number; output_tokens: number; usd: number }>;
  total_cost_usd: number;
  stopped_reason: string | null;
};

type Base = { t_ms: number };

export type AgentEvent = Base &
  (
    | { type: "run_started"; question: string; run_id?: string }
    | { type: "plan_created"; sub_questions: SubQuestion[] }
    | {
        type: "subquestion_started";
        sub_question_id: string;
        round: number;
        query: string;
        filters: { company: string | null; year: number | null; section: string | null };
      }
    | {
        type: "evidence_found";
        sub_question_id: string;
        round: number;
        sufficient: boolean;
        items: { label: string; quote: string }[];
      }
    | { type: "draft_written"; draft: string }
    | {
        type: "claim_checked";
        claim_id: number;
        text: string;
        citations: string[];
        supported: boolean;
        reasons: string[];
        revision: number;
      }
    | { type: "revised"; revise_count: number; draft: string; fixed_claims: number }
    | {
        type: "cost_update";
        node: string;
        usd: number;
        input_tokens: number;
        output_tokens: number;
        total_usd?: number;
      }
    | { type: "report_done"; report: Report }
    | { type: "error"; message: string }
  );

export type Replay = {
  slug: string;
  kind: "recorded" | "synthetic";
  question: string;
  recorded_at: string;
  models: Record<string, string>;
  events: AgentEvent[];
};

export type ReplayIndexEntry = Pick<Replay, "slug" | "question" | "kind" | "recorded_at">;
