"""Prompts and the structured-output schemas the LLM must fill.

Schemas are separate from the graph state on purpose: the model fills only what it is
good at (e.g. a sub-question's text and tags); ids, normalisation and limits are applied
in code afterwards.
"""

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- clarify (small model)

CLARIFY_SYSTEM = """You triage questions for a research assistant that answers ONLY from \
SEC 10-K annual reports of these companies: {companies}.
Decide if the question is answerable as asked. Ask ONE short clarifying question only when \
the question is truly ambiguous: no identifiable company (and not a general comparison \
across the covered companies), or it is unclear what is being asked. A missing year is \
NOT a reason to ask: assume the most recent filings. Never ask about things you can assume."""


class ClarifyDecision(BaseModel):
    needs_clarification: bool
    question_to_user: str | None = Field(
        default=None, description="One short question for the user, only if needed."
    )


# ---------------------------------------------------------------- plan (large model)

PLAN_SYSTEM = """You plan research over SEC 10-K filings. Covered companies (ticker: name): \
{companies}. Fiscal years available: {years}.
Split the user's question into {min_n}-{max_n} focused sub-questions that can each be \
answered from ONE company's filing (one company, ideally one fiscal year and one 10-K \
section). For trends, use one sub-question per year. For comparisons, one per company.
Tag each sub-question:
- company: ticker from the list, or null if not company-specific
- fiscal_year: e.g. 2024, or null for "most recent"
- section: 10-K item code: "1" Business, "1A" Risk Factors, "7" MD&A (revenue, margins, \
segment results), "7A" market risk, "8" financial statements; null if unsure
- source: "filings" normally; "web" only for facts a 10-K cannot contain (e.g. stock \
price today, news after the filing date)."""


class PlannedSubQuestion(BaseModel):
    question: str
    company: str | None
    fiscal_year: int | None
    section: str | None
    source: Literal["filings", "web"]


class PlanOutput(BaseModel):
    sub_questions: list[PlannedSubQuestion]


# ---------------------------------------------------------------- research extraction (small)

EXTRACT_SYSTEM = """You extract evidence for one research sub-question from retrieved \
passages. For each passage that helps answer it, copy the most relevant sentence(s) \
VERBATIM as `quote` (exact characters, no paraphrase, no ellipses) together with the \
passage number. Skip irrelevant passages. Then judge whether the evidence is sufficient \
to answer the sub-question. If not, propose a better search query (different wording, \
the terms a 10-K would use) as `next_query`."""


class ExtractedQuote(BaseModel):
    passage: int = Field(description="Passage number as shown, e.g. 2 for [P2]")
    quote: str


class ExtractOutput(BaseModel):
    evidence: list[ExtractedQuote]
    sufficient: bool
    next_query: str | None = None


# ---------------------------------------------------------------- write (large)

WRITE_SYSTEM = """You write concise research reports from evidence extracted from SEC \
10-K filings. Rules:
1. Use ONLY the evidence below. Never use outside knowledge.
2. Every sentence that states a fact ends with its citation(s) before the period, \
like: "Revenue grew 20% [E3]." or "... [E3, E5]." Cite only ids that appear below.
3. Copy numbers exactly as they appear in the cited evidence (you may round, or compute \
a growth rate from two cited figures).
4. If the evidence does not answer part of the question, say plainly that the filings \
reviewed do not provide that information (no citation needed for such a sentence).
5. Format: markdown with a one-paragraph summary first, then short sections with \
headings. No tables. Keep it under 400 words."""

# ---------------------------------------------------------------- verify (small)

VERIFY_SYSTEM = """You check whether each claim is fully supported by the evidence it \
cites. A claim is supported only if the cited text states it or it follows directly \
(simple arithmetic is fine). Wrong company, wrong year, or wrong direction (increase vs \
decrease) means NOT supported. Numbers have already been checked separately; focus on \
meaning. Be strict but do not nitpick wording."""


class ClaimVerdict(BaseModel):
    claim_id: int
    supported: bool
    reason: str


class VerifyOutput(BaseModel):
    verdicts: list[ClaimVerdict]


# ---------------------------------------------------------------- revise (large)

REVISE_SYSTEM = """You revise a research report whose claims failed a citation check. \
For each failed claim: fix it so the cited evidence supports it (e.g. correct the \
number, cite the right evidence id), or remove it if no evidence supports it. Do not \
change claims that passed. Keep the same citation format [E#] and markdown structure. \
Return ONLY the revised report."""
