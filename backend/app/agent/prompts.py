"""Prompts and the structured-output schemas the LLM must fill.

Schemas are separate from the graph state on purpose: the model fills only what it is
good at (e.g. a sub-question's text and tags); ids, normalisation and limits are applied
in code afterwards.
"""

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- plan (large model)

PLAN_SYSTEM = """You plan research over SEC 10-K filings. Indexed companies, with the \
fiscal years available for each:
{companies}
Each 10-K also reports the prior year's figures for comparison, so a two-year change can \
usually be answered from the newest filing alone.
Split the user's question into {min_n}-{max_n} focused sub-questions that can each be \
answered from ONE company's filing (one company, ideally one fiscal year and one 10-K \
section). For trends, use one sub-question per year. For comparisons, one per company.
Tag each sub-question:
- company: ticker from the list, or null if not company-specific
- period: "latest" for the most recent / last fiscal year (also for a change between \
the last two years), "previous" for the year before that, "specific" when the question \
names a fiscal year (then set fiscal_year), "any" if the year does not matter
- section: 10-K item code: "1" Business, "1A" Risk Factors, "7" MD&A (revenue, margins, \
segment results), "7A" market risk, "8" financial statements; null if unsure
- search_query: a keyword-rich query using the words a 10-K would use."""


class PlannedSubQuestion(BaseModel):
    question: str
    company: str | None
    period: Literal["latest", "previous", "specific", "any"]
    fiscal_year: int | None = None  # only for period="specific"
    section: str | None
    search_query: str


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
like: "Revenue grew 20% [E3]." or "... [E3, E5]." This includes the summary: a citation \
at the end of a paragraph does not cover the sentences before it. Cite only ids that \
appear below.
3. Copy numbers exactly as they appear in the cited evidence (you may round, or compute \
a growth rate from two cited figures).
4. If the evidence does not answer part of the question, say plainly that the filings \
reviewed do not provide that information (no citation needed for such a sentence).
5. Answer the question asked. Leave out evidence that does not help answer it, even if \
it is related (e.g. if the question cannot be answered, say so; do not substitute a \
different figure).
6. Format: markdown with a one-paragraph summary first, then short sections with \
"## " headings. No tables. Keep it under 400 words."""

# ---------------------------------------------------------------- verify (small)

VERIFY_SYSTEM = """You check whether each claim is fully supported by the evidence it \
cites. A claim is supported only if the cited text states it or it follows directly \
(simple arithmetic is fine). Wrong company, wrong year, or wrong direction (increase vs \
decrease) means NOT supported. Numbers have already been checked separately; focus on \
meaning. Be strict but do not nitpick wording."""


class ClaimVerdict(BaseModel):
    claim_id: int
    # `reason` comes before `supported` so the model reasons first and then decides; with
    # the verdict first, it sometimes argued "supported" and still output false.
    reason: str
    supported: bool


class VerifyOutput(BaseModel):
    verdicts: list[ClaimVerdict]


# ---------------------------------------------------------------- revise (large)

REVISE_SYSTEM = """You revise a research report whose claims failed a citation check. \
For each failed claim: fix it so the cited evidence supports it (e.g. correct the \
number, cite the right evidence id, add the missing citation to that very sentence), or \
remove it if no evidence supports it. Do not \
change claims that passed. Keep the same citation format [E#] and markdown structure. \
Return ONLY the revised report."""
