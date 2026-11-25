"""Typed state for the research graph.

Fields written by parallel research branches use reducers (Annotated[..., reducer]) so
LangGraph merges the branches' writes instead of raising a concurrent-update error.
Everything else is last-write-wins and owned by exactly one node.
"""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

SourceType = Literal["filings", "web"]


class SubQuestion(BaseModel):
    id: str  # "Q1"
    question: str
    company: str | None = None  # ticker after normalisation, e.g. "NVDA"
    fiscal_year: int | None = None
    section: str | None = None  # 10-K item code, e.g. "1A"
    source: SourceType = "filings"


class Passage(BaseModel):
    """A retrieved passage (filing chunk or web page) shown to the extractor."""

    source_id: str  # chunk id or URL
    source_type: SourceType
    label: str  # "ACME FY2024 · Item 7 Management's Discussion..." or the page title
    text: str
    url: str = ""
    ticker: str | None = None
    fiscal_year: int | None = None
    section: str | None = None


class Evidence(BaseModel):
    id: str  # "E12" once numbered by merge_evidence; a temporary id before that
    sub_question_id: str
    source_type: SourceType
    source_id: str
    label: str
    url: str = ""
    ticker: str | None = None
    fiscal_year: int | None = None
    section: str | None = None
    quote: str  # verbatim span chosen by the extractor (checked to be a real substring)
    passage: str  # the whole passage, what the UI shows when a citation is clicked


class Claim(BaseModel):
    id: int
    text: str  # the sentence, with its [E#] markers
    citations: list[str]


class ClaimCheck(BaseModel):
    claim_id: int
    supported: bool
    reasons: list[str] = Field(default_factory=list)
    numbers_checked: int = 0


class NodeCost(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0


def merge_costs(left: dict[str, NodeCost], right: dict[str, NodeCost]) -> dict[str, NodeCost]:
    """Reducer: per-node costs add up (parallel research branches all report "research")."""
    out = dict(left or {})
    for node, c in (right or {}).items():
        prev = out.get(node, NodeCost())
        out[node] = NodeCost(
            calls=prev.calls + c.calls,
            input_tokens=prev.input_tokens + c.input_tokens,
            output_tokens=prev.output_tokens + c.output_tokens,
            usd=prev.usd + c.usd,
        )
    return out


def total_cost(costs: dict[str, NodeCost] | None) -> float:
    return sum(c.usd for c in (costs or {}).values())


class ResearchState(TypedDict, total=False):
    # input
    question: str
    allow_clarify: bool
    # clarify
    clarification_question: str | None
    clarification: str | None  # the user's answer, supplied when the run is resumed
    # plan
    sub_questions: list[SubQuestion]
    # research (written by parallel branches -> reducers)
    raw_evidence: Annotated[list[Evidence], operator.add]
    research_log: Annotated[list[dict], operator.add]
    # merge_evidence
    evidence: list[Evidence]
    # write / verify / revise
    draft: str
    claims: list[Claim]
    checks: list[ClaimCheck]
    revise_count: int
    # bookkeeping
    costs: Annotated[dict[str, NodeCost], merge_costs]
    final: dict


class BranchState(TypedDict, total=False):
    """State of one research branch (one sub-question)."""

    sub_question: SubQuestion
    web_enabled: bool
    query: str
    round: int
    source: SourceType
    passages: list[Passage]
    sufficient: bool
    found: int  # evidence items found so far in this branch
    # outputs merged into the parent graph
    raw_evidence: Annotated[list[Evidence], operator.add]
    research_log: Annotated[list[dict], operator.add]
    costs: Annotated[dict[str, NodeCost], merge_costs]


class BranchOutput(TypedDict, total=False):
    raw_evidence: Annotated[list[Evidence], operator.add]
    research_log: Annotated[list[dict], operator.add]
    costs: Annotated[dict[str, NodeCost], merge_costs]
