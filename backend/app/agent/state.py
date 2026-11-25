"""Typed state for the research graph.

Fields written by parallel research branches use reducers (Annotated[..., reducer]) so
LangGraph merges the branches' writes instead of raising a concurrent-update error.
Everything else is last-write-wins and owned by exactly one node.
"""

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from app.retrieval.models import Chunk


class SubQuestion(BaseModel):
    id: str  # "Q1"
    question: str
    company: str | None = None  # ticker after normalisation, e.g. "NVDA"
    fiscal_year: int | None = None
    section: str | None = None  # 10-K item code, e.g. "1A"
    search_query: str = ""


class Evidence(BaseModel):
    id: str  # "E12" once numbered by merge_evidence; a temporary id before that
    sub_question_id: str
    chunk_id: str
    label: str  # "ACME FY2024 · Item 7 Management's Discussion..."
    url: str = ""
    ticker: str
    fiscal_year: int
    section: str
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
    # plan
    sub_questions: list[SubQuestion]
    # research: written by parallel branches, so these fields need reducers
    raw_evidence: Annotated[list[Evidence], operator.add]
    research_log: Annotated[list[dict], operator.add]
    # merge_evidence: deduplicated and numbered E1..En
    evidence: list[Evidence]
    # write / verify / revise
    draft: str
    claims: list[Claim]
    checks: list[ClaimCheck]
    revise_count: int
    # bookkeeping
    costs: Annotated[dict[str, NodeCost], merge_costs]
    stopped_reason: str | None  # e.g. "cost limit reached"


class BranchState(TypedDict, total=False):
    """State of one research branch (one sub-question). Private to the subgraph except
    for the three output fields, which flow back into ResearchState via its reducers."""

    sub_question: SubQuestion
    query: str
    round: int
    passages: list[Chunk]
    sufficient: bool
    # outputs merged into the parent graph
    raw_evidence: Annotated[list[Evidence], operator.add]
    research_log: Annotated[list[dict], operator.add]
    costs: Annotated[dict[str, NodeCost], merge_costs]


class BranchOutput(TypedDict, total=False):
    raw_evidence: Annotated[list[Evidence], operator.add]
    research_log: Annotated[list[dict], operator.add]
    costs: Annotated[dict[str, NodeCost], merge_costs]


# Our own classes stored in checkpoints. LangGraph's serializer is moving to "only
# deserialize types you allow-list", so the checkpointer is built with this list.
CHECKPOINT_TYPES = (SubQuestion, Evidence, Claim, ClaimCheck, NodeCost, Chunk)


def make_serde():
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
