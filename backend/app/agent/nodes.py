"""The graph's nodes. Each is a plain async function: (state, deps) -> partial state update.

`deps` carries the LLM, the retriever and the settings; graph.py binds it with
functools.partial, so nodes can be unit-tested by calling them directly with fakes.
"""

import re
from dataclasses import dataclass
from typing import Protocol

from app.agent import prompts as P
from app.agent.citations import extract_claims, is_no_info_statement, strip_citations
from app.agent.events import emit
from app.agent.numbers import check_numbers
from app.agent.state import (
    BranchState,
    Claim,
    ClaimCheck,
    Evidence,
    NodeCost,
    ResearchState,
    SubQuestion,
    total_cost,
)
from app.config import Settings
from app.llm.base import LLM, Usage
from app.retrieval.companies import company_name, normalize_company
from app.retrieval.models import Chunk, SearchResult
from app.retrieval.search import normalize_section

NOT_FOUND_REPORT = (
    "I could not find information that answers this question in the indexed 10-K filings."
)


class Retriever(Protocol):
    async def search_filings(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        section: str | None = None,
        k: int = 6,
    ) -> list[SearchResult]: ...

    def corpus(self) -> list[tuple[str, int]]: ...


@dataclass
class Deps:
    llm: LLM
    retriever: Retriever
    settings: Settings


def _cost(node: str, usage: Usage) -> dict[str, NodeCost]:
    """Turn one LLM call's usage into a `costs` state update, and tell the UI."""
    emit(
        "cost_update",
        node=node,
        usd=usage.usd,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
    )
    return {
        node: NodeCost(
            calls=1,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            usd=usage.usd,
        )
    }


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def chunk_label(c: Chunk) -> str:
    return f"{c.ticker} FY{c.fiscal_year} · Item {c.section} {c.section_title}"


# ======================================================================== plan


async def plan(state: ResearchState, deps: Deps) -> dict:
    s = deps.settings
    corpus = deps.retriever.corpus()
    years_by_ticker: dict[str, list[int]] = {}
    for t, y in sorted(corpus):
        years_by_ticker.setdefault(t, []).append(y)
    companies = "\n".join(
        f"- {t}: {company_name(t)} (FY{', FY'.join(map(str, ys))})"
        for t, ys in years_by_ticker.items()
    )
    system = P.PLAN_SYSTEM.format(
        companies=companies or "(none)",
        min_n=1,
        max_n=s.max_sub_questions,
    )
    out, usage = await deps.llm.structured(
        "plan", P.PlanOutput, system, f"Question: {state['question']}"
    )

    # The model proposes; code enforces: cap the count, normalise tags, and turn the
    # period into a year (the model cannot know which year is "latest" in our index).
    sub_questions = []
    for i, p in enumerate(out.sub_questions[: s.max_sub_questions], start=1):
        ticker = normalize_company(p.company)
        year = resolve_year(p.period, p.fiscal_year, years_by_ticker.get(ticker or "", []))
        sub_questions.append(
            SubQuestion(
                id=f"Q{i}",
                question=p.question,
                company=ticker,
                fiscal_year=year,
                section=normalize_section(p.section),
                search_query=p.search_query or p.question,
            )
        )
    if not sub_questions:
        sub_questions = [SubQuestion(id="Q1", question=state["question"])]

    emit("plan_created", sub_questions=[q.model_dump() for q in sub_questions])
    return {"sub_questions": sub_questions, "revise_count": 0, "costs": _cost("plan", usage)}


def resolve_year(period: str, fiscal_year: int | None, available: list[int]) -> int | None:
    """ "latest" -> newest indexed year, "previous" -> the one before. A specific year the
    index does not have becomes None: better to search all years than return nothing."""
    years = sorted(available)
    if not years:
        return None
    if period == "latest":
        return years[-1]
    if period == "previous":
        return years[-2] if len(years) > 1 else None
    if period == "specific" and fiscal_year in years:
        return fiscal_year
    return None


# ======================================================================== research subgraph


def filters_for_round(sq: SubQuestion, round_: int) -> dict:
    """Rounds 1-2 use the planner's filters; the last round drops the section filter,
    because the planner's section guess is the tag most often wrong."""
    return {
        "company": sq.company,
        "year": sq.fiscal_year,
        "section": sq.section if round_ < 3 else None,
    }


async def retrieve(state: BranchState, deps: Deps) -> dict:
    sq, round_ = state["sub_question"], state.get("round", 1)
    query = state.get("query") or sq.search_query or sq.question
    filters = filters_for_round(sq, round_)
    emit("subquestion_started", sub_question_id=sq.id, round=round_, query=query, filters=filters)
    results = await deps.retriever.search_filings(query, k=6, **filters)
    return {"passages": [r.chunk for r in results], "query": query, "round": round_}


def format_passages(passages: list[Chunk]) -> str:
    return "\n\n".join(f"[P{i}] {chunk_label(c)}\n{c.text}" for i, c in enumerate(passages, 1))


async def extract(state: BranchState, deps: Deps) -> dict:
    sq, round_, passages = state["sub_question"], state["round"], state.get("passages", [])
    user = f"Sub-question: {sq.question}\n\nPassages:\n\n{format_passages(passages)}"
    out, usage = await deps.llm.structured("research", P.ExtractOutput, P.EXTRACT_SYSTEM, user)

    evidence = []
    for n, q in enumerate(out.evidence):
        if not 1 <= q.passage <= len(passages):
            continue
        chunk = passages[q.passage - 1]
        # Hallucination guard #1: a quote must really occur in its passage.
        if not q.quote.strip() or _norm(q.quote) not in _norm(chunk.text):
            continue
        evidence.append(
            Evidence(
                id=f"{sq.id}-r{round_}-{n}",
                sub_question_id=sq.id,
                chunk_id=chunk.id,
                label=chunk_label(chunk),
                url=chunk.url,
                ticker=chunk.ticker,
                fiscal_year=chunk.fiscal_year,
                section=chunk.section,
                quote=q.quote.strip(),
                passage=chunk.text,
            )
        )

    sufficient = out.sufficient and bool(evidence)
    emit(
        "evidence_found",
        sub_question_id=sq.id,
        round=round_,
        sufficient=sufficient,
        items=[{"label": e.label, "quote": e.quote} for e in evidence],
    )
    return {
        "raw_evidence": evidence,
        "sufficient": sufficient,
        "round": round_ + 1,
        "query": out.next_query or state["query"],  # the rewritten query for a retry
        "research_log": [
            {
                "sub_question_id": sq.id,
                "round": round_,
                "query": state["query"],
                "passages": len(passages),
                "evidence": len(evidence),
            }
        ],
        "costs": _cost("research", usage),
    }


def should_retry(state: BranchState, max_rounds: int) -> bool:
    """Retry with the rewritten query while evidence is thin, at most `max_rounds` rounds.
    (`round` was already incremented by extract, so it is the *next* round number.)"""
    return not state.get("sufficient") and state["round"] <= max_rounds


# ======================================================================== merge


def merge_evidence(state: ResearchState) -> dict:
    """Deduplicate the branches' evidence and give it stable, short ids E1..En.

    Branches run in parallel and cannot share a counter, so they use temporary ids and
    numbering happens here, once, after the fan-in.
    """
    order = {q.id: i for i, q in enumerate(state.get("sub_questions", []))}
    raw = sorted(state.get("raw_evidence", []), key=lambda e: order.get(e.sub_question_id, 99))
    seen: set[tuple[str, str]] = set()
    numbered = []
    for e in raw:
        key = (e.chunk_id, _norm(e.quote))
        if key in seen:
            continue
        seen.add(key)
        numbered.append(e.model_copy(update={"id": f"E{len(numbered) + 1}"}))
    return {"evidence": numbered}


# ======================================================================== write


def format_evidence(evidence: list[Evidence]) -> str:
    return "\n".join(f"[{e.id}] {e.label}\n  Quote: {e.quote}" for e in evidence)


async def write(state: ResearchState, deps: Deps) -> dict:
    evidence = state.get("evidence", [])
    if not evidence:
        # Nothing found: answer deterministically instead of letting the model improvise.
        emit("draft_written", draft=NOT_FOUND_REPORT)
        return {"draft": NOT_FOUND_REPORT}
    user = f"Question: {state['question']}\n\nEvidence:\n{format_evidence(evidence)}"
    draft, usage = await deps.llm.text("write", P.WRITE_SYSTEM, user)
    emit("draft_written", draft=draft)
    return {"draft": draft, "costs": _cost("write", usage)}


# ======================================================================== verify


def code_checks(claim: Claim, by_id: dict[str, Evidence]) -> tuple[list[str], int]:
    """The deterministic part of verification. Returns (failure reasons, numbers checked)."""
    if not claim.citations:
        if is_no_info_statement(claim.text):
            return [], 0
        return ["no citation"], 0
    unknown = [c for c in claim.citations if c not in by_id]
    if unknown:
        return [f"cites unknown evidence {', '.join(unknown)}"], 0
    cited = [by_id[c] for c in claim.citations]
    n, missing = check_numbers(
        strip_citations(claim.text), [e.passage for e in cited], [e.quote for e in cited]
    )
    if missing:
        return [f"number not in cited text: {', '.join(missing)}"], n
    return [], n


async def verify(state: ResearchState, deps: Deps) -> dict:
    by_id = {e.id: e for e in state.get("evidence", [])}
    claims = extract_claims(state.get("draft", ""))

    results: dict[int, ClaimCheck] = {}
    needs_llm: list[Claim] = []
    for claim in claims:
        reasons, n = code_checks(claim, by_id)
        results[claim.id] = ClaimCheck(
            claim_id=claim.id, supported=not reasons, reasons=reasons, numbers_checked=n
        )
        if not reasons and claim.citations:
            needs_llm.append(claim)

    update: dict = {}
    if needs_llm:
        # One batched call for all claims that passed the code checks: cheaper than one
        # call per claim, and the code already rejected the obvious failures.
        blocks = []
        for c in needs_llm:
            cited = "\n".join(f"  [{e}] {by_id[e].label}: {by_id[e].passage}" for e in c.citations)
            blocks.append(f"[C{c.id}] {strip_citations(c.text)}\n{cited}")
        out, usage = await deps.llm.structured(
            "verify", P.VerifyOutput, P.VERIFY_SYSTEM, "Claims:\n\n" + "\n\n".join(blocks)
        )
        for v in out.verdicts:
            check = results.get(v.claim_id)
            if check and check.supported and not v.supported:
                results[v.claim_id] = check.model_copy(
                    update={"supported": False, "reasons": [f"not supported: {v.reason}"]}
                )
        update["costs"] = _cost("verify", usage)

    checks = [results[c.id] for c in claims]
    for claim, check in zip(claims, checks, strict=True):
        emit(
            "claim_checked",
            claim_id=claim.id,
            text=claim.text,
            citations=claim.citations,
            supported=check.supported,
            reasons=check.reasons,
            revision=state.get("revise_count", 0),
        )
    return {**update, "claims": claims, "checks": checks}


def after_verify(state: ResearchState, max_revise: int, max_cost: float) -> str:
    """Loop back to revise only if something failed AND both limits leave room."""
    failed = any(not c.supported for c in state.get("checks", []))
    if not failed:
        return "finish"
    if state.get("revise_count", 0) >= max_revise:
        return "finish"
    if total_cost(state.get("costs")) >= max_cost:
        return "finish"
    return "revise"


# ======================================================================== revise


async def revise(state: ResearchState, deps: Deps) -> dict:
    claims = {c.id: c for c in state.get("claims", [])}
    failed = [
        f"[C{ch.claim_id}] {claims[ch.claim_id].text} -- {'; '.join(ch.reasons)}"
        for ch in state.get("checks", [])
        if not ch.supported
    ]
    user = (
        f"Report:\n{state['draft']}\n\nFailed claims:\n"
        + "\n".join(failed)
        + f"\n\nEvidence:\n{format_evidence(state.get('evidence', []))}"
    )
    draft, usage = await deps.llm.text("revise", P.REVISE_SYSTEM, user)
    count = state.get("revise_count", 0) + 1
    emit("revised", revise_count=count, draft=draft, fixed_claims=len(failed))
    return {"draft": draft, "revise_count": count, "costs": _cost("revise", usage)}


# ======================================================================== finish


def build_report(state: ResearchState, settings: Settings) -> dict:
    """The final payload: what the UI renders and what the replay file stores."""
    checks = state.get("checks", [])
    failed = [c for c in checks if not c.supported]
    stopped = None
    if failed:
        stopped = (
            "cost limit reached"
            if total_cost(state.get("costs")) >= settings.max_cost_usd
            else "revise limit reached"
        )
    cited = {cid for c in state.get("claims", []) for cid in c.citations}
    return {
        "question": state.get("question", ""),
        "report": state.get("draft", ""),
        "sub_questions": [q.model_dump() for q in state.get("sub_questions", [])],
        "evidence": [e.model_dump() for e in state.get("evidence", []) if e.id in cited],
        "claims": [c.model_dump() for c in state.get("claims", [])],
        "checks": [c.model_dump() for c in checks],
        "supported_claims": len(checks) - len(failed),
        "total_claims": len(checks),
        "revise_count": state.get("revise_count", 0),
        "costs": {k: v.model_dump() for k, v in (state.get("costs") or {}).items()},
        "total_cost_usd": round(total_cost(state.get("costs")), 6),
        "stopped_reason": stopped,
    }


async def finish(state: ResearchState, deps: Deps) -> dict:
    report = build_report(state, deps.settings)
    emit("report_done", report=report)
    return {"stopped_reason": report["stopped_reason"]}
