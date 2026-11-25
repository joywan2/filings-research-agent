"""Graph behaviour with a scripted LLM and a fake retriever: routing, loops and limits."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph
from app.agent.nodes import NOT_FOUND_REPORT, Deps, merge_evidence
from app.agent.prompts import (
    ClaimVerdict,
    ExtractedQuote,
    ExtractOutput,
    PlannedSubQuestion,
    PlanOutput,
    VerifyOutput,
)
from app.agent.state import Evidence, make_serde
from app.config import Settings
from app.llm.fake import ScriptedLLM
from app.retrieval.models import Chunk, SearchResult

REVENUE = Chunk(
    id="ACME-2024-7-000",
    ticker="ACME",
    company="Acme",
    fiscal_year=2024,
    section="7",
    section_title="MD&A",
    text="Total revenue for fiscal 2024 was $1,250.4 million, an increase of 20%.",
)
RISK = Chunk(
    id="GLBX-2024-1A-000",
    ticker="GLBX",
    company="Globex",
    fiscal_year=2024,
    section="1A",
    section_title="Risk Factors",
    text="We source most components from a single foundry.",
)


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.queries: list[tuple[str, dict]] = []

    async def search_filings(self, query, company=None, year=None, section=None, k=6):
        self.queries.append((query, {"company": company, "year": year, "section": section}))
        hits = [c for c in self.chunks if company in (None, c.ticker)]
        return [SearchResult(chunk=c, score=1.0) for c in hits[:k]]

    def corpus(self):
        return [("ACME", 2024), ("GLBX", 2024)]


def plan_for(*tickers, year=2024, section="7"):
    return PlanOutput(
        sub_questions=[
            PlannedSubQuestion(
                question=f"About {t}",
                company=t,
                period="specific",
                fiscal_year=year,
                section=section,
                search_query=f"{t} query",
            )
            for t in tickers
        ]
    )


def quote(text, passage=1, sufficient=True):
    return ExtractOutput(
        evidence=[ExtractedQuote(passage=passage, quote=text)], sufficient=sufficient
    )


def all_supported(_system, user):
    import re

    ids = [int(i) for i in re.findall(r"^\[C(\d+)\]", user, re.M)]
    return VerifyOutput(
        verdicts=[ClaimVerdict(claim_id=i, supported=True, reason="ok") for i in ids]
    )


async def run(llm, retriever, **settings):
    graph = build_graph(
        Deps(llm, retriever, Settings(**settings)), checkpointer=InMemorySaver(serde=make_serde())
    )
    config = {"configurable": {"thread_id": "t1"}}
    events = []
    async for _ns, ev in graph.astream(
        {"question": "Q?"}, config, stream_mode="custom", subgraphs=True
    ):
        events.append(ev)
    return (await graph.aget_state(config)).values, events


async def test_happy_path_parallel_branches_and_citations():
    llm = ScriptedLLM(
        {
            "plan": plan_for("ACME", "GLBX"),
            "research": lambda _s, user: quote(
                "Total revenue for fiscal 2024 was $1,250.4 million"
                if "ACME" in user
                else "We source most components from a single foundry."
            ),
            "write": "Acme revenue was $1.25 billion [E1]. Globex relies on one foundry [E2].",
            "verify": all_supported,
        }
    )
    state, events = await run(llm, FakeRetriever([REVENUE, RISK]))

    assert [e.id for e in state["evidence"]] == ["E1", "E2"]
    assert state["evidence"][0].ticker == "ACME"  # numbered in sub-question order
    assert all(c.supported for c in state["checks"])
    assert state["revise_count"] == 0
    types = [e["type"] for e in events]
    assert types.count("subquestion_started") == 2  # events from both branches
    assert types[-1] == "report_done"
    report = events[-1]["report"]
    assert report["supported_claims"] == report["total_claims"] == 2
    assert report["evidence"][0]["passage"] == REVENUE.text  # passage for the UI popup
    # Cost tracked per node, and parallel research calls add up.
    assert state["costs"]["research"].calls == 2
    assert set(state["costs"]) == {"plan", "research", "write", "verify"}


async def test_wrong_number_is_caught_and_revised():
    llm = ScriptedLLM(
        {
            "plan": plan_for("ACME"),
            "research": quote(
                "Total revenue for fiscal 2024 was $1,250.4 million, an increase of 20%."
            ),
            "write": "Acme revenue was $1.4 billion [E1].",
            "revise": "Acme revenue was $1,250.4 million [E1].",
            "verify": all_supported,
        }
    )
    state, events = await run(llm, FakeRetriever([REVENUE]))

    first_check = next(e for e in events if e["type"] == "claim_checked")
    assert not first_check["supported"]
    assert "number not in cited text: $1.4 billion" in first_check["reasons"][0]
    assert state["revise_count"] == 1
    assert all(c.supported for c in state["checks"])
    # The LLM verifier was never asked about the claim the code had already rejected.
    assert [n for n, _ in llm.calls].count("verify") == 1


async def test_revise_loop_stops_after_max_loops():
    llm = ScriptedLLM(
        {
            "plan": plan_for("ACME"),
            "research": quote("Total revenue for fiscal 2024 was $1,250.4 million"),
            "write": "Revenue was $9.9 billion [E1].",
            "revise": "Revenue was $8.8 billion [E1].",  # never fixes it
            "verify": all_supported,
        }
    )
    state, events = await run(llm, FakeRetriever([REVENUE]), max_revise_loops=2)
    assert state["revise_count"] == 2
    assert [n for n, _ in llm.calls].count("revise") == 2
    assert events[-1]["report"]["stopped_reason"] == "revise limit reached"


async def test_cost_cap_skips_revise():
    llm = ScriptedLLM(
        {
            "plan": plan_for("ACME"),
            "research": quote("Total revenue for fiscal 2024 was $1,250.4 million"),
            "write": "Revenue was $9.9 billion [E1].",
            "revise": "unused",
            "verify": all_supported,
        },
        usd_per_call=0.2,
    )
    state, events = await run(llm, FakeRetriever([REVENUE]), max_cost_usd=0.5)
    assert state["revise_count"] == 0  # 3 calls x $0.20 >= $0.50 cap
    assert events[-1]["report"]["stopped_reason"] == "cost limit reached"


async def test_research_retries_with_rewritten_query_up_to_three_rounds():
    llm = ScriptedLLM(
        {
            "plan": plan_for("ACME"),
            "research": ExtractOutput(evidence=[], sufficient=False, next_query="better query"),
            "write": "unused",
            "verify": all_supported,
        }
    )
    retriever = FakeRetriever([REVENUE])
    state, events = await run(llm, retriever, max_research_rounds=3)

    assert len(retriever.queries) == 3
    assert retriever.queries[0][0] == "ACME query"
    assert retriever.queries[1][0] == "better query"
    assert retriever.queries[1][1]["section"] == "7"
    assert retriever.queries[2][1]["section"] is None  # last round drops the section filter
    # Nothing found -> deterministic "not found" answer, the writer is not called.
    assert state["draft"] == NOT_FOUND_REPORT
    assert "write" not in [n for n, _ in llm.calls]
    assert all(c.supported for c in state["checks"])


async def test_hallucinated_quote_is_dropped():
    llm = ScriptedLLM(
        {
            "plan": plan_for("ACME"),
            "research": [quote("Revenue tripled to $5 billion."), quote("increase of 20%")],
            "write": "Revenue grew 20% [E1].",
            "verify": all_supported,
        }
    )
    state, _ = await run(llm, FakeRetriever([REVENUE]))
    assert [e.quote for e in state["evidence"]] == ["increase of 20%"]  # round 1 quote rejected


async def test_planner_output_is_normalised_and_capped():
    llm = ScriptedLLM(
        {
            "plan": PlanOutput(
                sub_questions=[
                    PlannedSubQuestion(
                        question=f"q{i}",
                        company="acme robotics",
                        period="specific",
                        fiscal_year=1999,
                        section="Item 7",
                        search_query="",
                    )
                    for i in range(10)
                ]
            ),
            "research": ExtractOutput(evidence=[], sufficient=True),
            "write": "unused",
            "verify": all_supported,
        }
    )
    state, _ = await run(llm, FakeRetriever([REVENUE]), max_sub_questions=4)
    sqs = state["sub_questions"]
    assert [q.id for q in sqs] == ["Q1", "Q2", "Q3", "Q4"]
    assert sqs[0].company == "ACME" and sqs[0].section == "7"
    assert sqs[0].fiscal_year is None  # 1999 is not in the index -> no year filter
    assert sqs[0].search_query == "q0"


def test_merge_evidence_dedupes_and_numbers():
    def ev(sq, chunk, q):
        return Evidence(
            id="tmp",
            sub_question_id=sq,
            chunk_id=chunk,
            label="",
            ticker="ACME",
            fiscal_year=2024,
            section="7",
            quote=q,
            passage=q,
        )

    from app.agent.state import SubQuestion

    state = {
        "sub_questions": [SubQuestion(id="Q1", question=""), SubQuestion(id="Q2", question="")],
        "raw_evidence": [ev("Q2", "c2", "b"), ev("Q1", "c1", "a"), ev("Q1", "c1", " a ")],
    }
    out = merge_evidence(state)["evidence"]
    assert [(e.id, e.sub_question_id) for e in out] == [("E1", "Q1"), ("E2", "Q2")]


async def test_failed_run_resumes_from_checkpoint_without_redoing_research():
    attempts = {"write": 0}

    def flaky_write(_system, _user):
        attempts["write"] += 1
        if attempts["write"] == 1:
            raise TimeoutError("model timed out")
        return "Acme revenue was $1,250.4 million [E1]."

    llm = ScriptedLLM(
        {
            "plan": plan_for("ACME"),
            "research": quote("Total revenue for fiscal 2024 was $1,250.4 million"),
            "write": flaky_write,
            "verify": all_supported,
        }
    )
    graph = build_graph(
        Deps(llm, FakeRetriever([REVENUE]), Settings()),
        checkpointer=InMemorySaver(serde=make_serde()),
    )
    config = {"configurable": {"thread_id": "resume-me"}}
    with pytest.raises(TimeoutError):
        await graph.ainvoke({"question": "Q?"}, config)
    assert (await graph.aget_state(config)).next == ("write",)  # stopped before write

    await graph.ainvoke(None, config)  # None = continue from the last checkpoint
    state = (await graph.aget_state(config)).values
    assert all(c.supported for c in state["checks"])
    calls = [n for n, _ in llm.calls]
    assert calls.count("plan") == 1 and calls.count("research") == 1  # not redone


def test_resolve_year():
    from app.agent.nodes import resolve_year

    assert resolve_year("latest", None, [2025, 2026]) == 2026
    assert resolve_year("previous", None, [2026, 2025]) == 2025
    assert resolve_year("previous", None, [2026]) is None
    assert resolve_year("specific", 2025, [2025, 2026]) == 2025
    assert resolve_year("specific", 2019, [2025, 2026]) is None
    assert resolve_year("any", 2025, [2025, 2026]) is None
    assert resolve_year("latest", None, []) is None
