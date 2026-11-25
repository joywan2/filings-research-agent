"""Graph wiring.

    START -> plan -> (Send x N) research -> merge_evidence -> write -> verify --+--> finish -> END
                      [subgraph]                                      ^       |
                                                                      +revise-+  (max 2 loops)

    research subgraph, one per sub-question, all in parallel:
        START -> retrieve -> extract --(thin evidence and round <= 3)--> retrieve
                                    \\--(enough, or out of rounds)----> END
"""

from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agent import nodes
from app.agent.nodes import Deps
from app.agent.state import BranchOutput, BranchState, ResearchState


def build_research_subgraph(deps: Deps):
    g = StateGraph(BranchState, output_schema=BranchOutput)
    g.add_node("retrieve", partial(nodes.retrieve, deps=deps))
    g.add_node("extract", partial(nodes.extract, deps=deps))
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "extract")
    g.add_conditional_edges(
        "extract",
        lambda s: "retrieve" if nodes.should_retry(s, deps.settings.max_research_rounds) else END,
        ["retrieve", END],
    )
    return g.compile()


def fan_out(state: ResearchState) -> list[Send]:
    # One research branch per sub-question. Send gives each branch its own private input;
    # LangGraph runs them concurrently in the same step and merges their outputs through
    # the reducers on raw_evidence / research_log / costs.
    return [
        Send("research", {"sub_question": sq, "query": sq.search_query, "round": 1})
        for sq in state["sub_questions"]
    ]


def build_graph(deps: Deps, checkpointer=None):
    s = deps.settings
    g = StateGraph(ResearchState)
    g.add_node("plan", partial(nodes.plan, deps=deps))
    g.add_node("research", build_research_subgraph(deps))
    g.add_node("merge_evidence", nodes.merge_evidence)
    g.add_node("write", partial(nodes.write, deps=deps))
    g.add_node("verify", partial(nodes.verify, deps=deps))
    g.add_node("revise", partial(nodes.revise, deps=deps))
    g.add_node("finish", partial(nodes.finish, deps=deps))

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out, ["research"])
    g.add_edge("research", "merge_evidence")  # waits for every branch (fan-in)
    g.add_edge("merge_evidence", "write")
    g.add_edge("write", "verify")
    g.add_conditional_edges(
        "verify",
        partial(nodes.after_verify, max_revise=s.max_revise_loops, max_cost=s.max_cost_usd),
        ["revise", "finish"],
    )
    g.add_edge("revise", "verify")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)
