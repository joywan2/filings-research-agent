"""Helpers shared by the command-line scripts: build deps and run one question."""

import time

from app.agent.graph import build_graph
from app.agent.nodes import Deps
from app.config import Settings
from app.llm.fake import OfflineLLM
from app.retrieval.factory import build_live_search, build_offline_search


async def make_deps(settings: Settings, offline: bool) -> Deps:
    if offline:
        return Deps(OfflineLLM(), await build_offline_search(), settings)
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is not set (use --offline for the fake-LLM demo).")
    from app.llm.openai_llm import OpenAILLM

    return Deps(OpenAILLM(settings), build_live_search(settings), settings)


async def run_question(deps: Deps, question: str) -> tuple[list[dict], dict | None]:
    """Run the graph once (no checkpointer); return (timed events, final report)."""
    graph = build_graph(deps)
    start = time.monotonic()
    events: list[dict] = [{"type": "run_started", "question": question, "t_ms": 0}]
    report = None
    async for _ns, ev in graph.astream(
        {"question": question}, stream_mode="custom", subgraphs=True
    ):
        events.append({**ev, "t_ms": int((time.monotonic() - start) * 1000)})
        if ev["type"] == "report_done":
            report = ev["report"]
    return events, report
