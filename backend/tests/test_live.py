"""Smoke test against the real OpenAI API and the built index. Skipped unless both exist
(costs a few cents). Run with:  uv run pytest -m llm"""

import pytest

from app.config import get_settings

settings = get_settings()
pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(
        not settings.openai_api_key or not settings.index_path.exists(),
        reason="needs OPENAI_API_KEY and a built index (scripts.build_index)",
    ),
]


async def test_live_search_returns_results():
    from app.retrieval.factory import build_live_search

    search = build_live_search(settings)
    ticker, year = search.corpus()[0]
    results = await search.search_filings("revenue", company=ticker, year=year, k=3)
    assert results and all(r.chunk.ticker == ticker for r in results)


async def test_live_single_question_is_cited():
    from scripts.common import make_deps, run_question

    deps = await make_deps(settings, offline=False)
    ticker, _ = deps.retriever.corpus()[0]
    _, report = await run_question(
        deps, f"What was {ticker}'s total revenue in its latest fiscal year?"
    )
    assert report is not None and report["total_claims"] > 0
    assert all(c["citations"] or "not" in c["text"].lower() for c in report["claims"])
