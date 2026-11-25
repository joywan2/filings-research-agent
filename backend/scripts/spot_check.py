"""Spot-check retrieval: does search_filings put the right section in the top 5?

    uv run python -m scripts.spot_check          # needs OPENAI_API_KEY + built index
    uv run python -m scripts.spot_check -v       # also print the top passages to eyeball

A query is a hit when one of the top-5 results comes from the expected company and
10-K section ("latest" = the newest fiscal year indexed for that company). The section
expectations are educated guesses about where each fact lives; review them once
against the real filings.
"""

import argparse
import asyncio
import json

from app.config import BACKEND_DIR, get_settings
from app.retrieval.factory import build_live_search


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    settings = get_settings()
    if not settings.openai_api_key or not settings.index_path.exists():
        raise SystemExit("needs OPENAI_API_KEY and a built index (scripts.build_index)")
    search = build_live_search(settings)
    latest: dict[str, int] = {}
    for ticker, year in search.corpus():
        latest[ticker] = max(year, latest.get(ticker, 0))

    path = BACKEND_DIR / "eval" / "retrieval_queries.jsonl"
    items = [json.loads(line) for line in path.open() if line.strip()]
    hits = 0
    for item in items:
        year = latest.get(item["company"]) if item["year"] == "latest" else item["year"]
        results = await search.search_filings(
            item["query"], company=item["company"], year=year, section=item["section"], k=5
        )
        hit = any(r.chunk.section == item["expect_section"] for r in results)
        hits += hit
        got = ", ".join(f"{r.chunk.section}" for r in results)
        print(f"{'HIT ' if hit else 'MISS'} {item['id']:4} {item['query'][:50]:50} sections: {got}")
        if args.verbose:
            for r in results[:3]:
                print(f"       {r.chunk.id}: {r.chunk.text[:160]!r}")
    print(f"\nhit@5: {hits}/{len(items)}")


if __name__ == "__main__":
    asyncio.run(main())
