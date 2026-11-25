"""Record a research run as a replay file for the public site.

    uv run python -m scripts.record_replay "Compare NVIDIA's and AMD's data-center growth"
    uv run python -m scripts.record_replay --offline --slug synthetic-acme \
        "How did Acme revenue grow in 2024?"

The file (frontend/public/replays/<slug>.json) holds every progress event with its
timestamp plus the final report, whose evidence entries carry the full source passages,
so the player can show citations without a backend. `kind` is "recorded" for a real
OpenAI run over real filings and "synthetic" for the offline fake-LLM demo, and the UI
labels each accordingly.
"""

import argparse
import asyncio
import json
import re
from datetime import UTC, datetime

from app.config import BACKEND_DIR, get_settings
from scripts.common import make_deps, run_question

REPLAY_DIR = BACKEND_DIR.parent / "frontend" / "public" / "replays"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--slug")
    ap.add_argument("--offline", action="store_true", help="fake LLM over fictional fixtures")
    args = ap.parse_args()

    settings = get_settings()
    deps = await make_deps(settings, args.offline)
    events, report = await run_question(deps, args.question)
    if report is None:
        raise SystemExit("run did not finish; not saving a replay")

    slug = args.slug or slugify(args.question)
    replay = {
        "slug": slug,
        "kind": "synthetic" if args.offline else "recorded",
        "question": args.question,
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": (
            {"note": "offline fake LLM, fictional fixture filings"}
            if args.offline
            else {
                "small": settings.small_model,
                "large": settings.large_model,
                "embedding": settings.embedding_model,
            }
        ),
        "events": events,
    }
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    (REPLAY_DIR / f"{slug}.json").write_text(json.dumps(replay, indent=1, default=str))

    # index.json lists the available replays for the home page.
    index_path = REPLAY_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    index = [r for r in index if r["slug"] != slug]
    index.append(
        {
            "slug": slug,
            "question": args.question,
            "kind": replay["kind"],
            "recorded_at": replay["recorded_at"],
        }
    )
    index_path.write_text(json.dumps(index, indent=1))
    print(
        f"saved {REPLAY_DIR / f'{slug}.json'}: {len(events)} events, "
        f"{report['supported_claims']}/{report['total_claims']} claims supported, "
        f"${report['total_cost_usd']:.4f}"
    )


if __name__ == "__main__":
    asyncio.run(main())
