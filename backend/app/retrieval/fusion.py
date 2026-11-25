"""Reciprocal Rank Fusion (Cormack et al., 2009).

Vector similarity (cosine) and full-text rank (ts_rank) live on different, incomparable
scales, so we fuse by *rank* instead of by score:

    rrf(d) = sum over result lists L containing d of  1 / (k + rank_L(d))

with ranks starting at 1. k=60 is the value from the paper: it damps the advantage of
the very top positions so a document ranked well by *both* retrievers beats one ranked
first by only one of them.
"""

from collections.abc import Sequence

from app.retrieval.models import Chunk, SearchResult

RRF_K = 60


def reciprocal_rank_fusion(
    vector_hits: Sequence[Chunk], keyword_hits: Sequence[Chunk], k: int = RRF_K
) -> list[SearchResult]:
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    vector_rank: dict[str, int] = {}
    keyword_rank: dict[str, int] = {}

    for rank, chunk in enumerate(vector_hits, start=1):
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
        chunks[chunk.id] = chunk
        vector_rank[chunk.id] = rank
    for rank, chunk in enumerate(keyword_hits, start=1):
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
        chunks[chunk.id] = chunk
        keyword_rank[chunk.id] = rank

    # Ties broken by id so results are deterministic (matters for tests and caching).
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [
        SearchResult(
            chunk=chunks[cid],
            score=scores[cid],
            vector_rank=vector_rank.get(cid),
            keyword_rank=keyword_rank.get(cid),
        )
        for cid in ordered
    ]
