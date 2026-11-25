from app.retrieval.fusion import RRF_K, reciprocal_rank_fusion
from app.retrieval.models import Chunk


def chunk(cid: str) -> Chunk:
    return Chunk(
        id=cid,
        ticker="ACME",
        company="Acme",
        fiscal_year=2024,
        section="7",
        section_title="MD&A",
        text=cid,
    )


def test_document_in_both_lists_wins():
    a, b, c = chunk("a"), chunk("b"), chunk("c")
    fused = reciprocal_rank_fusion([a, b], [c, b])
    assert fused[0].chunk.id == "b"  # rank 2 + rank 2 beats a single rank 1
    assert fused[0].vector_rank == 2 and fused[0].keyword_rank == 2


def test_scores_follow_formula():
    a, b = chunk("a"), chunk("b")
    fused = {r.chunk.id: r.score for r in reciprocal_rank_fusion([a, b], [a])}
    assert fused["a"] == 1 / (RRF_K + 1) + 1 / (RRF_K + 1)
    assert fused["b"] == 1 / (RRF_K + 2)


def test_ties_are_deterministic_and_empty_lists_ok():
    a, b = chunk("a"), chunk("b")
    fused = reciprocal_rank_fusion([b], [a])
    assert [r.chunk.id for r in fused] == ["a", "b"]
    assert reciprocal_rank_fusion([], []) == []
