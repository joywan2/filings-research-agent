from app.retrieval.chunking import chunk_filing, chunk_section
from app.retrieval.models import FilingMeta, Section
from app.retrieval.parse import parse_10k

META = FilingMeta(ticker="ACME", company="Acme Robotics, Inc. (fictional)", fiscal_year=2024)


def test_chunks_carry_metadata_and_stable_ids(acme_2024_html):
    chunks = chunk_filing(parse_10k(acme_2024_html), META)
    assert chunks
    first = chunks[0]
    assert (first.ticker, first.fiscal_year, first.section) == ("ACME", 2024, "1")
    assert first.id == "ACME-2024-1-000"
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunks_never_cross_sections(acme_2024_html):
    for c in chunk_filing(parse_10k(acme_2024_html), META):
        if c.section == "1A":
            assert "Total revenue" not in c.text


def test_packing_respects_max_chars_and_overlaps():
    paragraphs = [f"Paragraph {i} " + "word " * 30 for i in range(20)]
    section = Section(code="7", title="MD&A", text="\n".join(paragraphs))
    chunks = chunk_section(section, META, max_chars=500)
    assert len(chunks) > 3
    assert all(len(c.text) <= 500 + 200 for c in chunks)  # + one carried paragraph
    # Overlap: the last paragraph of chunk n starts chunk n+1.
    assert chunks[0].text.splitlines()[-1] == chunks[1].text.splitlines()[0]


def test_long_paragraph_is_split_on_sentences():
    long = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_section(Section(code="1", title="Business", text=long), META, max_chars=300)
    assert len(chunks) > 5
    assert chunks[0].text.endswith("here.")


def test_header_has_context():
    c = chunk_filing([Section(code="1A", title="Risk Factors", text="Supply risk.")], META)[0]
    assert c.header() == "Acme Robotics, Inc. (fictional) (ACME) 10-K FY2024, Item 1A Risk Factors"
