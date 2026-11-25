from app.agent.citations import citation_ids, extract_claims, is_no_info_statement, strip_citations


def test_citation_ids_variants():
    assert citation_ids("A [E1] and [E2, E3] and [E3; E10].") == ["E1", "E2", "E3", "E10"]


def test_extract_claims_skips_headings_and_handles_markers():
    md = """# Report
## Summary
Revenue was $1,250.4 million [E1]. Gross margin rose to 41.3% [E2].
- Acme Robotics, Inc. relies on two lidar suppliers [E3].
Net income grew. [E4] It was $98.6 million [E4].
| table | row |
"""
    claims = extract_claims(md)
    texts = [c.text for c in claims]
    assert len(claims) == 5
    assert claims[0].citations == ["E1"]
    assert texts[2].startswith("Acme Robotics, Inc. relies")  # "Inc." did not split
    assert claims[3].citations == ["E4"]  # trailing marker moved back to its sentence
    assert claims[4].text == "It was $98.6 million [E4]."


def test_uncited_and_no_info():
    claims = extract_claims("The filings do not disclose the stock price.")
    assert claims[0].citations == []
    assert is_no_info_statement(claims[0].text)
    assert not is_no_info_statement("Revenue grew 20%.")


def test_strip_citations():
    assert strip_citations("Revenue grew 20% [E1, E2].") == "Revenue grew 20% ."


def test_title_lines_without_hash_are_not_claims():
    md = "**Summary**\nRevenue grew 20% [E1].\nIntel R&D Spending\nIntel spent more."
    claims = extract_claims(md)
    assert [c.text for c in claims] == ["Revenue grew 20% [E1].", "Intel spent more."]
