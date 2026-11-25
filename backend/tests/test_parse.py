from app.retrieval.parse import html_to_text, parse_10k, split_sections


def test_sections_found_in_order_and_toc_skipped(acme_2024_html):
    sections = parse_10k(acme_2024_html)
    assert [s.code for s in sections] == ["1", "1A", "1B", "7", "7A", "8"]
    risk = next(s for s in sections if s.code == "1A")
    # The real section body, not the table-of-contents line ("Risk Factors | 5").
    assert "lidar sensors" in risk.text
    assert risk.title == "Risk Factors"


def test_hidden_xbrl_header_and_styles_removed(acme_2024_html):
    text = html_to_text(acme_2024_html)
    assert "hidden xbrl header" not in text
    assert "color:red" not in text


def test_table_cells_merge_currency_and_percent(acme_2024_html):
    text = html_to_text(acme_2024_html)
    assert "Total revenue | $1,250.4 | $1,042.0 | 20%" in text
    assert "Cost of revenue | (734.0) | (636.7)" in text


def test_uppercase_headings_get_standard_titles(fixture_dir):
    sections = parse_10k((fixture_dir / "ACME" / "2023.html").read_text())
    titles = {s.code: s.title for s in sections}
    assert titles["1A"] == "Risk Factors"
    assert titles["7"].startswith("Management's Discussion")


def test_h2_headings_and_dot_leader_toc(fixture_dir):
    sections = parse_10k((fixture_dir / "GLBX" / "2024.html").read_text())
    assert [s.code for s in sections] == ["1", "1A", "7", "8"]
    assert "single foundry in Taiwan" in next(s.text for s in sections if s.code == "1A")


def test_split_sections_ignores_non_item_lines():
    text = (
        "Intro\nItem 7. MD&A\nRevenue grew.\nItem 99. Not real\n"
        "Item 8. Financial Statements\nTables"
    )
    sections = split_sections(text)
    assert [s.code for s in sections] == ["7", "8"]
    assert "Item 99" in sections[0].text  # unknown item codes are body text
