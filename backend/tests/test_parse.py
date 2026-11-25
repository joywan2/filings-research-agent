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


def test_running_page_headers_do_not_split_sections():
    # Like Microsoft's 10-K: "Item 1A" repeated at the top of every page.
    text = "\n".join(
        [
            "Item 1. | Business | 3",
            "Item 1A. | Risk Factors | 14",
            "Item 1",
            "ITEM 1. BUSINESS",
            "We build software. " * 20,
            "12",
            "Item 1",
            "More business text. " * 20,
            "Item 1A",
            "ITEM 1A. RISK FACTORS",
            "Competition is intense. " * 20,
            "Table of Contents",
            "Item 1A",
            "Cyber attacks could hurt us. " * 20,
            "Item 1B, 1C",
            "ITEM 1B. UNRESOLVED STAFF COMMENTS",
            "None.",
        ]
    )
    sections = {s.code: s for s in split_sections(text)}
    assert "More business text" in sections["1"].text  # page 2 kept
    risk = sections["1A"].text
    assert "Competition" in risk and "Cyber attacks" in risk
    assert "Table of Contents" not in risk and "\nItem 1A\n" not in risk
    assert sections["1"].title == "Business"


def test_title_fallback_for_non_standard_layout():
    # Like Intel's 10-K: organised by topic, "Item" numbers only in a cross-reference index.
    body = "Lorem ipsum revenue text. " * 100
    text = "\n".join(
        [
            "Management's Discussion and Analysis",
            "Risk Factors | 37",
            "Our Business",
            body,
            "Management's Discussion and Analysis",
            body,
            "Risk Factors",
            "Supply chain risk. " * 150,
            "Financial Statements and Supplemental Details",
            body,
            "Form 10-K Cross-Reference Index",
            "Item 1A. | Risk Factors | Pages 37 - 51",
        ]
    )
    sections = {s.code: s for s in split_sections(text)}
    assert {"1", "1A", "7", "8"} <= set(sections)
    assert "Supply chain risk" in sections["1A"].text
    assert sections["7"].title.startswith("Management")
