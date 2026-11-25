"""Turn an EDGAR 10-K HTML document into plain text split by "Item" sections.

Two problems make this harder than `soup.get_text()`:
  1. Layout: EDGAR HTML is mostly <div>/<span> soup, and tables split "$" and the number
     into different cells. We emit one line per block element and one line per table row.
  2. Every 10-K starts with a table of contents that repeats all the "Item 1A. Risk
     Factors" headings. We keep, for each item, the occurrence followed by the most text —
     the TOC entry is followed by a page number, the real heading by the section body.
"""

import re
import warnings

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

from app.retrieval.models import Section

STANDARD_TITLES: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "[Reserved]",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

BLOCK_TAGS = ["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"]

# "Item 7.", "ITEM 1A:", "Item 7A —", optionally followed by the title on the same line.
ITEM_HEADING = re.compile(r"^\s*item\s+(\d{1,2}[abc]?)\s*[\.:\-–—]?\s*(.*)$", re.I)


def _table_to_lines(table: Tag) -> str:
    lines = []
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        merged: list[str] = []
        for cell in cells:
            # EDGAR puts "$" before and "%" / ")" after a number in their own cells.
            if merged and merged[-1] in ("$", "(") or merged and cell in ("%", ")", "%)"):
                merged[-1] = merged[-1] + cell
            else:
                merged.append(cell)
        if merged:
            lines.append(" | ".join(merged))
    return "\n" + "\n".join(lines) + "\n"


def html_to_text(html: str) -> str:
    # Inline-XBRL filings start with an <?xml?> declaration but are HTML in practice.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    # Inline-XBRL filings hide a machine-readable header in display:none blocks.
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()
    for tag in soup.find_all(re.compile(r"^ix:header$", re.I)):
        tag.decompose()
    for table in soup.find_all("table"):
        table.replace_with(NavigableString(_table_to_lines(table)))
    for br in soup.find_all("br"):
        br.replace_with(NavigableString("\n"))
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append(NavigableString("\n"))

    text = soup.get_text("")
    text = text.replace("\xa0", " ").replace("​", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


# Running page headers/footers and page furniture that carry no content.
PAGE_FURNITURE = re.compile(
    r"^(\d{1,3}|table of contents|item\s+\d{1,2}[abc]?(\s*,\s*\d{1,2}[abc]?)*)$", re.I
)

# Fallback for filers that use their own layout instead of "Item N." headings (Intel's
# 10-K is organised by topic, with a cross-reference index at the end): a stand-alone
# line equal to one of these titles starts the corresponding item.
TITLE_HEADINGS: list[tuple[re.Pattern, str]] = [
    (re.compile(p, re.I), code)
    for p, code in [
        (r"^(our )?business$", "1"),
        (r"^risk factors$", "1A"),
        (r"^cybersecurity$", "1C"),
        (r"^properties$", "2"),
        (r"^legal proceedings$", "3"),
        (
            r"^management.s discussion and analysis"
            r"( of financial condition and results of operations)?$",
            "7",
        ),
        (r"^quantitative and qualitative disclosures about market risk$", "7A"),
        (r"^(consolidated )?financial statements( and supplementa(l|ry) (details|data))?$", "8"),
        (r"^controls and procedures$", "9A"),
    ]
]


def _find_headings(lines: list[str]) -> list[tuple[int, str, str]]:
    headings = []  # (line index, item code, title on that line)
    for i, line in enumerate(lines):
        if len(line) > 200:
            continue
        m = ITEM_HEADING.match(line)
        if m and m.group(1).upper() in STANDARD_TITLES:
            headings.append((i, m.group(1).upper(), m.group(2).strip(" .")))
    return headings


def _find_title_headings(lines: list[str]) -> list[tuple[int, str, str]]:
    headings = []
    for i, line in enumerate(lines):
        if len(line) > 120:
            continue
        for pattern, code in TITLE_HEADINGS:
            if pattern.match(line.strip()):
                headings.append((i, code, ""))
                break
    return headings


def _sections_from(lines: list[str], headings: list[tuple[int, str, str]]) -> list[Section]:
    # 1. Merge runs of the same item: many filers repeat "Item 1A" as a running page
    #    header, which would otherwise cut the section into page-sized pieces.
    runs: list[tuple[int, str, str]] = []
    for h in headings:
        if runs and runs[-1][1] == h[1]:
            continue
        runs.append(h)

    # 2. Body of each run = lines until the next run. For each item code keep the
    #    longest body: that is the real section, not its table-of-contents entry.
    best: dict[str, tuple[int, str, list[str]]] = {}
    for n, (start, code, title) in enumerate(runs):
        end = runs[n + 1][0] if n + 1 < len(runs) else len(lines)
        body = [ln for ln in lines[start + 1 : end] if not PAGE_FURNITURE.match(ln.strip())]
        if code not in best or sum(map(len, body)) > sum(map(len, best[code][2])):
            best[code] = (start, title, body)

    sections = []
    for code, (_, title, body) in sorted(best.items(), key=lambda kv: kv[1][0]):
        body_text = "\n".join(body).strip()
        if not body_text:
            continue
        # Strip trailing page numbers / dot leaders that sometimes stick to titles.
        clean_title = re.sub(r"[\s\.]*\d+$", "", title).strip(" |") or STANDARD_TITLES[code]
        if clean_title.isupper() or "|" in clean_title:  # "RISK FACTORS" -> "Risk Factors"
            clean_title = STANDARD_TITLES[code]
        sections.append(Section(code=code, title=clean_title, text=body_text))
    return sections


def _substantial(sections: list[Section]) -> int:
    return sum(1 for s in sections if len(s.text) > 2000)


def split_sections(text: str) -> list[Section]:
    """Split 10-K text into Item sections, skipping the table of contents."""
    lines = text.splitlines()
    sections = _sections_from(lines, _find_headings(lines))
    if _substantial(sections) < 3:
        fallback = _sections_from(lines, _find_title_headings(lines))
        if _substantial(fallback) > _substantial(sections):
            return fallback
    return sections


def parse_10k(html: str) -> list[Section]:
    return split_sections(html_to_text(html))
