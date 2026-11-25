import pytest

from app.retrieval.companies import normalize_company
from app.retrieval.edgar import EdgarClient, filing_url, select_10k_filings

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["10-Q", "10-K", "10-K/A", "10-K", "10-K"],
            "accessionNumber": [
                "0-q",
                "0001-25-000001",
                "0001-24-000009",
                "0001-24-000002",
                "0001-23-000003",
            ],
            "filingDate": ["2025-05-01", "2025-02-20", "2024-06-01", "2024-02-21", "2023-02-22"],
            "reportDate": ["2025-03-31", "2025-01-26", "2024-01-28", "2024-01-28", "2023-01-29"],
            "primaryDocument": ["q.htm", "k25.htm", "ka.htm", "k24.htm", "k23.htm"],
        }
    }
}


def test_select_latest_original_10ks():
    picked = select_10k_filings(SUBMISSIONS, years=2)
    assert [p["fiscal_year"] for p in picked] == [2025, 2024]
    assert picked[1]["primary_document"] == "k24.htm"  # the amendment is skipped


def test_filing_url_strips_dashes():
    assert filing_url(1045810, "0001045810-25-000023", "nvda-20250126.htm") == (
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm"
    )


def test_user_agent_is_required():
    with pytest.raises(ValueError):
        EdgarClient("")


def test_company_normalisation():
    assert normalize_company("Nvidia") == "NVDA"
    assert normalize_company("nvda") == "NVDA"
    assert normalize_company("Google") == "GOOGL"
    assert normalize_company("Unknown Co") is None
