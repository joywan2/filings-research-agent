"""Download 10-K filings from SEC EDGAR.

Uses the free JSON APIs (no scraping of search pages):
  * https://www.sec.gov/files/company_tickers.json      ticker -> CIK
  * https://data.sec.gov/submissions/CIK##########.json  a company's filing history
SEC asks for a descriptive User-Agent with contact details and <= 10 requests/second.

Files are saved as   <data_dir>/raw/<TICKER>/<FISCAL_YEAR>.html  (+ .json metadata),
the same layout the fictional fixtures use, so the indexer has a single code path.
"""

import asyncio
import json
from pathlib import Path

import httpx

from app.retrieval.models import FilingMeta

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
REQUEST_GAP_S = 0.2  # stay well below SEC's 10 req/s limit


def filing_url(cik: int, accession: str, primary_document: str) -> str:
    return ARCHIVE_URL.format(cik=cik, acc=accession.replace("-", ""), doc=primary_document)


def select_10k_filings(submissions: dict, years: int) -> list[dict]:
    """Pick the latest `years` original 10-K filings (no 10-K/A amendments).

    fiscal_year is the year of the period end ("reportDate"): NVIDIA's year ending
    2025-01-26 is FY2025 and Apple's ending 2024-09-28 is FY2024, matching how each
    company names its own fiscal years.
    """
    recent = submissions["filings"]["recent"]
    picked: dict[int, dict] = {}
    for i, form in enumerate(recent["form"]):
        if form != "10-K":
            continue
        report_date = recent["reportDate"][i]
        if not report_date:
            continue
        fy = int(report_date[:4])
        if fy in picked:  # keep the first (= most recent) filing per fiscal year
            continue
        picked[fy] = {
            "fiscal_year": fy,
            "accession": recent["accessionNumber"][i],
            "filing_date": recent["filingDate"][i],
            "primary_document": recent["primaryDocument"][i],
        }
    return [picked[fy] for fy in sorted(picked, reverse=True)[:years]]


class EdgarClient:
    def __init__(self, user_agent: str):
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC_USER_AGENT must be set to 'Your Name your.email@example.com' "
                "(SEC requires contact info in the User-Agent)."
            )
        self._client = httpx.AsyncClient(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=60,
            follow_redirects=True,
        )

    async def _get(self, url: str) -> httpx.Response:
        await asyncio.sleep(REQUEST_GAP_S)
        resp = await self._client.get(url)
        resp.raise_for_status()
        return resp

    async def ticker_to_cik(self) -> dict[str, int]:
        data = (await self._get(TICKERS_URL)).json()
        return {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}

    async def download_company(
        self, ticker: str, company: str, cik: int, years: int, raw_dir: Path
    ) -> list[FilingMeta]:
        submissions = (await self._get(SUBMISSIONS_URL.format(cik=cik))).json()
        out = []
        for f in select_10k_filings(submissions, years):
            url = filing_url(cik, f["accession"], f["primary_document"])
            meta = FilingMeta(
                ticker=ticker,
                company=company,
                fiscal_year=f["fiscal_year"],
                filing_date=f["filing_date"],
                accession=f["accession"],
                url=url,
            )
            dest = raw_dir / ticker / f"{meta.fiscal_year}.html"
            if not dest.exists():
                html = (await self._get(url)).text
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(html, encoding="utf-8")
            dest.with_suffix(".json").write_text(meta.model_dump_json(indent=2))
            out.append(meta)
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


def iter_raw_filings(raw_dir: Path):
    """Yield (FilingMeta, html) for every <TICKER>/<YEAR>.html with a .json next to it."""
    for meta_path in sorted(raw_dir.glob("*/*.json")):
        html_path = meta_path.with_suffix(".html")
        if html_path.exists():
            meta = FilingMeta(**json.loads(meta_path.read_text()))
            yield meta, html_path.read_text(encoding="utf-8", errors="replace")
