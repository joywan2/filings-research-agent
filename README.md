# Filings Research Agent

A deep-research agent for SEC 10-K filings. You ask a question, and the agent breaks it into sub-questions, researches them in parallel over a hybrid search index of the filings, and writes a report in which every claim cites its source passage. Before answering, it checks those citations, comparing numbers in code. Click a citation in the report to see the exact passage from the filing.

> **Live demo:** TODO, add the link after deploying (see [Deploy](#deploy)).
> **Screenshot:** TODO.

Example question: *"Compare NVIDIA's and AMD's data-center revenue growth in their most recent fiscal year and the main risks each one lists."*

Stack: Python 3.12 (uv), FastAPI, LangGraph, SQLite (FTS5 plus numpy vectors), OpenAI (chat and embeddings), Next.js (TypeScript).

---

## Architecture

The code has four layers, and each layer only calls the one below it.

```mermaid
flowchart LR
    subgraph Web["Website (Next.js, frontend/)"]
        UI["Question box<br/>live progress panel<br/>report + citation popups"]
        RP["Replay player<br/>(recorded runs, no backend)"]
    end
    subgraph API["API (FastAPI, backend/app/main.py)"]
        R["POST /api/research"]
        S["GET /events (SSE)"]
        E["GET /evidence/{id}"]
        G["access code + per-IP rate limit"]
    end
    subgraph Agent["Agent layer (LangGraph, backend/app/agent/)"]
        GR["plan → research ×N → write → verify ⇄ revise"]
        CK[("SQLite checkpointer")]
    end
    subgraph Data["Tools & data (backend/app/retrieval/)"]
        SF["search_filings(query, company, year, section)"]
        IDX[("index.sqlite<br/>chunks + FTS5 + vectors")]
        ED["EDGAR download + parser"]
    end
    UI --> R & S & E
    R --> GR
    GR --> CK
    GR --> SF --> IDX
    ED -.build_index.-> IDX
    RP -.reads.-> JSON[("public/replays/*.json")]
```

### The LangGraph flow

```mermaid
flowchart TD
    START([START]) --> plan["plan (large model)<br/>1–6 sub-questions as structured output,<br/>tagged company / year / 10-K section"]
    plan -- "Send() one per sub-question,<br/>run in parallel" --> research
    subgraph research["research subgraph (small model), one per sub-question"]
        direction TB
        rt[retrieve<br/>search_filings with filters] --> ex["extract evidence<br/>(verbatim quotes, checked in code)"]
        ex -- "thin evidence and round ≤ 3:<br/>rewritten query" --> rt
    end
    research --> merge["merge_evidence<br/>dedupe, number E1..En"]
    merge --> write["write (large model)<br/>every claim cites [E#]"]
    write --> verify["verify<br/>code: citations exist, numbers match<br/>small model: meaning supported"]
    verify -- "claims failed and<br/>loops < 2 and cost < cap" --> revise["revise (large model)<br/>fix or drop failed claims"]
    revise --> verify
    verify -- "all supported, or a limit hit" --> finish([finish → report_done])
```

The research loop's three rounds work like this. Round 1 uses the planner's filters. Round 2 retries with the query that the extractor rewrote. Round 3 also drops the section filter, because the section is the tag the planner gets wrong most often.

---

## Skills demonstrated

| Skill (from agent-engineering job descriptions) | Where it lives |
|---|---|
| Planning / multi-step reasoning | `plan` node with Pydantic structured output, normalised in code: [`app/agent/nodes.py`](backend/app/agent/nodes.py) |
| Parallel agent orchestration | LangGraph `Send` fan-out, a subgraph per sub-question, reducers for the fan-in: [`app/agent/graph.py`](backend/app/agent/graph.py), [`app/agent/state.py`](backend/app/agent/state.py) |
| RAG with hybrid retrieval | FTS5 bm25 plus numpy cosine, Reciprocal Rank Fusion, metadata filters: [`app/retrieval/store.py`](backend/app/retrieval/store.py), [`fusion.py`](backend/app/retrieval/fusion.py), [`search.py`](backend/app/retrieval/search.py) |
| Document processing | EDGAR HTML to Item sections (skips the table of contents), section-based chunking: [`parse.py`](backend/app/retrieval/parse.py), [`chunking.py`](backend/app/retrieval/chunking.py) |
| Hallucination control | Quotes must be verbatim substrings, every claim cites `[E#]`, numbers checked in code, a verify ⇄ revise loop: [`numbers.py`](backend/app/agent/numbers.py), [`citations.py`](backend/app/agent/citations.py) |
| Cost and latency control | Small vs large model per node, token and USD cost per node, cost cap, loop caps: [`app/llm/`](backend/app/llm/), `after_verify` in `nodes.py` |
| Reliability | SQLite checkpointer, so a failed run resumes from its last finished step (`POST /api/research/{id}/resume`): [`app/api/runs.py`](backend/app/api/runs.py) |
| Evals | 10 hand-checkable questions plus 10 retrieval spot checks, with runners: [`backend/eval/`](backend/eval/), [`scripts/run_eval.py`](backend/scripts/run_eval.py) |
| Testing | 56 offline pytest tests that use a scripted fake LLM and a fake retriever, plus CI: [`backend/tests/`](backend/tests/), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |
| Full-stack streaming | Typed progress events over SSE, consumed by a React reducer: [`events.py`](backend/app/agent/events.py), [`frontend/lib/progress.ts`](frontend/lib/progress.ts) |

---

## Key design choices

**1. Retrieval store: options were pgvector, a hosted vector DB, or SQLite with FTS5 and numpy. I chose SQLite.**
The corpus is 10 filings, a few thousand chunks. At that size, brute-force cosine similarity over a numpy matrix takes about a millisecond. SQLite's FTS5 provides real bm25 keyword search. The whole index is a single file that ships with the backend, so there is no database server to run or pay for. The `SQLiteStore` interface (vector search, keyword search, get) is small, so moving to pgvector later would only mean writing a second implementation of that one class.

**2. Fusion: options were a weighted sum of normalised scores, or Reciprocal Rank Fusion (RRF). I chose RRF with k=60.**
Cosine similarity and bm25 scores live on unrelated scales, and any weighted sum needs tuning. RRF uses only ranks (`Σ 1/(k + rank)`), so a passage that both retrievers rank well beats one that only a single retriever ranks first. Keyword search matters for filings because exact terms ("Data Center", "Item 1A") and numbers are what users ask about. Embeddings miss those but catch paraphrases.

**3. Verification: options were trusting the writer, an LLM judge only, or code checks first and then an LLM judge. I chose code checks first.**
The checks in code are deterministic and free. A claim must cite an evidence id that exists, and every number in the claim must appear in the cited passage, within the precision the claim itself states. For example, "$1.25 billion" matches "$1,250.4 million", but "$1.4 billion" does not. A percentage may also be derived from two quoted figures (growth or share). Only claims that pass go to one batched small-model call that checks meaning (company, year, direction). A deliberately wrong number is caught in code before any model sees it (`tests/test_graph.py::test_wrong_number_is_caught_and_revised`).

**4. Evidence ids under parallelism: options were a shared counter, per-branch prefixes, or temporary ids numbered after the fan-in. I chose numbering after the fan-in.**
Parallel `Send` branches cannot safely share a counter. Each branch emits evidence with a temporary id. One `merge_evidence` node deduplicates the evidence and numbers it `E1..En` in sub-question order, so the writer sees short, stable ids.

**5. Public demo: options were an open live endpoint, a login, or replays of real runs. I chose replays by default, with a gated live mode.**
An open live endpoint lets anyone spend the API budget. The public site plays back recorded runs (`frontend/public/replays/*.json`). Each recording holds the real event stream with timings, plus the passages that the citation popups need, so it is instant, free and always available. Live mode exists behind an access code and a per-IP rate limit.

Chunking follows the same idea. Chunks never cross a 10-K "Item" boundary, so each chunk carries one section label (1A Risk Factors, 7 MD&A, …) that the planner can filter on. Each chunk also gets a context header ("NVIDIA (NVDA) 10-K FY2025, Item 7 …") before it is embedded.

---

## Cost control

- **Model per node:** the large model handles plan, write and revise. The small model handles research extraction and verify. Both can be overridden with `SMALL_MODEL`, `LARGE_MODEL` and `NODE_MODELS`.
- **Cost tracking:** every LLM call records its tokens and cost into `state.costs[node]`. Parallel branches sum through a reducer. The UI shows a running total from `cost_update` events.
- **Limits:**
  - At most 6 sub-questions and 3 research rounds per sub-question.
  - At most 2 revise loops.
  - `MAX_COST_USD` per run: once it is reached, the agent stops revising and returns the report with the unverified claims marked.
  - The cap is checked at the revise loop. Research is bounded by the sub-question and round caps.
- Prices in `MODEL_PRICES` are configurable. Check them against your provider's current price list.

---

## Evaluation

| Set | File | What is measured |
|---|---|---|
| 10 research questions: 4 single facts, 3 trends, 2 cross-company comparisons, 1 unanswerable | `backend/eval/questions.jsonl` | **Answer accuracy:** a question counts as correct when every hand-filled `must_include` value appears in the report (numbers are compared with the verifier's rounding-aware matcher). The unanswerable question is correct when the report says the information was not found. **Citation support rate:** the share of claims whose citation actually supports them. |
| 10 retrieval spot checks | `backend/eval/retrieval_queries.jsonl` | hit@5: whether the expected company and 10-K section appear in the top 5 results |

The verifier's own support rate is the system grading itself. `run_eval` therefore also writes every claim with its cited quotes to `data/eval_results/claims.csv` for manual checking, and the number reported below should come from that manual check.

### Results

Measured on 2026-11-24 over the default corpus (NVDA, AMD, INTC, MSFT and AAPL, the two newest 10-Ks each: 2,486 chunks). Models: `gpt-4.1` for plan, write and revise, `gpt-4.1-mini` for research and verify, and `text-embedding-3-small` at 512 dimensions. Each run asked every question once.

> **Caveat:** the expected answers (`must_include`) in `eval/questions.jsonl` were **drafted by Claude from the filing text** (each entry names its source chunk). They are marked "needs human review" and still await the author's check against the filings.

| Run | Code state | Answer accuracy | Citation support (verifier's own judgement) | Cost (10 questions) |
|---|---|---|---|---|
| 1 | first version | 8/10 (wrong: t2, u1) | 60/72 = 83% | $0.139 |
| 2 | verifier explains before deciding; bold/plain title lines no longer counted as claims; writer told to stay on the question | 8/10 (wrong: f3, u1) | 53/54 = 98% | $0.133 |
| 3 | planner names a period (`latest` / `previous` / `specific`) and code turns it into an indexed year; writer and reviser told that each sentence needs its own citation | **9/10** (wrong: u1) | 53/55 = 96% | $0.121 |

How to read the runs:

- **Run 1 to run 2:** 10 of the 12 unsupported claims in run 1 were title lines such as "**Summary**" that were parsed as uncited claims. That parsing was fixed, so the claim totals of runs 1 and 2 are not directly comparable.
- **Run 2:** f3 failed because the planner chose Apple's FY2025 filing for "most recent fiscal year" when FY2026 was indexed. Run 3 fixes this by letting code resolve "latest".
- **u1 fails in every run** ("Apple's stock price on the day it filed its 10-K"). In run 3 the report cited the 10-K's *stock performance graph* ($238 for a $100 investment) as a "stock price", and a 2024 exhibit date as the filing date. Both claims passed verification: the numbers really are in the cited text, and the small-model judge missed that the table means something else. Verification is only as good as its reading of the table's semantics. This is the main known failure mode.

**Manual citation check (run 3):** Claude read all 55 claims against their cited text and judged **49/55** supported. The 6 it rejected:
- the four u1 claims described above
- one "no further breakdowns" sentence (f3) that the passage contradicts
- one sentence fragment ("Intel's reportable operating segments are:")

This check is also still pending the author's own review.

| Other metric | Result |
|---|---|
| Retrieval spot checks, hit@5 (expected company and section in the top 5) | 10/10 (each query is filtered by company and latest year) |
| Average cost per question (run 3) | ≈ $0.012 |

---

## Run it locally

Prerequisites: [uv](https://docs.astral.sh/uv/), Node 22 and pnpm.

### 1. Offline demo (no API keys)

Offline mode uses a fake keyword-heuristic LLM and an in-memory index built from three **fictional** fixture filings (Acme Robotics and Globex Devices, `backend/fixtures/filings/`). It exercises the whole pipeline (graph, API, UI) but makes no real model calls.

```bash
cd backend
uv sync
uv run pytest                                  # 56 offline tests; real-API tests are opt-in: -m llm
uv run uvicorn app.main:app --port 8001        # APP_MODE defaults to offline

# second terminal
cd frontend
pnpm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8001" > .env.local
pnpm dev --port 3001                           # open http://localhost:3001
```

In the UI, choose **Live**, then try "Compare Acme and Globex revenue growth in 2024".

### 2. Real filings (live mode)

```bash
cp .env.example .env
# edit .env: OPENAI_API_KEY=...  SEC_USER_AGENT="Your Name you@example.com"  APP_MODE=live

cd backend
uv run python -m scripts.build_index      # download → parse → chunk → embed → data/index.sqlite
uv run python -m scripts.spot_check -v    # retrieval spot checks
uv run uvicorn app.main:app --port 8001
```

`build_index` is the one command that (re)builds the index.

- **Download:** it fetches the latest `CORPUS_YEARS` (default 2) 10-Ks for each company in `CORPUS_TICKERS` (default NVDA, AMD, INTC, MSFT, AAPL) through SEC EDGAR's JSON APIs, with throttled requests. Raw HTML is cached in `backend/data/raw/` (git-ignored), so later rebuilds only re-embed. Use `--skip-download` to rebuild from the cache.
- **Size:** the default corpus (10 filings) produced 2,486 chunks and a 12.5 MB `backend/data/index.sqlite`, which is committed so a deploy needs no build step.
- **Embedding cost:** a few cents with `text-embedding-3-small`.
- **macOS TLS error:** if Python requests fail with "certificate is not standards compliant" (the OpenAI SDK's HTTP client uses the macOS trust store), point it at certifi's bundle: `export SSL_CERT_FILE=$(uv run python -m certifi)`.

### 3. Evals and replays

```bash
uv run python -m scripts.run_eval                 # ~$0.12 for the 10 questions
uv run python -m scripts.record_replay "Compare NVIDIA's and AMD's data-center revenue growth ..."
```

`record_replay` saves `frontend/public/replays/<slug>.json` and updates `index.json`. The four replays shipped were recorded from real runs on 2026-11-24 and are labelled "recorded real run" in the UI:
- the NVIDIA vs AMD data-center comparison
- NVIDIA's total revenue
- Microsoft's Intelligent Cloud trend
- an unanswerable question about Intel acquiring NVIDIA

The last one shows a partial result: 6/9 claims verified, because sentences such as "does not mention" were not recognised as no-information statements and were therefore flagged as uncited. `--offline` records a synthetic replay over the fictional fixtures, and the UI labels it as such.

---

## Deploy

The two parts deploy separately. The prebuilt index (`backend/data/index.sqlite`) is committed, so the backend needs no build step for data.

- **Frontend: Vercel**
  - Import the repo and set the root directory to `frontend`.
  - **Replay-only site:** leave `NEXT_PUBLIC_API_URL` unset. No backend is needed and nothing costs money.
  - **Live mode:** set `NEXT_PUBLIC_API_URL=https://<your-render-service>.onrender.com`.
- **Backend: Render**, native Python runtime with no Docker.
  - `render.yaml` is a Blueprint that runs `uv sync --frozen --no-dev` and then `uvicorn app.main:app`.
  - Set these as secrets in the dashboard:
    - `OPENAI_API_KEY`
    - `ACCESS_CODE`, which gates live runs
    - `CORS_ORIGINS`, e.g. `["https://your-app.vercel.app"]`
  - `RATE_LIMIT_PER_HOUR` and `MAX_COST_USD` are preset.
  - On Render's free plan the disk is ephemeral. The checkpoint DB and in-memory event logs reset on every deploy or restart, while the read-only index ships with the code.

---

## Repository layout

```
backend/
  app/
    main.py            FastAPI app (SSE, passages, resume, health)
    config.py          all settings (env / .env)
    api/               run manager (background runs + event fan-out), access code, rate limit
    agent/             LangGraph: state, graph wiring, nodes, prompts, citations, numbers, events
    llm/               LLM protocol, OpenAI implementation, scripted + offline fakes
    retrieval/         EDGAR download, parser, chunking, SQLite store, RRF, search_filings
  scripts/             build_index, spot_check, run_eval, record_replay
  eval/                questions.jsonl, retrieval_queries.jsonl
  fixtures/filings/    3 FICTIONAL 10-K-style HTML files for tests and the offline demo
  tests/               pytest (offline; live tests skip without key + index)
frontend/
  app/, components/    single-page UI: question box, progress panel, report, passage panel
  lib/                 event types, progress reducer, live SSE client, replay player
  public/replays/      recorded runs played on the public site
render.yaml            backend deploy (Render)
.github/workflows/     CI: ruff + pytest, eslint + next build
```

## Limitations and future work

- **Reranking:** a cross-encoder reranker (for example bge-reranker) after RRF is the most promising retrieval improvement. The next step would be to compare it on the eval set, with and without the reranker.
- **Web search:** there is none. The agent answers only from the indexed filings and says so when they do not contain the answer.
- **Offline mode is not an LLM:** its "reports" are quotes stitched together. It exists to test and demo the pipeline without keys.
- **Event log is in memory:** if the server restarts, past events are gone. The run's state survives in the checkpointer and can be resumed.
- **Single process:** the run manager and rate limiter live in memory. More instances would need a shared queue and store (for example Redis), and real multi-user auth would replace the shared access code.
- **Parser heuristics:** the parser finds Item headings with a regex, merges running page headers ("Item 1A" at the top of every page, as in Microsoft's 10-K), and keeps the longest body per item to skip the table of contents. Intel's 10-K has no Item headings (it is organised by topic), so a title-based fallback is used for it. That fallback maps the main sections, but it mislabels some content (Intel's glossary of key terms lands under Item 3).
- **Verification misreads table semantics:** see u1 above. A number can appear in the cited table yet mean something else.
- **No-information phrasing:** a fixed regex recognises sentences that only say information is missing. Phrasings it does not know ("does not mention") are flagged as uncited claims.

## Credits

- The overall graph shape (plan → parallel research → write) was inspired by [langchain-ai/open_deep_research](https://github.com/langchain-ai/open_deep_research). This project's code, retrieval stack, citation verification and UI were written independently.
- Data: [SEC EDGAR](https://www.sec.gov/edgar) public filings. Not investment advice.
