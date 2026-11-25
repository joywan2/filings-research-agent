"""Application settings, read from environment variables (and an optional .env file).

Everything that differs between laptop, CI and production lives here so the rest of the
code never reads os.environ directly.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR.parent / ".env", BACKEND_DIR / ".env"),
        extra="ignore",
    )

    # "offline": fake LLM + in-memory index over the FICTIONAL fixture filings. No keys.
    # "live":    OpenAI + the SQLite index built from real 10-Ks.
    app_mode: Literal["offline", "live"] = "offline"

    # --- models -------------------------------------------------------------------
    openai_api_key: str | None = None
    small_model: str = "gpt-4.1-mini"  # research extraction, verify
    large_model: str = "gpt-4.1"  # plan, write, revise
    # Optional per-node override, e.g. NODE_MODELS='{"verify": "gpt-4.1"}'
    node_models: dict[str, str] = Field(default_factory=dict)
    embedding_model: str = "text-embedding-3-small"
    # text-embedding-3 models can return shortened vectors. 512 dims keeps the index for
    # 10 filings small enough to commit (~2 KB per chunk instead of ~6 KB at 1536).
    embedding_dimensions: int = 512
    # USD per 1M tokens as "input:output". Check the provider's current price list.
    model_prices: dict[str, str] = Field(
        default_factory=lambda: {
            "gpt-4.1-mini": "0.40:1.60",
            "gpt-4.1": "2.00:8.00",
            "text-embedding-3-small": "0.02:0",
        }
    )

    # --- data ---------------------------------------------------------------------
    sec_user_agent: str | None = None  # "Your Name your.email@example.com" — SEC requires it
    data_dir: Path = BACKEND_DIR / "data"
    index_path: Path = BACKEND_DIR / "data" / "index.sqlite"
    checkpoint_path: Path = BACKEND_DIR / "data" / "checkpoints.sqlite"
    # Default corpus: 5 companies x 2 fiscal years.
    corpus_tickers: list[str] = ["NVDA", "AMD", "INTC", "MSFT", "AAPL"]
    corpus_years: int = 2

    # --- agent limits -------------------------------------------------------------
    max_sub_questions: int = 6
    max_research_rounds: int = 3
    max_revise_loops: int = 2
    max_cost_usd: float = 0.50  # per run

    # --- API ----------------------------------------------------------------------
    cors_origins: list[str] = ["http://localhost:3001"]
    access_code: str | None = None  # if set, POST /api/research needs this code
    rate_limit_per_hour: int = 0  # research runs per IP per hour; 0 = disabled

    def price_per_token(self, model: str) -> tuple[float, float]:
        raw = self.model_prices.get(model)
        if not raw:
            return (0.0, 0.0)
        inp, out = raw.split(":")
        return (float(inp) / 1_000_000, float(out) / 1_000_000)


@lru_cache
def get_settings() -> Settings:
    return Settings()
