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

    # --- runtime mode -------------------------------------------------------------
    # "offline": fake LLM + in-memory index built from the fictional test fixtures.
    #            Needs no keys, no database. Used for demos without credentials and CI.
    # "live":    OpenAI + Postgres/pgvector.
    app_mode: Literal["offline", "live"] = "offline"

    # --- LLM provider -------------------------------------------------------------
    llm_provider: Literal["openai"] = "openai"
    openai_api_key: str | None = None
    # Small model: cheap, used for clarify / research extraction / verify.
    small_model: str = "gpt-4.1-mini"
    # Large model: used where quality matters most (plan / write / revise).
    large_model: str = "gpt-4.1"
    # Optional per-node override, e.g. NODE_MODELS='{"verify": "gpt-4.1"}'
    node_models: dict[str, str] = Field(default_factory=dict)
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    # USD per 1M tokens as "input:output". Check your provider's current price list.
    model_prices: dict[str, str] = Field(
        default_factory=lambda: {
            "gpt-4.1-mini": "0.40:1.60",
            "gpt-4.1": "2.00:8.00",
            "text-embedding-3-small": "0.02:0",
        }
    )

    # --- data / retrieval ---------------------------------------------------------
    database_url: str | None = None  # postgresql://user:pass@localhost:5433/filings
    sec_user_agent: str | None = None  # "Your Name your.email@example.com" — required by SEC
    data_dir: Path = BACKEND_DIR / "data"
    reranker: Literal["none", "bge", "cohere"] = "none"
    bge_reranker_model: str = "BAAI/bge-reranker-base"
    cohere_api_key: str | None = None
    tavily_api_key: str | None = None  # web search is enabled only if this is set

    # --- agent limits -------------------------------------------------------------
    max_sub_questions: int = 6
    max_research_rounds: int = 3
    max_revise_loops: int = 2
    max_cost_usd: float = 0.50  # per run; checked before every expensive step

    # --- API / deployment ---------------------------------------------------------
    cors_origins: list[str] = ["http://localhost:3001"]
    demo_access_code: str | None = None  # if set, the API requires login with this code
    secret_key: str = "dev-only-change-me"
    rate_limit_per_hour: int = 20  # research runs per client per hour
    use_postgres_checkpointer: bool = False  # live mode: persist graph state in Postgres

    # --- tracing (optional) -------------------------------------------------------
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str | None = None

    def price_per_token(self, model: str) -> tuple[float, float]:
        raw = self.model_prices.get(model)
        if not raw:
            return (0.0, 0.0)
        inp, out = raw.split(":")
        return (float(inp) / 1_000_000, float(out) / 1_000_000)


@lru_cache
def get_settings() -> Settings:
    return Settings()
