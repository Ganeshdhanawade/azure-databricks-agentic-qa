"""Environment-driven configuration. Picks local vs. Databricks backends via PP_ENV."""


from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CHROMA_DIR = DATA_DIR / "chroma"

DEFAULT_TICKERS = [
    "AAPL", "MSFT", "JPM", "GOOGL", "AMZN",
    "META", "NVDA", "TSLA", "JNJ", "V",
    "WMT", "CVX", "PG", "HD", "BAC",
    "KO", "PEP", "CSCO", "INTC", "DIS",
]

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# OpenRouter configuration (preserved)
OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Unity Catalog / Vector Search — schema "filing" (singular), matching the actual
# workspace catalog and resources/ai_gateway.yml's `parent` (schemas/${var.catalog}.filing).
UC_CATALOG = "topdatabrikecatelog"
UC_SCHEMA = "filing"
UC_CHUNKS_TABLE = f"{UC_CATALOG}.{UC_SCHEMA}.chunks"
VECTOR_SEARCH_ENDPOINT = "aiendpoint"
VECTOR_SEARCH_INDEX = f"{UC_CATALOG}.{UC_SCHEMA}.topsecratindex"

# Databricks AI Gateway — model_service_id from resources/ai_gateway.yml
# (qwen_local_model -> "qwen-local-model"), same schema as above.
AI_GATEWAY_MODEL_SERVICE = f"{UC_CATALOG}.{UC_SCHEMA}.qwen-local-model"


@dataclass(frozen=True)
class Settings:
    env: str
    openrouter_api_key: str | None
    sec_user_agent: str
    databricks_host: str | None
    databricks_token: str | None

    # Ollama configuration
    ollama_base_url: str | None
    ollama_username: str | None
    ollama_password: str | None
    ollama_model: str

    @property
    def is_local(self) -> bool:
        return self.env.lower() == "local"


def get_settings() -> Settings:
    return Settings(
        env=os.environ.get("PP_ENV", "local"),
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY") or None,
        sec_user_agent=os.environ.get(
            "SEC_EDGAR_USER_AGENT",
            "PolicyPilot research prototype (no contact set)",
        ),
        databricks_host=os.environ.get("DATABRICKS_HOST") or None,
        databricks_token=os.environ.get("DATABRICKS_TOKEN") or None,

        # Ollama environment variables
        ollama_base_url=os.environ.get("OLLAMA_BASE_URL") or None,
        ollama_username=os.environ.get("OLLAMA_USERNAME") or None,
        ollama_password=os.environ.get("OLLAMA_PASSWORD") or None,
        ollama_model=os.environ.get(
            "OLLAMA_MODEL", "gpt-oss:20b"
        ),
    )


# """Environment-driven configuration. Picks local vs. Databricks backends via PP_ENV."""

# from __future__ import annotations

# import os
# from dataclasses import dataclass
# from pathlib import Path

# from dotenv import load_dotenv

# load_dotenv()

# REPO_ROOT = Path(__file__).resolve().parents[2]
# DATA_DIR = REPO_ROOT / "data"
# RAW_DIR = DATA_DIR / "raw"
# CHROMA_DIR = DATA_DIR / "chroma"

# # A diversified set of large, well-known filers across sectors — enough real filings
# # (one 10-K each) to build and test retrieval at meaningful scale without pulling the
# # whole EDGAR corpus or adding new metadata dimensions (fiscal years, filing types).
# DEFAULT_TICKERS = [
#     "AAPL", "MSFT", "JPM", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JNJ", "V",
#     "WMT", "CVX", "PG", "HD", "BAC", "KO", "PEP", "CSCO", "INTC", "DIS",
# ]

# EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# GROQ_MODEL = "openai/gpt-oss-20b"

# # Unity Catalog / Vector Search resource names — must match whatever's actually
# # provisioned in the workspace (see README "Next steps").
# UC_CATALOG = "topdatabrikecatelog"
# UC_SCHEMA = "filings"
# UC_CHUNKS_TABLE = f"{UC_CATALOG}.{UC_SCHEMA}.chunks"
# VECTOR_SEARCH_ENDPOINT = "aiendpoint"
# VECTOR_SEARCH_INDEX = f"{UC_CATALOG}.{UC_SCHEMA}.topsecretindex"

# # Unity Gateway model service routing to Groq (resources/ai_gateway.yml) — the deployed LLM
# # path, with guardrails/rate limits Groq itself doesn't provide. A UC object, so it's
# # addressed by its three-part name.
# AI_GATEWAY_MODEL_SERVICE = f"{UC_CATALOG}.{UC_SCHEMA}.gpt-oss"


# @dataclass(frozen=True)
# class Settings:
#     env: str
#     groq_api_key: str | None
#     sec_user_agent: str
#     databricks_host: str | None
#     databricks_token: str | None

#     @property
#     def is_local(self) -> bool:
#         return self.env == "local"


# def get_settings() -> Settings:
#     return Settings(
#         env=os.environ.get("PP_ENV", "local"),
#         groq_api_key=os.environ.get("GROQ_API_KEY") or None,
#         sec_user_agent=os.environ.get(
#             "SEC_EDGAR_USER_AGENT", "PolicyPilot research prototype (no contact set)"
#         ),
#         databricks_host=os.environ.get("DATABRICKS_HOST") or None,
#         databricks_token=os.environ.get("DATABRICKS_TOKEN") or None,
#     )
