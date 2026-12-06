"""Application settings, read from environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent

# Put .env values into the process environment too: the Gemini and Anthropic SDKs read their API
# keys from os.environ, not from our Settings object. Real environment variables take precedence.
load_dotenv(ROOT_DIR / ".env", override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    # "gemini" (free tier available), "claude" (Anthropic API), or "fake": a rule-based stand-in
    # that needs no key (used by the tests, and handy for trying the UI offline).
    llm_provider: str = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    claude_model: str = "claude-opus-5-5"

    # "fastembed" runs a small local embedding model (downloaded on first use);
    # "hash" is a dependency-free fallback used by the tests.
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    data_dir: Path = ROOT_DIR / "data"
    policies_dir: Path = ROOT_DIR / "data" / "policies"
    db_path: Path = ROOT_DIR / "data" / "app.db"
    index_path: Path = ROOT_DIR / "data" / "index"
    checkpoint_db_path: Path = ROOT_DIR / "data" / "checkpoints.db"

    retrieval_top_k: int = 4
    # Below this fused score the retrieval agent reports "no relevant policy found".
    retrieval_min_score: float = 0.0
    reviewer_max_retries: int = 1

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
