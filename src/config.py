"""Central configuration and Windows-safe paths loaded from .env."""

from pathlib import Path
import os
from dotenv import load_dotenv

# Automatically find the project root folder (parent of src/)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
DB_PATH = DATA_DIR / "orders.db"
CHROMA_DIR = DATA_DIR / "chroma_db"
LOGS_DIR = BASE_DIR / "logs"
TRACE_LOG_PATH = LOGS_DIR / "agent_trace.jsonl"

# Make sure runtime folders exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Load values from .env file in the project root
load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str, default: bool = False) -> bool:
    """Convert .env text like 'true' or 'false' into a real Python bool."""
    if value is None:
        return default
    return value.strip().lower() in {"true", "1", "yes"}


LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
USE_MOCK_LLM: bool = _parse_bool(os.getenv("USE_MOCK_LLM"), default=True)

REFUND_APPROVAL_THRESHOLD: float = float(
    os.getenv("REFUND_APPROVAL_THRESHOLD", "100.0")
)
MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "2"))


def validate_llm_config() -> None:
    """Fail fast with a clear message if live LLM mode is enabled without a key."""
    if USE_MOCK_LLM:
        return
    if LLM_PROVIDER == "gemini" and (
        not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here"
    ):
        raise ValueError(
            "GEMINI_API_KEY is missing in .env. Either add a real Gemini API key "
            "or set USE_MOCK_LLM=true for deterministic offline testing."
        )