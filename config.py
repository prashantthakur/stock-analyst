"""Project settings.

Values are read from the .env file in the project root (copy the keys from
.env and change them there). A missing key falls back to the default below,
so the project still runs without a .env file.
"""

import os
from pathlib import Path

# Trust the Windows certificate store, so HTTPS works behind a proxy that re-signs traffic.
# Must run before any network library is used. Certificate checks stay on.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _path(name: str, default: Path) -> Path:
    """Relative paths in .env are resolved from the project root."""
    value = os.getenv(name)
    if value is None:
        return default
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


# --- LLM (Ollama) -----------------------------------------------------------
LLAMA_MODEL = _str("LLAMA_MODEL", "llama3.1:8b")
MAX_TOOL_ROUNDS = _int("MAX_TOOL_ROUNDS", 10)

# --- screener.in ------------------------------------------------------------
SCREENER_BASE_URL = _str("SCREENER_BASE_URL", "https://www.screener.in/company/{symbol}/")
SCREENER_USER_AGENT = _str(
    "SCREENER_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
)
SCREENER_ACCEPT_LANGUAGE = _str("SCREENER_ACCEPT_LANGUAGE", "en-US,en;q=0.9")
SCREENER_RETRY_SLEEP_SECONDS = _float("SCREENER_RETRY_SLEEP_SECONDS", 1.0)

# --- Google News ------------------------------------------------------------
GOOGLE_NEWS_RSS_URL = _str("GOOGLE_NEWS_RSS_URL", "https://news.google.com/rss/search")
GOOGLE_NEWS_LANGUAGE = _str("GOOGLE_NEWS_LANGUAGE", "en-IN")
GOOGLE_NEWS_REGION = _str("GOOGLE_NEWS_REGION", "IN")
GOOGLE_NEWS_CEID = _str("GOOGLE_NEWS_CEID", "IN:en")
NEWS_USER_AGENT = _str(
    "NEWS_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
)
NEWS_MAX_ITEMS = _int("NEWS_MAX_ITEMS", 10)
FINBERT_MODEL = _str("FINBERT_MODEL", "ProsusAI/finbert")  # Hugging Face model or local folder
SENTIMENT_BACKEND = _str("SENTIMENT_BACKEND", "ollama")     # "ollama" (local LLM) or "finbert"

# --- Web search (DuckDuckGo via ddgs; used by the LLM when Google News is not enough)
SEARCH_MAX_CALLS = _int("SEARCH_MAX_CALLS", 10)        # hard cap on searches per agent run
SEARCH_RESULTS_PER_CALL = _int("SEARCH_RESULTS_PER_CALL", 5)

# --- HTTP -------------------------------------------------------------------
REQUEST_TIMEOUT_SECONDS = _int("REQUEST_TIMEOUT_SECONDS", 15)

# --- yfinance ---------------------------------------------------------------
YFINANCE_DEFAULT_TICKER = _str("YFINANCE_DEFAULT_TICKER", "AAPL")
PEER_COUNT = _int("PEER_COUNT", 10)

# --- Analysis ---------------------------------------------------------------
MAX_YEARS = _int("MAX_YEARS", 5)
MIN_HOLDING_CHANGE_PTS = _float("MIN_HOLDING_CHANGE_PTS", 0.01)

# --- DCF valuation (estimates; tune in .env) --------------------------------
DCF_BASE_YEARS = _int("DCF_BASE_YEARS", 5)              # years of free cash flow averaged for the base
DCF_PROJECTION_YEARS = _int("DCF_PROJECTION_YEARS", 5)  # explicit forecast years
DCF_GROWTH_RATE_PCT = _float("DCF_GROWTH_RATE_PCT", 10.0)       # FCF growth per year in the forecast
DCF_TERMINAL_GROWTH_PCT = _float("DCF_TERMINAL_GROWTH_PCT", 5.0)  # growth after the forecast
DCF_DISCOUNT_RATE_PCT = _float("DCF_DISCOUNT_RATE_PCT", 12.0)     # required return (WACC proxy)

# --- Files ------------------------------------------------------------------
CACHE_DIR = _path("CACHE_DIR", PROJECT_ROOT / "cache")
REPORT_DIR = _path("REPORT_DIR", PROJECT_ROOT.parent / "report")
HEALTH_MAP_FILENAME = _str("HEALTH_MAP_FILENAME", "health_map.json")
RISK_MAP_FILENAME = _str("RISK_MAP_FILENAME", "risk_map.json")
VALUATION_MAP_FILENAME = _str("VALUATION_MAP_FILENAME", "valuation_map.json")
