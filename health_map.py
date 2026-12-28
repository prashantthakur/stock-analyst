"""Build a map of stock symbol -> FinancialHealth report.

Each stock is analysed with the existing financial data agent
(``agents.financial_data_agent.run_llm_with_tools``), and the result is
validated into a ``FinancialHealth`` model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from schema.Financial_Health import FinancialHealth
from agents.financial_data_agent import run_llm_with_tools
from config import HEALTH_MAP_FILENAME

HealthMap = dict[str, FinancialHealth]


def build_health_map(stocks: Iterable[str]) -> HealthMap:
    """Analyse each stock and return {symbol: FinancialHealth}.

    A stock whose analysis fails is reported and left out of the map, so one
    bad symbol does not stop the rest.
    """
    health_map: HealthMap = {}
    for symbol in stocks:
        try:
            raw = run_llm_with_tools(f"what do you think about {symbol}", stock=symbol)
            health_map[symbol] = FinancialHealth.model_validate(raw)
        except Exception as exc:  # network, LLM output, or schema validation errors
            print(f"[skip] {symbol}: {exc}")
    return health_map


def verdict_map(health_map: HealthMap) -> dict[str, str]:
    """Convenience view: {symbol: 'strong' | 'moderate' | 'weak' | 'unknown'}."""
    return {s: h.financial_health_verdict for s, h in health_map.items()}


def save_health_map(health_map: HealthMap, path: str | Path) -> None:
    """Write the map to a JSON file, one FinancialHealth object per symbol."""
    payload = {s: h.model_dump() for s, h in health_map.items()}
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_health_map(path: str | Path) -> HealthMap:
    """Read a map written by save_health_map back into FinancialHealth models."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {s: FinancialHealth.model_validate(h) for s, h in data.items()}


if __name__ == "__main__":
    hm = build_health_map(["galaprec"])
    print(verdict_map(hm))
    save_health_map(hm, HEALTH_MAP_FILENAME)
