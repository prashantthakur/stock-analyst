import re
from typing import Optional

import pandas as pd
from langchain_core.tools import tool

from schema.risk_data import risk_data, ShareholdingPattern
from config import MIN_HOLDING_CHANGE_PTS
from tools.financial_tools import (
    get_company_data,
    _find_row,
    _strip_row_labels,
    _to_balance_sheet,
    _to_cash_flow,
    _to_income_statements,
    _to_key_ratios,
)
from tools.call_log import logged

SHAREHOLDING_ROWS = {
    "promoters_pct": ("Promoters",),
    "fiis_pct": ("FIIs",),
    "diis_pct": ("DIIs",),
    "public_pct": ("Public",),
    "num_shareholders": ("No. of Shareholders",),
}


def _to_shareholding(shareholding: pd.DataFrame) -> list[ShareholdingPattern]:
    """Turn the shareholding table into one ShareholdingPattern per quarter, newest first.
    The table is shown oldest to newest, so the columns are reversed."""
    shareholding = _strip_row_labels(shareholding)
    rows = {field: _find_row(shareholding, *labels) for field, labels in SHAREHOLDING_ROWS.items()}

    def value(row, col):
        return None if row is None or pd.isna(row[col]) else float(row[col])

    patterns = []
    for col in shareholding.columns:
        if not re.search(r"\d{4}", str(col)):
            continue
        count = value(rows["num_shareholders"], col)
        patterns.append(ShareholdingPattern(
            period=str(col),
            promoters_pct=value(rows["promoters_pct"], col),
            fiis_pct=value(rows["fiis_pct"], col),
            diis_pct=value(rows["diis_pct"], col),
            public_pct=value(rows["public_pct"], col),
            num_shareholders=int(count) if count is not None else None,
        ))
    return list(reversed(patterns))


@tool
@logged
def get_shareholding_pattern(symbol: str) -> list[ShareholdingPattern]:
    """
    For a given stock/script fetch the quarterly shareholding pattern: promoter, FII, DII and
    public holding in percent, plus the number of shareholders, newest quarter first.
    """
    print(f"Fetching shareholding pattern for symbol {symbol}")
    return _to_shareholding(get_company_data(symbol)["shareholding"])

# MIN_HOLDING_CHANGE_PTS comes from config (.env): any real move is flagged; it only ignores rounding noise.


def _shareholding_risks(patterns: list[ShareholdingPattern]) -> list[str]:
    """Flag a change in promoter, FII or DII holding between the latest two quarters.
    Both increases and decreases are flagged, since either move matters to the holder."""
    if len(patterns) < 2:
        return []
    latest, previous = patterns[0], patterns[1]
    risks = []
    for field, label in (("promoters_pct", "Promoter"), ("fiis_pct", "FII"), ("diis_pct", "DII")):
        now, before = getattr(latest, field), getattr(previous, field)
        if now is None or before is None:
            continue
        change = now - before
        if abs(change) < MIN_HOLDING_CHANGE_PTS:
            continue
        direction = "increasing" if change > 0 else "decreasing"
        risks.append(
            f"{label} holding {direction}: {before:.2f}% in {previous.period} "
            f"to {now:.2f}% in {latest.period}"
        )
    return risks


def _safe_div(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _compute_risk_data(sections: dict) -> risk_data:
    """Compute the risk ratios from the parsed screener sections.
    Uses the latest year that has complete data. Ratios with no source data stay None."""
    balance = _to_balance_sheet(sections["balance_sheet"])
    cash_flow = _to_cash_flow(sections["cash_flow"])
    income = _to_income_statements(sections["profit_loss"])
    key = _to_key_ratios(sections["ratios"])

    latest_bs = balance[0] if balance else None
    latest_cf = cash_flow[0] if cash_flow else None

    debt_to_equity = None
    if latest_bs:
        debt_to_equity = _safe_div(latest_bs.borrowings, latest_bs.equity_capital + latest_bs.reserves)

    pbt_change = None
    if len(income) >= 2 and income[0].profit_before_tax is not None and income[1].profit_before_tax:
        pbt_change = (income[0].profit_before_tax - income[1].profit_before_tax) / abs(income[1].profit_before_tax) * 100

    position = None
    if (key.current_price is not None and key.high_52w is not None
            and key.low_52w is not None and key.high_52w > key.low_52w):
        position = (key.current_price - key.low_52w) / (key.high_52w - key.low_52w) * 100

    holding = _to_shareholding(sections["shareholding"]) if "shareholding" in sections else []

    return risk_data(
        shareholding_pattern=holding,
        key_risks=_shareholding_risks(holding),
        debt_to_equity=debt_to_equity,
        cfo_to_ebitda_pct=latest_cf.cfo_to_ebitda_pct if latest_cf else None,
        free_cash_flow=latest_cf.free_cash_flow if latest_cf else None,
        roe_pct=key.roe_pct,
        roce_pct=key.roce_pct,
        profit_before_tax_change_pct=pbt_change,
        stock_pe=key.stock_pe,
        price_to_book=_safe_div(key.current_price, key.book_value),
        position_in_52w_range_pct=position,
        dividend_yield_pct=key.dividend_yield_pct,
    )


@tool
@logged
def get_risk_data(symbol: str) -> risk_data:
    """
    For a given stock/script compute the risk ratios: debt-to-equity, cash flow quality
    (CFO/EBITDA, free cash flow), ROE/ROCE, profit before tax trend, P/E, price-to-book,
    position in the 52-week range and dividend yield.
    """
    print(f"Computing risk data for symbol {symbol}")
    return _compute_risk_data(get_company_data(symbol))

