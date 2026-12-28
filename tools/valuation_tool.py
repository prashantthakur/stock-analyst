"""DCF intrinsic value for a stock, and how far the current price is above it.

Method
------
1. Base free cash flow (FCF) = average of the last DCF_BASE_YEARS years of FCF
   from the screener cash-flow table (values in ₹ crore).
2. Forecast FCF for DCF_PROJECTION_YEARS years, growing at DCF_GROWTH_RATE_PCT.
3. Terminal value after the forecast = FCF_N * (1 + g_T) / (r - g_T), where g_T is
   DCF_TERMINAL_GROWTH_PCT and r is DCF_DISCOUNT_RATE_PCT.
4. Discount forecast FCF and the terminal value at r, and sum them: enterprise
   value in ₹ crore (this is treated as equity value, since net debt is not
   subtracted; see the notes on the result).
5. Divide by shares outstanding (market cap / price) to get value per share.
6. premium_pct = (current price - intrinsic value) / intrinsic value * 100.
"""

from typing import Optional

import pandas as pd
from langchain_core.tools import tool

from config import (
    DCF_BASE_YEARS,
    DCF_DISCOUNT_RATE_PCT,
    DCF_GROWTH_RATE_PCT,
    DCF_PROJECTION_YEARS,
    DCF_TERMINAL_GROWTH_PCT,
    PEER_COUNT,
    REPORT_DIR,
)
from schema.valuation import PeerMetrics, ValuationResult
from tools.financial_tools import (
    _find_row,
    _strip_row_labels,
    _to_balance_sheet,
    _to_cash_flow,
    _to_key_ratios,
    clean_symbol,
    get_company_data,
)
from tools.call_log import logged

CRORE = 1e7  # 1 crore = 10 million


def project_fcf(base_fcf: float, growth_pct: float, years: int) -> list[float]:
    """Forecast FCF for each of the next `years` years, growing at growth_pct."""
    g = growth_pct / 100
    return [base_fcf * (1 + g) ** t for t in range(1, years + 1)]


def dcf_value(
    base_fcf: float,
    growth_pct: float,
    terminal_growth_pct: float,
    discount_pct: float,
    years: int,
) -> Optional[float]:
    """Present value (₹ crore) of the forecast FCF plus the terminal value.
    Returns None when the discount rate does not exceed the terminal growth rate,
    because the terminal value formula would not be meaningful."""
    r = discount_pct / 100
    gt = terminal_growth_pct / 100
    if r <= gt:
        return None
    flows = project_fcf(base_fcf, growth_pct, years)
    pv_flows = sum(cf / (1 + r) ** t for t, cf in enumerate(flows, start=1))
    terminal = flows[-1] * (1 + gt) / (r - gt)
    pv_terminal = terminal / (1 + r) ** years
    return pv_flows + pv_terminal


def premium_over_intrinsic(price: float, intrinsic_per_share: float) -> Optional[float]:
    """How far the price is above intrinsic value, in percent. None if intrinsic is not positive."""
    if intrinsic_per_share is None or intrinsic_per_share <= 0:
        return None
    return (price - intrinsic_per_share) / intrinsic_per_share * 100


def peer_average_pe(peers: Optional[pd.DataFrame], price: Optional[float] = None,
                    stock_pe: Optional[float] = None) -> tuple[Optional[float], int]:
    """Average P/E of the peers in screener's peer table, and how many were used.
    The company itself is listed somewhere in the table (not necessarily first), so its row is
    found by matching CMP and P/E to the stock's price and P/E. A 'Median' row is skipped."""
    if peers is None or peers.empty:
        return None, 0
    pe_cols = [c for c in peers.columns if "p/e" in str(c).lower()]
    if not pe_cols:
        return None, 0
    cmp_cols = [c for c in peers.columns if "cmp" in str(c).lower() or "current price" in str(c).lower()]

    def _is_company(row) -> bool:
        if price is None or stock_pe is None or not cmp_cols:
            return False
        cmp_val, pe_val = row[cmp_cols[0]], row[pe_cols[0]]
        return (pd.notna(cmp_val) and pd.notna(pe_val)
                and abs(float(cmp_val) - price) < 0.5 and abs(float(pe_val) - stock_pe) < 0.05)

    values = [
        float(row[pe_cols[0]]) for name, row in peers.iterrows()
        if str(name).strip().lower() != "median"
        and pd.notna(row[pe_cols[0]]) and not _is_company(row)
    ]
    if not values:
        return None, 0
    return sum(values) / len(values), len(values)


def premium_over_peer_pe(stock_pe: Optional[float], peer_pe: Optional[float]) -> Optional[float]:
    """How much the stock's P/E is above the peer average, in percent. None if either is missing."""
    if stock_pe is None or peer_pe is None or peer_pe <= 0:
        return None
    return (stock_pe - peer_pe) / peer_pe * 100


PEG_GROWTH_YEARS = 5  # net profit CAGR window used for PEG


def _net_profit_growth_pct(profit_loss: pd.DataFrame) -> Optional[float]:
    """Net profit CAGR in percent over the last PEG_GROWTH_YEARS years. None if not computable."""
    row = _find_row(_strip_row_labels(profit_loss), "Net Profit")
    if row is None:
        return None
    values = row.dropna().tolist()[-(PEG_GROWTH_YEARS + 1):]  # oldest to newest
    if len(values) < 2 or values[0] <= 0 or values[-1] <= 0:
        return None
    years = len(values) - 1
    return ((values[-1] / values[0]) ** (1 / years) - 1) * 100


def _company_metrics(sections: dict, symbol: str, name: str, is_company: bool) -> PeerMetrics:
    """Market cap, P/E, PEG, ROA, ROE and ROCE for one company, from its parsed screener sections."""
    key = _to_key_ratios(sections.get("ratios", {}))
    profit_loss = sections.get("profit_loss", pd.DataFrame())

    roa = None
    net_profit_row = _find_row(_strip_row_labels(profit_loss), "Net Profit")
    balance = _to_balance_sheet(sections.get("balance_sheet", pd.DataFrame()), max_years=1)
    if net_profit_row is not None and net_profit_row.dropna().size and balance:
        net_profit = float(net_profit_row.dropna().iloc[-1])
        if balance[0].total_assets:
            roa = net_profit / balance[0].total_assets * 100

    growth = _net_profit_growth_pct(profit_loss)
    peg = key.stock_pe / growth if (key.stock_pe is not None and growth and growth > 0) else None

    return PeerMetrics(
        symbol=symbol,
        name=name,
        is_company=is_company,
        market_cap=key.market_cap,
        pe=key.stock_pe,
        peg=peg,
        roa_pct=roa,
        roe_pct=key.roe_pct,
        roce_pct=key.roce_pct,
    )


def build_peers(stock: str, sections: dict, n: int = PEER_COUNT) -> list[PeerMetrics]:
    """The stock itself first, then up to n peers from screener's peer table with their metrics.
    A peer whose page cannot be fetched is listed with empty metrics."""
    stock_sym = clean_symbol(stock)
    links = sections.get("peer_links", [])
    own_name = next((name for name, sym in links if sym == stock_sym), stock_sym)
    peers = [_company_metrics(sections, stock_sym, own_name, True)]

    count = 0
    for name, sym in links:
        if sym == stock_sym:
            continue
        if count >= n:
            break
        count += 1
        try:
            data = get_company_data(sym)
        except Exception as exc:  # network or page error for this one peer
            print(f"Could not fetch peer {sym}: {exc}")
            peers.append(PeerMetrics(symbol=sym, name=name))
            continue
        peers.append(_company_metrics(data, sym, name, False))
    return peers


def _compute_valuation(sections: dict, symbol: str | None = None) -> ValuationResult:
    notes: list[str] = []
    cash_flow = _to_cash_flow(sections["cash_flow"], max_years=max(DCF_BASE_YEARS, 1))
    key = _to_key_ratios(sections["ratios"])

    peer_pe, peer_count = peer_average_pe(sections.get("peers"), key.current_price, key.stock_pe)
    if peer_pe is None:
        notes.append("No peer P/E data; peer comparison is not available.")
    peer_premium = premium_over_peer_pe(key.stock_pe, peer_pe)

    fcf_values = [p.free_cash_flow for p in cash_flow[:DCF_BASE_YEARS]]
    base_fcf_crore = sum(fcf_values) / len(fcf_values) if fcf_values else None
    if base_fcf_crore is None:
        notes.append("No free cash flow data; DCF cannot be computed.")
    elif base_fcf_crore <= 0:
        notes.append(f"Average free cash flow over {len(fcf_values)} years is negative; "
                     "the DCF value is not meaningful for a cash-burning business.")

    shares = None
    if key.market_cap and key.current_price:
        shares = key.market_cap * CRORE / key.current_price
    else:
        notes.append("Market cap or price missing; cannot derive shares outstanding.")

    intrinsic_per_share = None
    if base_fcf_crore is not None and shares:
        equity_crore = dcf_value(
            base_fcf_crore, DCF_GROWTH_RATE_PCT, DCF_TERMINAL_GROWTH_PCT,
            DCF_DISCOUNT_RATE_PCT, DCF_PROJECTION_YEARS,
        )
        if equity_crore is None:
            notes.append("Discount rate must be above terminal growth rate.")
        else:
            intrinsic_per_share = equity_crore * CRORE / shares

    if key.current_price is None:
        notes.append("Current price missing; premium cannot be computed.")
    premium = (premium_over_intrinsic(key.current_price, intrinsic_per_share)
               if key.current_price is not None else None)
    if intrinsic_per_share is not None and intrinsic_per_share <= 0:
        notes.append("Intrinsic value is not positive; premium is not defined.")

    notes.append("Net debt is not subtracted from the DCF value.")

    return ValuationResult(
        current_price=key.current_price,
        intrinsic_value_per_share=intrinsic_per_share,
        premium_pct=premium,
        stock_pe=key.stock_pe,
        peer_average_pe=peer_pe,
        peer_count=peer_count,
        premium_over_peer_pe_pct=peer_premium,
        base_fcf_crore=base_fcf_crore,
        shares_outstanding=shares,
        growth_rate_pct=DCF_GROWTH_RATE_PCT,
        terminal_growth_pct=DCF_TERMINAL_GROWTH_PCT,
        discount_rate_pct=DCF_DISCOUNT_RATE_PCT,
        projection_years=DCF_PROJECTION_YEARS,
        peers=build_peers(symbol, sections) if symbol else [],
        notes=notes,
    )


@tool
@logged
def get_valuation(symbol: str) -> ValuationResult:
    """
    For a given stock/script compute the DCF intrinsic value per share from free cash flow,
    and how much the current price is above (positive) or below (negative) that value.
    """
    print(f"Computing DCF valuation for symbol {symbol}")
    return _compute_valuation(get_company_data(symbol), symbol)


@tool
@logged
def fetch_income_statement_peers(stock: str):
    """
    For a given stock/script write the profit-loss table and the list of industry peers
    to the report folder (CSV and Excel).
    """
    data = get_company_data(stock)
    for k, v in data["ratios"].items():
        print(f"  {k}: {v}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data["profit_loss"].to_csv(REPORT_DIR / f"{stock}.csv")

    peers = build_peers(stock, data)
    table = pd.DataFrame([p.model_dump() for p in peers]).rename(columns={
        "symbol": "Symbol", "name": "Company", "is_company": "Is Stock Valued",
        "market_cap": "Market Cap (Rs Cr)", "pe": "P/E", "peg": "PEG",
        "roa_pct": "ROA %", "roe_pct": "ROE %", "roce_pct": "ROCE %",
    })
    table.to_excel(REPORT_DIR / f"{stock}_peers.xlsx", index=False)
    return peers
