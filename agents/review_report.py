"""Builds the stock review as data-only Markdown (tables and bullets) from the agent results.

Verdicts are computed here from the numbers, not written by a language model.
"""
from typing import Optional

from langsmith import traceable

from config import MIN_HOLDING_CHANGE_PTS


def _num(v, nd: int = 1, suffix: str = "") -> str:
    return "n/a" if v is None else f"{v:,.{nd}f}{suffix}"


def _pct_change(now: Optional[float], before: Optional[float]) -> Optional[float]:
    if now is None or before is None or before == 0:
        return None
    return (now - before) / abs(before) * 100


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


# ---------- verdicts ----------

def valuation_verdict(premium_pct: Optional[float]) -> str:
    """Current price against DCF value: above +30% significantly overvalued, and so on."""
    if premium_pct is None:
        return "NOT AVAILABLE"
    if premium_pct > 30:
        return "SIGNIFICANTLY OVERVALUED"
    if premium_pct > 10:
        return "OVERVALUED"
    if premium_pct >= -10:
        return "FAIRLY VALUED"
    if premium_pct >= -30:
        return "UNDERVALUED"
    return "SIGNIFICANTLY UNDERVALUED"


def risk_flags(risk: dict) -> list[str]:
    """Each risk condition that is true, as a sentence."""
    flags = []
    de = risk.get("debt_to_equity")
    if de is not None and de > 1:
        flags.append(f"Debt to equity {de:.2f} is above 1")
    fcf = risk.get("free_cash_flow")
    if fcf is not None and fcf < 0:
        flags.append(f"Free cash flow is negative ({fcf:,.1f} Rs Cr)")
    cfo = risk.get("cfo_to_ebitda_pct")
    if cfo is not None and cfo < 50:
        flags.append(f"Cash conversion (CFO/EBITDA) is {cfo:.0f}%, below 50%")
    roe = risk.get("roe_pct")
    if roe is not None and roe < 10:
        flags.append(f"ROE is {roe:.1f}%, below 10%")
    flags += risk.get("key_risks", [])
    return flags


def risk_verdict(flags: list[str]) -> str:
    """0 flags LOW, 1 MODERATE, 2 ELEVATED, 3 or more HIGH."""
    n = len(flags)
    return "LOW" if n == 0 else "MODERATE" if n == 1 else "ELEVATED" if n == 2 else "HIGH"


def rating(valuation: str, risk: str) -> str:
    if valuation == "NOT AVAILABLE":
        return "INSUFFICIENT DATA"
    over = valuation in ("OVERVALUED", "SIGNIFICANTLY OVERVALUED")
    under = valuation in ("UNDERVALUED", "SIGNIFICANTLY UNDERVALUED")
    high_risk = risk in ("ELEVATED", "HIGH")
    if over:
        return "STRONG SELL" if high_risk else "SELL"
    if valuation == "FAIRLY VALUED":
        return "HOLD"
    if under:
        if high_risk:
            return "HOLD"
        return "STRONG BUY" if valuation == "SIGNIFICANTLY UNDERVALUED" else "BUY"
    return "INSUFFICIENT DATA"


def sentiment_verdict(news: list[dict]) -> str:
    """Majority of the headline labels."""
    if not news:
        return "NOT AVAILABLE"
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    for item in news:
        counts[item.get("sentiment", "neutral")] = counts.get(item.get("sentiment", "neutral"), 0) + 1
    if counts["positive"] > counts["negative"] and counts["positive"] >= counts["neutral"]:
        return "BULLISH"
    if counts["negative"] > counts["positive"] and counts["negative"] >= counts["neutral"]:
        return "BEARISH"
    return "NEUTRAL"


# ---------- sections ----------

def _financial_section(fin: dict) -> str:
    if "error" in fin:
        return f"- Error: {fin['error']}"
    inc = {r["year"]: r for r in fin.get("income_statement", [])}
    bs = {r["year"]: r for r in fin.get("balance_sheet", [])}
    cf = {r["year"]: r for r in fin.get("cash_flow_statement", [])}
    years = sorted(set(inc) | set(bs) | set(cf))  # oldest first

    rows, prev_rev = [], None
    for y in years:
        rev = inc.get(y, {}).get("revenue")
        change = _pct_change(rev, prev_rev)
        prev_rev = rev if rev is not None else prev_rev
        fcf = cf.get(y, {}).get("free_cash_flow")
        if change is None:
            verdict = "n/a"
        elif change < 0 or (fcf is not None and fcf < 0):
            verdict = "Weak"
        elif change > 0 and (fcf is None or fcf >= 0):
            verdict = "Good"
        else:
            verdict = "Mixed"
        b = bs.get(y, {})
        net_worth = (b["equity_capital"] + b["reserves"]) if b else None
        rows.append([
            str(y),
            _num(rev), _num(change, 1, "%") if change is not None else "n/a",
            _num(inc.get(y, {}).get("profit_before_tax")),
            _num(inc.get(y, {}).get("eps"), 2),
            _num(net_worth), _num(b.get("borrowings") if b else None),
            _num(cf.get(y, {}).get("cash_from_operating")),
            _num(fcf),
            verdict,
        ])
    table = _table(
        ["Year", "Revenue (Rs Cr)", "Revenue change", "PBT (Rs Cr)", "EPS (Rs)", "Net worth (Rs Cr)",
         "Borrowings (Rs Cr)", "Operating cash flow", "Free cash flow", "Verdict"],
        rows,
    ) if rows else "No financial data."

    bullets = [
        f"- Revenue trend: {fin.get('revenue_trend') or 'n/a'}",
        f"- Operating margin: {_num(fin.get('operating_margin_pct'), 1, '%')}",
        f"- ROE: {_num(fin.get('roe_pct'), 1, '%')}, ROCE: {_num(fin.get('roce_pct'), 1, '%')}",
    ]
    return "\n".join(bullets) + "\n\n" + table


def _valuation_section(val: dict, stock: str) -> str:
    if "error" in val:
        return f"- Error: {val['error']}"
    bullets = [
        f"- Current price: {_num(val.get('current_price'), 2, ' Rs')}",
        f"- DCF intrinsic value per share: {_num(val.get('intrinsic_value_per_share'), 2, ' Rs')}",
        f"- Premium over DCF value: {_num(val.get('premium_pct'), 1, '%')}",
        f"- Stock P/E: {_num(val.get('stock_pe'))}",
        f"- Peer average P/E: {_num(val.get('peer_average_pe'))} ({val.get('peer_count', 0)} peers)",
        f"- Premium over peer average P/E: {_num(val.get('premium_over_peer_pe_pct'), 1, '%')}",
    ]
    rows = []
    stock_pe = val.get("stock_pe")
    for p in val.get("peers", []):
        if p.get("is_company"):
            verdict = "Valued stock"
        elif p.get("pe") is None or stock_pe is None:
            verdict = "n/a"
        else:
            verdict = "Higher P/E than stock" if p["pe"] > stock_pe else "Lower P/E than stock"
        rows.append([
            p.get("name", ""), _num(p.get("market_cap"), 0), _num(p.get("pe")), _num(p.get("peg"), 2),
            _num(p.get("roa_pct"), 1, "%"), _num(p.get("roe_pct"), 1, "%"), _num(p.get("roce_pct"), 1, "%"),
            verdict,
        ])
    table = _table(
        ["Company", "Market cap (Rs Cr)", "P/E", "PEG", "ROA", "ROE", "ROCE", "Verdict"], rows,
    ) if rows else "No peer data."
    return "\n".join(bullets) + "\n\n" + table


def _shareholding_section(risk: dict) -> str:
    if "error" in risk:
        return f"- Error: {risk['error']}"
    pattern = list(reversed(risk.get("shareholding_pattern", [])))  # oldest first
    rows, prev = [], None
    for sh in pattern:
        change = None if prev is None or sh.get("promoters_pct") is None or prev.get("promoters_pct") is None \
            else sh["promoters_pct"] - prev["promoters_pct"]
        if change is None:
            verdict = "n/a"
        elif change > MIN_HOLDING_CHANGE_PTS:
            verdict = "Promoter buying"
        elif change < -MIN_HOLDING_CHANGE_PTS:
            verdict = "Promoter selling"
        else:
            verdict = "Stable"
        rows.append([
            sh.get("period", ""), _num(sh.get("promoters_pct"), 2), _num(sh.get("fiis_pct"), 2),
            _num(sh.get("diis_pct"), 2), _num(sh.get("public_pct"), 2),
            _num(sh.get("num_shareholders"), 0),
            _num(change, 2) if change is not None else "n/a", verdict,
        ])
        prev = sh
    if not rows:
        return "No shareholding data."
    return _table(
        ["Period", "Promoters %", "FIIs %", "DIIs %", "Public %", "Shareholders",
         "Promoter change (pts)", "Verdict"], rows,
    )


def _risk_section(risk: dict) -> str:
    if "error" in risk:
        return f"- Error: {risk['error']}"
    flags = risk_flags(risk)
    lines = [f"- {f}" for f in flags] or ["- No risk flags"]
    return "\n".join(lines)


def _news_section(news) -> str:
    if isinstance(news, dict) and "error" in news:
        return f"- Error: {news['error']}"
    if not news:
        return "No news found."
    rows = []
    for item in news:
        rows.append([
            (item.get("published") or "n/a")[:10] if item.get("published") else "n/a",
            f"[{item.get('title', '')}]({item.get('link', '')})",
            item.get("source") or "n/a",
            item.get("sentiment", "n/a"),
            _num(item.get("positive"), 2), _num(item.get("negative"), 2), _num(item.get("neutral"), 2),
            item.get("method", "n/a"),
        ])
    return _table(["Date", "Headline", "Source", "Sentiment", "Positive", "Negative", "Neutral", "Scored by"], rows)


# Traced so the verdicts and rating (computed here, not by an LLM) appear as their own step.
@traceable(name="build_review", run_type="chain")
def build_review(stock: str, results: dict) -> str:
    """The full review as Markdown. results holds the agent results keyed by name, as the graph collects them."""
    val = results.get("valuation", {})
    risk = results.get("risk", {})
    news = results.get("news", [])

    v_verdict = valuation_verdict(val.get("premium_pct")) if "error" not in val else "NOT AVAILABLE"
    r_verdict = risk_verdict(risk_flags(risk)) if "error" not in risk else "NOT AVAILABLE"
    final = rating(v_verdict, r_verdict)
    sentiment = sentiment_verdict(news) if isinstance(news, list) else "NOT AVAILABLE"

    fin = results.get("financial", {})
    name = fin.get("symbol", stock) if isinstance(fin, dict) else stock
    return "\n".join([
        f"# Fundamental analysis: {name}",
        "",
        "## Investment verdict",
        f"- Valuation verdict: {v_verdict}",
        f"- Risk verdict: {r_verdict}",
        f"- Rating: {final}",
        f"- Sentiment: {sentiment}",
        f"- Intrinsic value per share: {_num(val.get('intrinsic_value_per_share'), 2, ' Rs')}",
        f"- Current price: {_num(val.get('current_price'), 2, ' Rs')}",
        f"- Premium over DCF value: {_num(val.get('premium_pct'), 1, '%')}",
        "",
        "## Financials (year on year)",
        _financial_section(fin),
        "",
        "## Valuation and peers",
        _valuation_section(val, stock),
        "",
        "## Shareholding pattern",
        _shareholding_section(risk),
        "",
        "## Risk factors",
        _risk_section(risk),
        "",
        "## News and sentiment",
        _news_section(news),
        "",
    ])
