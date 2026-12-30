import functools
import threading

import yfinance as yf
import pandas as pd
import re
import json
import time
from io import StringIO
from pathlib import Path
from typing import Optional
import requests
import pandas as pd
from bs4 import BeautifulSoup
from yfinance import EquityQuery
from langchain_core.tools import tool
from schema.Financial_Health import IncomeStatement,BalanceSheet,CashFlowPeriod,KeyRatios
from config import (
    CACHE_DIR, MAX_YEARS, PEER_COUNT, REPORT_DIR, REQUEST_TIMEOUT_SECONDS,
    SCREENER_ACCEPT_LANGUAGE, SCREENER_BASE_URL, SCREENER_RETRY_SLEEP_SECONDS,
    SCREENER_USER_AGENT, YFINANCE_DEFAULT_TICKER,
)
from tools.call_log import logged
from langsmith import traceable

ticker = yf.Ticker(YFINANCE_DEFAULT_TICKER)

def get_income_statement(symbol: str): 
    # Annual income statement (rows = line items, columns = fiscal years, newest first)
    income_annual = ticker.income_stmt
    # Quarterly income statement
    income_quarterly = ticker.quarterly_income_stmt
    print(income_annual)
    # Pull out specific line items
    print(income_annual.loc["Total Revenue"])
    print(income_annual.loc["Net Income"])
    # Save to CSV
    income_annual.to_csv("AAPL_income_statement.csv")

def get_industry_peers(symbol: str, n: int = PEER_COUNT) -> tuple[dict, list[str]]:
    """Return the stock's industry info and up to n peer tickers from the same industry."""
    info = yf.Ticker(symbol).info
    industry = info.get("industry")
    industry_key = info.get("industryKey")
    sector = info.get("sector")
    print(f"{symbol}: sector={sector}, industry={industry}, key={industry_key}")
    peers = []

    # Method 1: Yahoo's industry page (top companies by market weight)
    try:
        top = yf.Industry(industry_key).top_companies
        if top is not None and not top.empty:
            symbols = top["symbol"] if "symbol" in top.columns else top.index.to_series()
            peers = [s for s in symbols if s != symbol][:n]
    except Exception as e:
        print("Industry lookup failed:", e)

    # Method 2: fallback to a screener query on the industry name, ranked by market cap
    if len(peers) < n and industry:
        try:
            query = EquityQuery("and", [
                EquityQuery("eq", ["industry", industry]),
                EquityQuery("eq", ["region", "us"]),
            ])
            res = yf.screen(query, size=n + 1, sortField="intradaymarketcap", sortAsc=False)
            for quote in res.get("quotes", []):
                s = quote.get("symbol")
                if s and s != symbol and s not in peers:
                    peers.append(s)
            peers = peers[:n]
        except Exception as e:
            print("Screener fallback failed:", e)

    return {"sector": sector, "industry": industry}, peers


def peer_pe_table(symbol: str, n: int = PEER_COUNT) -> pd.DataFrame:
    meta, peers = get_industry_peers(symbol, n)
    rows = []
    for s in [symbol] + peers:
        info = yf.Ticker(s).info
        rows.append({
            "Symbol": s,
            "Name": info.get("shortName"),
            "Market Cap ($bn)": round((info.get("marketCap") or 0) / 1e9, 1),
            "Trailing P/E": info.get("trailingPE"),
            "Forward P/E": info.get("forwardPE"),
            "Price/Book": info.get("priceToBook"),
        })
    df = pd.DataFrame(rows)

    peer_df = df[df["Symbol"] != symbol]
    print(f"\nIndustry: {meta['industry']} ({meta['sector']})")
    print(f"Peer average trailing P/E: {peer_df['Trailing P/E'].mean():.2f}")
    print(f"Peer median trailing P/E:  {peer_df['Trailing P/E'].median():.2f}")
    return df



BASE = SCREENER_BASE_URL
HEADERS = {
    "User-Agent": SCREENER_USER_AGENT,
    "Accept-Language": SCREENER_ACCEPT_LANGUAGE,
}


def clean_symbol(symbol: str) -> str:
    """Accept RELIANCE, RELIANCE.NS or RELIANCE.BO and return RELIANCE."""
    return symbol.upper().replace(".NS", "").replace(".BO", "").strip()


def fetch_company_page(symbol: str, consolidated: bool = True):
    """Download a company page. Tries the consolidated view first, then standalone."""
    symbol = clean_symbol(symbol)
    urls = []
    if consolidated:
        urls.append(BASE.format(symbol=symbol) + "consolidated/")
    urls.append(BASE.format(symbol=symbol))

    fallback = None  # a page that loaded but has no top ratios, used only if nothing better exists
    for url in urls:
        r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT_SECONDS)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            # Some consolidated pages load with empty top ratios; prefer a page that has data.
            top = get_top_ratios(soup)
            if any(top.get(k) for k in ("Market Cap", "Current Price", "Stock P/E")):
                return soup, url
            fallback = fallback or (soup, url)
        time.sleep(SCREENER_RETRY_SLEEP_SECONDS)
    if fallback is not None:
        return fallback
    raise ValueError(f"No screener.in page found for {symbol}")


def to_number(text: str):
    """Turn '1,234.5', '12%' or '-3.2' into a float. Returns None if not numeric."""
    m = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group()) if m else None


def get_top_ratios(soup: BeautifulSoup) -> dict:
    """Market cap, current price, P/E, book value, ROE, ROCE, dividend yield, etc."""
    ratios = {}
    for li in soup.select("#top-ratios li"):
        name = li.select_one(".name")
        numbers = li.select(".number")
        value_el = li.select_one(".value")
        if not name:
            continue
        if len(numbers) > 1 and value_el is not None:
            # Fields such as "High / Low" hold two numbers; keep the whole value text.
            text = value_el.get_text(" ", strip=True)
        else:
            target = numbers[0] if numbers else value_el
            if target is None:
                continue
            text = target.get_text(" ", strip=True)
        ratios[name.get_text(strip=True)] = text
    return ratios


def get_section_table(soup: BeautifulSoup, section_id: str) -> pd.DataFrame:
    """Parse a data table (e.g. 'profit-loss', 'balance-sheet', 'cash-flow') into a DataFrame.
    Rows = line items, columns = periods (oldest to newest, as shown on the site)."""
    section = soup.select_one(f"#{section_id}")
    if section is None:
        return pd.DataFrame()
    table = section.find("table")
    if table is None:
        return pd.DataFrame()

    headers = [th.get_text(strip=True) for th in table.select("thead th")][1:]
    if not headers:
        # Some tables (e.g. peers) have no <thead>; their header cells are <th> in the first row.
        headers = [th.get_text(" ", strip=True) for th in table.select("tr th")][1:]
    rows = {}
    for tr in table.select("tbody tr"):
        cells = tr.find_all("td")
        if len(cells) < 2:
            continue
        # Label cell may hold an expand "+" button before the text
        label = cells[0].get_text(" ", strip=True).lstrip("+- ").strip()
        rows[label] = [to_number(c.get_text(strip=True)) for c in cells[1:]]

    if not rows:
        return pd.DataFrame()
    ncols = max(len(v) for v in rows.values())
    columns = headers[:ncols] if len(headers) >= ncols else [f"col{i+1}" for i in range(ncols)]
    df = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    return df


def get_peers(soup: BeautifulSoup) -> pd.DataFrame:
    """Peer comparison table (name, CMP, P/E, market cap, ...). Includes the median row if shown."""
    return get_section_table(soup, "peers")


def get_peer_links(soup: BeautifulSoup) -> list[list[str]]:
    """[name, screener symbol] for each row of the peer table that links to a company page.
    The names on the site are shortened, so the symbol is the reliable key."""
    table = soup.select_one("#peers")
    table = table.find("table") if table is not None else None
    if table is None:
        return []
    links = []
    for tr in table.select("tr"):
        cells = tr.find_all("td")
        a = tr.find("a", href=re.compile(r"/company/[^/]+/"))
        if not cells or a is None:
            continue
        symbol = re.search(r"/company/([^/]+)/", a["href"]).group(1)
        links.append([cells[0].get_text(" ", strip=True), symbol])
    return links

def _fetch_sections(symbol: str) -> dict:
    """Download the company page and parse every section table into DataFrames."""
    soup, url = fetch_company_page(symbol)
    return {
        "url": url,
        "ratios": get_top_ratios(soup),
        "profit_loss": get_section_table(soup, "profit-loss"),
        "balance_sheet": get_section_table(soup, "balance-sheet"),
        "cash_flow": get_section_table(soup, "cash-flow"),
        "quarters": get_section_table(soup, "quarters"),
        "peers": get_peers(soup),
        "shareholding": get_section_table(soup, "shareholding"),
        "peer_links": get_peer_links(soup),
        "company_name": _company_name(soup),
    }


def _company_name(soup: BeautifulSoup) -> Optional[str]:
    """The company's full name from the page heading, e.g. 'Gala Precision Engineering Ltd'."""
    h1 = soup.select_one("h1")
    return h1.get_text(" ", strip=True) if h1 is not None else None


_DATAFRAME_KEYS = ("profit_loss", "balance_sheet", "cash_flow", "quarters", "peers", "shareholding")
_company_data: dict[str, dict] = {}  # in-memory copy for this process
# One lock for every JSON cache file, so agents running in parallel do not overwrite each other.
CACHE_LOCK = threading.Lock()


def locked(fn):
    """Run fn while holding CACHE_LOCK."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with CACHE_LOCK:
            return fn(*args, **kwargs)
    return wrapper


def _cache_file(symbol: str) -> Path:
    return CACHE_DIR / f"{clean_symbol(symbol)}.json"


def _save_to_cache(symbol: str, data: dict) -> None:
    payload = {k: (v.to_dict(orient="split") if k in _DATAFRAME_KEYS else v) for k, v in data.items()}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_file(symbol).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _load_from_cache(symbol: str) -> Optional[dict]:
    path = _cache_file(symbol)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        k: (pd.DataFrame(data=v["data"], index=v["index"], columns=v["columns"]) if k in _DATAFRAME_KEYS else v)
        for k, v in payload.items()
    }


def _summarise_sections(output):
    """Keep the trace small: record the section names, not the whole parsed tables."""
    if isinstance(output, dict):
        return {"sections": sorted(str(k) for k in output)}
    return {"output": str(output)[:500]}


# Traced as a tool step: the screener fetch (or cache read) that every agent depends on.
# The cache hit/miss is printed by the function; the trace shows the duration and sections.
@traceable(name="get_company_data", run_type="tool", process_outputs=_summarise_sections)
def get_company_data(symbol: str, refresh: bool = False) -> dict:
    """All parsed screener sections for a symbol.
    Uses the in-memory copy, then the disk cache; screener.in is called only when neither has it.
    Pass refresh=True to ignore the cache and fetch again."""
    sym = clean_symbol(symbol)
    if not refresh and sym in _company_data:
        return _company_data[sym]

    data = None if refresh else _load_from_cache(sym)
    if data is not None and ("shareholding" not in data or "peer_links" not in data
                             or "company_name" not in data):
        data = None  # cache written before these keys were added: fetch again once
    if data is None:
        print(f"Cache miss for {sym}: fetching from screener.in")
        data = _fetch_sections(sym)
        _save_to_cache(sym, data)
    else:
        print(f"Cache hit for {sym}")
    _company_data[sym] = data
    return data


def _find_row(df: pd.DataFrame, *labels: str):
    """Return the first row whose label matches one of labels (case-insensitive), or None."""
    if df.empty:
        return None
    wanted = {label.lower() for label in labels}
    for name in df.index:
        if str(name).lower() in wanted:
            return df.loc[name]
    return None


def _to_income_statements(profit_loss: pd.DataFrame, max_years: int = MAX_YEARS) -> list[IncomeStatement]:
    """Turn the profit-loss table into one IncomeStatement per fiscal year, newest first."""
    profit_loss = _strip_row_labels(profit_loss)
    sales = _find_row(profit_loss, "Sales", "Revenue")
    pbt = _find_row(profit_loss, "Profit before tax")
    eps = _find_row(profit_loss, "EPS in Rs", "EPS")

    def value(row, col):
        if row is None:
            return None
        v = row[col]
        return None if pd.isna(v) else float(v)

    statements = []
    for col in profit_loss.columns:
        m = re.search(r"\d{4}", str(col))  # column headers look like "Mar 2024"
        if not m:
            continue
        statements.append(IncomeStatement(
            year=int(m.group()),
            revenue=value(sales, col),
            profit_before_tax=value(pbt, col),
            eps=value(eps, col),
        ))
    statements.sort(key=lambda s: s.year, reverse=True)
    return statements[:max_years]


@tool
@logged
def get_income_statment(symbol: str) -> list[IncomeStatement]:
    """
    For a given stock/script fetch the income statement (revenue, profit before tax, EPS)
    for the last 5 fiscal years, newest first.
    """
    print(f"Fetching Detaild for symbol {symbol}")
    return _to_income_statements(get_company_data(symbol)["profit_loss"])

BALANCE_SHEET_ROWS = {
    "equity_capital": ("Equity Capital",),
    "reserves": ("Reserves",),
    "borrowings": ("Borrowings",),
    "other_liabilities": ("Other Liabilities",),
    "total_liabilities": ("Total Liabilities",),
    "fixed_assets": ("Fixed Assets",),
    "cwip": ("CWIP", "Capital Work in Progress"),
    "investments": ("Investments",),
    "other_assets": ("Other Assets",),
    "total_assets": ("Total Assets",),
}


def _to_balance_sheet(balance_sheet: pd.DataFrame, max_years: int = MAX_YEARS) -> list[BalanceSheet]:
    """Turn the balance-sheet table into one BalanceSheet per fiscal year, newest first.
    A year with any missing line item is skipped and reported."""
    balance_sheet = _strip_row_labels(balance_sheet)
    rows = {field: _find_row(balance_sheet, *labels) for field, labels in BALANCE_SHEET_ROWS.items()}

    statements = []
    for col in balance_sheet.columns:
        m = re.search(r"\d{4}", str(col))  # column headers look like "Mar 2024"
        if not m:
            continue
        values = {
            field: (None if row is None or pd.isna(row[col]) else float(row[col]))
            for field, row in rows.items()
        }
        missing = [field for field, v in values.items() if v is None]
        if missing:
            print(f"[skip] balance sheet {col}: missing {', '.join(missing)}")
            continue
        statements.append(BalanceSheet(year=int(m.group()), **values))
    statements.sort(key=lambda s: s.year, reverse=True)
    return statements[:max_years]



@tool
@logged
def get_balance_sheet(symbol: str) -> list[BalanceSheet]:
    """
    For a given stock/script fetch the balance sheet
    for the last 5 fiscal years, newest first.
    """
    print(f"Fetching Detaild for symbol {symbol}")
    return _to_balance_sheet(get_company_data(symbol)["balance_sheet"])


CASH_FLOW_ROWS = {
    "cash_from_operating": ("Cash from Operating Activity",),
    "cash_from_investing": ("Cash from Investing Activity",),
    "cash_from_financing": ("Cash from Financing Activity",),
    "net_cash_flow": ("Net Cash Flow",),
    "free_cash_flow": ("Free Cash Flow",),
    "cfo_to_ebitda_pct": ("CFO/EBITDA",
                          "CFO/EBITDA Share of operating profit converting into cash: CFO (before tax) / Operating Profit"),
}


def _strip_row_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the '+' / '-' expander marks screener puts on row labels, e.g. 'Borrowings +'."""
    return df.rename(index=lambda s: str(s).strip(" +-"))


# A cash flow year is kept even when these are missing; the rest are required.
OPTIONAL_CASH_FLOW_FIELDS = {"cfo_to_ebitda_pct"}


def _to_cash_flow(cash_flow: pd.DataFrame, max_years: int = MAX_YEARS) -> list[CashFlowPeriod]:
    """Turn the cash-flow table into one CashFlowPeriod per fiscal year, newest first.
    A year with any missing line item is skipped and reported."""
    cash_flow = _strip_row_labels(cash_flow)
    rows = {field: _find_row(cash_flow, *labels) for field, labels in CASH_FLOW_ROWS.items()}

    periods = []
    for col in cash_flow.columns:
        m = re.search(r"\d{4}", str(col))  # column headers look like "Mar 2024"
        if not m:
            continue
        values = {
            field: (None if row is None or pd.isna(row[col]) else float(row[col]))
            for field, row in rows.items()
        }
        missing = [f for f, v in values.items() if v is None and f not in OPTIONAL_CASH_FLOW_FIELDS]
        if missing:
            print(f"[skip] cash flow {col}: missing {', '.join(missing)}")
            continue
        periods.append(CashFlowPeriod(year=int(m.group()), **values))
    periods.sort(key=lambda p: p.year, reverse=True)
    return periods[:max_years]


@tool
@logged
def get_cash_flow(symbol: str) -> list[CashFlowPeriod]:
    """
    For a given stock/script fetch the cash flow statement (operating, investing and
    financing cash flow, net cash flow, free cash flow, CFO/EBITDA) for the last 5 fiscal years, newest first.
    """
    print(f"Fetching Detaild for symbol {symbol}")
    return _to_cash_flow(get_company_data(symbol)["cash_flow"])

RATIO_LABELS = {
    "market_cap": ("Market Cap",),
    "current_price": ("Current Price",),
    "stock_pe": ("Stock P/E", "P/E"),
    "book_value": ("Book Value",),
    "dividend_yield_pct": ("Dividend Yield",),
    "roce_pct": ("ROCE",),
    "roe_pct": ("ROE",),
    "face_value": ("Face Value",),
}


def _numbers_in(text: str) -> list[float]:
    """All numbers in a display string, e.g. '₹ 1,234 / 567' -> [1234.0, 567.0]."""
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]


def _to_key_ratios(ratios: dict) -> KeyRatios:
    """Parse screener's top-ratios display strings into a KeyRatios model.
    Missing or unparseable values become None."""
    lookup = {str(k).strip().lower(): v for k, v in ratios.items()}

    def text_for(labels) -> Optional[str]:
        for label in labels:
            if label.lower() in lookup:
                return str(lookup[label.lower()])
        return None

    def number_for(labels) -> Optional[float]:
        text = text_for(labels)
        nums = _numbers_in(text) if text else []
        return nums[0] if nums else None

    hl_text = text_for(("High / Low",))
    hl = _numbers_in(hl_text) if hl_text else []

    values = {field: number_for(labels) for field, labels in RATIO_LABELS.items()}
    return KeyRatios(
        **values,
        high_52w=hl[0] if len(hl) > 0 else None,
        low_52w=hl[1] if len(hl) > 1 else None,
    )


@tool
@logged
def get_key_ratios(symbol: str) -> KeyRatios:
    """
    For a given stock/script fetch the key ratios: market cap, current price, 52-week high/low,
    P/E, book value, dividend yield, ROCE, ROE and face value.
    """
    print(f"Fetching key ratios for symbol {symbol}")
    return _to_key_ratios(get_company_data(symbol)["ratios"])


