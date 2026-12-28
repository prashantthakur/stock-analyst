from typing import List, Optional

from pydantic import BaseModel, Field


class PeerMetrics(BaseModel):
    """One company in the comparison: the stock itself, or a peer from the same industry."""

    symbol: str = Field(description="Screener symbol, e.g. GALAPREC")
    name: str = Field(description="Company name as shown in the screener peer table")
    is_company: bool = Field(default=False, description="True for the stock being valued")
    market_cap: Optional[float] = Field(default=None, description="Market capitalisation in ₹ crore")
    pe: Optional[float] = Field(default=None, description="Price to earnings ratio")
    peg: Optional[float] = Field(
        default=None, description="PEG: P/E divided by the net profit growth rate (CAGR, %), or null"
    )
    roa_pct: Optional[float] = Field(
        default=None, description="Return on assets in percent: latest net profit / total assets"
    )
    roe_pct: Optional[float] = Field(default=None, description="Return on equity in percent")
    roce_pct: Optional[float] = Field(default=None, description="Return on capital employed in percent")


class ValuationResult(BaseModel):
    """DCF intrinsic value and how far the current price is above it."""

    current_price: Optional[float] = Field(default=None, description="Current share price in ₹")
    intrinsic_value_per_share: Optional[float] = Field(
        default=None, description="DCF value per share in ₹, or null if it cannot be computed"
    )
    premium_pct: Optional[float] = Field(
        default=None,
        description="How much the current price is above intrinsic value, in percent "
                    "(negative means it is below). Null when intrinsic value is not positive.",
    )
    stock_pe: Optional[float] = Field(default=None, description="The stock's own P/E ratio")
    peer_average_pe: Optional[float] = Field(
        default=None, description="Average P/E of the peers in the screener peer table, or null"
    )
    peer_count: int = Field(default=0, description="Number of peers used in the peer average")
    premium_over_peer_pe_pct: Optional[float] = Field(
        default=None,
        description="How much the stock's P/E is above the peer average, in percent "
                    "(negative means below). Null when either P/E is missing.",
    )
    base_fcf_crore: Optional[float] = Field(default=None, description="Base free cash flow in ₹ crore")
    shares_outstanding: Optional[float] = Field(default=None, description="Shares outstanding, derived from market cap and price")
    growth_rate_pct: float = Field(description="Forecast FCF growth per year, in percent")
    terminal_growth_pct: float = Field(description="Growth after the forecast, in percent")
    discount_rate_pct: float = Field(description="Discount rate used, in percent")
    projection_years: int = Field(description="Number of forecast years")
    peers: List[PeerMetrics] = Field(
        default_factory=list,
        description="The stock itself first, then peers from the same industry, with market cap, P/E, PEG, ROA, ROE and ROCE",
    )
    notes: List[str] = Field(default_factory=list, description="Caveats about the inputs")
