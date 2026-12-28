from typing import List, Optional

from pydantic import BaseModel, Field


class ShareholdingPattern(BaseModel):
    """Shareholding split for one quarter, in percent of total shares."""

    period: str = Field(description="Quarter end, e.g. 'Sep 2026'")
    promoters_pct: Optional[float] = Field(default=None, description="Promoter holding in percent")
    fiis_pct: Optional[float] = Field(default=None, description="Foreign institutional investor holding in percent")
    diis_pct: Optional[float] = Field(default=None, description="Domestic institutional investor holding in percent")
    public_pct: Optional[float] = Field(default=None, description="Public holding in percent")
    num_shareholders: Optional[int] = Field(default=None, description="Number of shareholders")


class risk_data(BaseModel):
    """Ratios that signal a stock's risk. Each field is None when the data is not available."""

    # 1. Leverage and solvency
    debt_to_equity: Optional[float] = Field(
        default=None, description="Borrowings / (equity capital + reserves)"
    )
    interest_coverage: Optional[float] = Field(
        default=None, description="EBIT / interest expense, or null"
    )
    current_ratio: Optional[float] = Field(
        default=None, description="Current assets / current liabilities, or null"
    )

    # 2. Cash generation
    cfo_to_ebitda_pct: Optional[float] = Field(
        default=None, description="Cash from operations as a percent of EBITDA"
    )
    free_cash_flow: Optional[float] = Field(
        default=None, description="Free cash flow in ₹ crore"
    )
    cfo_vs_net_profit_pct: Optional[float] = Field(
        default=None, description="Cash from operations as a percent of net profit, or null"
    )

    # 3. Profitability and its consistency
    roe_pct: Optional[float] = Field(default=None, description="Return on equity in percent")
    roce_pct: Optional[float] = Field(
        default=None, description="Return on capital employed in percent"
    )
    operating_margin_pct: Optional[float] = Field(default=None, description="Operating margin in percent")
    profit_before_tax_change_pct: Optional[float] = Field(
        default=None,
        description="Change in profit before tax from the previous year to the latest, in percent",
    )

    # 4. Valuation
    stock_pe: Optional[float] = Field(default=None, description="Stock P/E ratio")
    price_to_book: Optional[float] = Field(
        default=None, description="Current price / book value per share"
    )

    # 5. Price behaviour
    position_in_52w_range_pct: Optional[float] = Field(
        default=None,
        description="Where the current price sits between the 52-week low (0) and high (100)",
    )
    volatility_pct: Optional[float] = Field(
        default=None, description="Standard deviation of returns or beta, or null"
    )

    # 6. Shareholder payout
    dividend_yield_pct: Optional[float] = Field(default=None, description="Dividend yield in percent")

    # 7. Shareholding pattern (newest quarter first)
    shareholding_pattern: List[ShareholdingPattern] = Field(
        default_factory=list,
        description="Quarterly shareholding split, newest first",
    )

    # 8. Key risks found in the data, one short sentence each
    key_risks: List[str] = Field(
        default_factory=list,
        description="Risks flagged from the data, e.g. a change in promoter, FII or DII holding",
    )
