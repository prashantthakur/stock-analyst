from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class IncomeStatement(BaseModel):
    year: int = Field(description="Fiscal year, e.g. 2025")
    revenue: Optional[float] = Field(description="Total revenue for that year, or null")
    profit_before_tax: Optional[float] = Field(description="Profit before tax for that year, or null")
    eps: Optional[float] = Field(description="Eearning Per share of the company")

class BalanceSheet(BaseModel):
    year: int = Field(description="Fiscal year, e.g. 2025")
    equity_capital: float
    reserves: float
    borrowings: float
    other_liabilities: float
    total_liabilities: float

    # Assets side
    fixed_assets: float
    cwip: float = Field(..., description="Capital work in progress")
    investments: float
    other_assets: float
    total_assets: float

class CashFlowPeriod(BaseModel):
    year: int = Field(description="Fiscal year, e.g. 2025")
    
    cash_from_operating: float = Field(..., description="Cash from Operating Activity")
    cash_from_investing: float = Field(..., description="Cash from Investing Activity")
    cash_from_financing: float = Field(..., description="Cash from Financing Activity")
    net_cash_flow: float
    free_cash_flow: float
    cfo_to_ebitda_pct: Optional[float] = Field(
        default=None, description="CFO/EBITDA as a percentage, e.g. 54 for 54%, or null"
    )

class KeyRatios(BaseModel):
    market_cap: Optional[float] = Field(description="Market capitalisation in ₹ crore, or null")
    current_price: Optional[float] = Field(description="Current share price in ₹, or null")
    high_52w: Optional[float] = Field(description="52-week high price in ₹, or null")
    low_52w: Optional[float] = Field(description="52-week low price in ₹, or null")
    stock_pe: Optional[float] = Field(description="Stock P/E ratio, or null")
    book_value: Optional[float] = Field(description="Book value per share in ₹, or null")
    dividend_yield_pct: Optional[float] = Field(description="Dividend yield in percent, or null")
    roce_pct: Optional[float] = Field(description="Return on capital employed in percent, or null")
    roe_pct: Optional[float] = Field(description="Return on equity in percent, or null")
    face_value: Optional[float] = Field(description="Face value per share in ₹, or null")


class FinancialHealth(BaseModel):
    symbol: str
    income_statement: List[IncomeStatement] = Field(
        max_length=5,
        description="Revenue and profit before tax for the last 5 fiscal years, newest first",
    )

    balance_sheet: List[BalanceSheet] = Field(
        max_length=5,
        description="Balance sheet for the last 5 fiscal years, newest first",
    )

    cash_flow_statement: List[CashFlowPeriod] = Field(
        max_length=5,
        description="Cash flow for the last 5 fiscal years, newest first",
    )
    
    revenue_trend: str
    operating_margin_pct: Optional[float]
    profit_before_tax: Optional[float]

    # Market data and ratios
    market_cap: Optional[float] = Field(description="Market capitalisation in ₹ crore, or null")
    current_price: Optional[float] = Field(description="Current share price in ₹, or null")
    high_52w: Optional[float] = Field(description="52-week high price in ₹, or null")
    low_52w: Optional[float] = Field(description="52-week low price in ₹, or null")
    stock_pe: Optional[float] = Field(description="Stock P/E ratio, or null")
    book_value: Optional[float] = Field(description="Book value per share in ₹, or null")
    dividend_yield_pct: Optional[float] = Field(description="Dividend yield in percent, or null")
    roce_pct: Optional[float] = Field(description="Return on capital employed in percent, or null")
    roe_pct: Optional[float] = Field(description="Return on equity in percent, or null")
    face_value: Optional[float] = Field(description="Face value per share in ₹, or null")

    valuation_verdict: Literal["undervalued", "fairly valued", "overvalued", "unknown"]
    financial_health_verdict: Literal["strong", "moderate", "weak", "unknown"]
    reasoning: str