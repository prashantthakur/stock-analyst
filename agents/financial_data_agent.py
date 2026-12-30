import os
import json
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from tools.llm_utils import message_text
from tools.financial_tools import (locked, get_key_ratios, get_income_statment, get_cash_flow, get_balance_sheet,
                                   get_company_data, _to_income_statements, _to_balance_sheet,
                                   _to_cash_flow, _to_key_ratios, _find_row, CACHE_DIR, clean_symbol)
from config import LLAMA_MODEL, MAX_TOOL_ROUNDS, HEALTH_MAP_FILENAME
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, ToolMessage
from pydantic import BaseModel
from typing import Literal, Optional
from schema.Financial_Health import FinancialHealth, KeyRatios
from tools.call_log import logged
from langsmith import traceable


MODEL = ChatOllama(model=LLAMA_MODEL)


class Verdict(BaseModel):
    """The only fields the LLM writes. Every number comes from the screener parsers."""
    valuation_verdict: Literal["undervalued", "fairly valued", "overvalued", "unknown"]
    financial_health_verdict: Literal["strong", "moderate", "weak", "unknown"]
    reasoning: str


VERDICT_MODEL = ChatOllama(
    model=MODEL.model,
    format=Verdict.model_json_schema(),
)
TOOLS = {"get_income_statment": get_income_statment,
          "get_cash_flow":get_cash_flow,
          "get_balance_sheet":get_balance_sheet,
          "get_key_ratios":get_key_ratios
         }

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a financial analyst of a stock. using tools only get the income statement "
               "balance sheet, cash glow statement and compute key ratios, return the data in json format"),
    ("human", "{questions}"),
])


HEALTH_MAP_FILE = CACHE_DIR / HEALTH_MAP_FILENAME


@locked
def _cache_health_report(stock: str, report: FinancialHealth) -> None:
    """Add or replace this stock's FinancialHealth in the health_map cache file."""
    HEALTH_MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if HEALTH_MAP_FILE.exists():
        cached = json.loads(HEALTH_MAP_FILE.read_text(encoding="utf-8"))
    cached[clean_symbol(stock)] = report.model_dump()
    HEALTH_MAP_FILE.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")


def _revenue_trend(income) -> str:
    """Describe revenue across the fiscal years, oldest to newest."""
    sales = [i.revenue for i in reversed(income) if i.revenue is not None]
    if len(sales) < 2 or sales[0] <= 0:
        return "unknown"
    years = len(sales) - 1
    cagr = ((sales[-1] / sales[0]) ** (1 / years) - 1) * 100
    direction = "rising" if cagr > 1 else "falling" if cagr < -1 else "flat"
    return f"{direction} ({cagr:+.1f}% a year over {years} years)"


# Traced as its own step: this is where the numbers in the report come from (no LLM involved),
# so the trace shows the parsed values next to the LLM's verdicts.
@traceable(name="build_financial_health", run_type="chain")
@logged
def build_financial_health(stock: str) -> FinancialHealth:
    """Build FinancialHealth from the parsed screener tables. No LLM involved.
    Verdicts are left 'unknown' and reasoning empty until the LLM fills them."""
    sections = get_company_data(stock)
    income = _to_income_statements(sections["profit_loss"])
    balance = _to_balance_sheet(sections["balance_sheet"])
    cash = _to_cash_flow(sections["cash_flow"])
    key = _to_key_ratios(sections["ratios"])

    # Screener's OPM % row; columns run oldest to newest, so the newest value is the last non-null one.
    opm = None
    opm_row = _find_row(sections["profit_loss"], "OPM %", "OPM")
    if opm_row is not None and opm_row.notna().any():
        opm = float(opm_row.dropna().iloc[-1])

    return FinancialHealth(
        symbol=clean_symbol(stock),
        income_statement=income,
        balance_sheet=balance,
        cash_flow_statement=cash,
        revenue_trend=_revenue_trend(income),
        operating_margin_pct=opm,
        profit_before_tax=income[0].profit_before_tax if income else None,
        valuation_verdict="unknown",
        financial_health_verdict="unknown",
        reasoning="",
        **{name: getattr(key, name) for name in KeyRatios.model_fields},
    )


@traceable(name="financial_agent")
@logged
def run_llm_with_tools(question, stock=None):
    """Run the LLM tool loop, then build the FinancialHealth report.

    The numbers come from the parsers (build_financial_health). The LLM only writes the
    verdicts and reasoning, after all tool rounds. If stock is given, the report is cached.
    """
    if not stock:
        raise ValueError("run_llm_with_tools needs a stock symbol to build the report")
    llm = MODEL.bind_tools(list(TOOLS.values()))
    messages = prompt.format_messages(questions=question)
    response = llm.invoke(messages)

    for _ in range(MAX_TOOL_ROUNDS):
        if not response.tool_calls:
            break
        messages.append(response)
        for call in response.tool_calls:
            try:
                result = TOOLS[call["name"]].invoke(call["args"])
            except Exception as exc:  # bad model arguments, e.g. the string "None" for a number
                result = (f"Tool call failed: {exc}. The value is not available in the data; "
                          "say so in the answer instead of calculating it.")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        response = llm.invoke(messages)

    report = build_financial_health(stock)
    messages.append(HumanMessage(content="Using the data above, give valuation_verdict, financial_health_verdict "
                                         "and reasoning for this company. Do not restate the numbers."))
    verdict = Verdict.model_validate_json(message_text(VERDICT_MODEL.invoke(messages).content))
    report = report.model_copy(update=verdict.model_dump())
    print(report.model_dump_json(indent=2))
    _cache_health_report(stock, report)
    return report


if __name__ == "__main__":
    run_llm_with_tools("what do you think about GalaPrec", stock="GalaPrec")