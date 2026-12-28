import os
import json
from langchain_ollama import ChatOllama
from schema.Financial_Health import FinancialHealth
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import ToolMessage
from tools.financial_tools import locked, get_income_statment,get_cash_flow,get_balance_sheet,get_key_ratios, CACHE_DIR, clean_symbol
from tools.valuation_tool import get_valuation
from schema.valuation import ValuationResult
from dotenv import load_dotenv
from config import LLAMA_MODEL, MAX_TOOL_ROUNDS, VALUATION_MAP_FILENAME
from tools.call_log import logged
from langsmith import traceable
load_dotenv()

MODEL = ChatOllama(model=LLAMA_MODEL)
JSON_MODEL = ChatOllama(
    model=MODEL.model,
    format=FinancialHealth.model_json_schema(),
)
RISK_JSON_MODEL = ChatOllama(
    model=MODEL.model,
    format=ValuationResult.model_json_schema(),
)


VALUATION_MAP_FILE = CACHE_DIR / VALUATION_MAP_FILENAME


@locked
def _cache_risk_report(stock: str, report: ValuationResult) -> None:
    """Add or replace this stock's valuation in the valuation_map cache file."""
    VALUATION_MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if VALUATION_MAP_FILE.exists():
        cached = json.loads(VALUATION_MAP_FILE.read_text(encoding="utf-8"))
    cached[clean_symbol(stock)] = report.model_dump()
    VALUATION_MAP_FILE.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")

TOOLS = {"get_valuation": get_valuation
        }

prompt = ChatPromptTemplate.from_messages([
    ("system", "Your job is to calculate valuation of a given company. Once income statement, cach flow statement"
    "balance sheet is available, use available tools only to calculate valuation of a company."
    "Calculate intrinsic value ,DCF, Peer Comparision"),
    ("human", "{questions}"),
])


@traceable(name="valuation_agent")
@logged
def valuation_analyis(question, stock=None) :
    """Return the valuation for a stock, printed as JSON.

    Calculate intrinsic value ,DCF, Peer Comparision
    """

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

    # The numbers come from the deterministic valuation tool, not from the LLM's JSON.
    if not stock:
        raise ValueError("valuation_analyis needs a stock symbol to compute the valuation")
    report = get_valuation.invoke({"symbol": stock})
    print(report.model_dump_json(indent=2))
    _cache_risk_report(stock, report)
    return report


if __name__ == "__main__":
    valuation_analyis("what do you think about galaprec", stock="galaprec")
    