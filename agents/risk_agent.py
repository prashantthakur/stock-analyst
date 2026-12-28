import os
import json
from langchain_ollama import ChatOllama
from schema.Financial_Health import FinancialHealth
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import ToolMessage
from tools.financial_tools import locked, get_income_statment,get_cash_flow,get_balance_sheet,get_key_ratios, CACHE_DIR, clean_symbol
from tools.risk_analysis_tools import get_risk_data, get_shareholding_pattern
from schema.risk_data import risk_data
from dotenv import load_dotenv
from config import LLAMA_MODEL, MAX_TOOL_ROUNDS,RISK_MAP_FILENAME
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
    format=risk_data.model_json_schema(),
)


RISK_MAP_FILE = CACHE_DIR / RISK_MAP_FILENAME


@locked
def _cache_risk_report(stock: str, report: risk_data) -> None:
    """Add or replace this stock's Risk Data in the risk_map cache file."""
    RISK_MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if RISK_MAP_FILE.exists():
        cached = json.loads(RISK_MAP_FILE.read_text(encoding="utf-8"))
    cached[clean_symbol(stock)] = report.model_dump()
    RISK_MAP_FILE.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")

TOOLS = {"get_income_statment": get_income_statment,
          "get_cash_flow":get_cash_flow,
          "get_balance_sheet":get_balance_sheet,
          "get_key_ratios":get_key_ratios,
          "get_risk_data":get_risk_data,
          "get_shareholding_pattern":get_shareholding_pattern
         }

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a Risk Manager at a Financial firm. using tools only get the income statement "
               "compute key risk ratios, search recent news and assess the sentiment and provide risk outlook of company"),
    ("human", "{questions}"),
])


@traceable(name="risk_agent")
@logged
def risk_analyis(question, stock=None) :
    """Return the risk_data for a stock, printed as JSON.

    The numbers and key risks come from get_risk_data, which computes them from the
    cached screener data. The model is not asked to write them: with the LLM
    doing the work, the numeric fields came back empty. `question` is kept for
    compatibility but is not used.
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

    # The report comes from the computed tool, not from the model's JSON, which left
    # the numeric fields empty. The tool loop above still runs as before.
    if not stock:
        raise ValueError("stock is required to compute the risk report")
    report = get_risk_data.invoke({"symbol": stock})
    print(report.model_dump_json(indent=2))
    if stock:
        _cache_risk_report(stock, report)
    return report


if __name__ == "__main__":
    risk_analyis("what do you think about galaprec", stock="galaprec")
    