import os
import json
from langchain_ollama import ChatOllama
from schema.Financial_Health import FinancialHealth
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import ToolMessage
from tools.financial_tools import get_income_statment,get_cash_flow,get_balance_sheet,get_key_ratios, CACHE_DIR, clean_symbol
from tools.news_tools import get_company_news, analyze_sentiment
from tools.llm_utils import message_text
from tools.web_search_tools import web_search, reset_search_budget
from schema.valuation import ValuationResult
from dotenv import load_dotenv
from config import LLAMA_MODEL, MAX_TOOL_ROUNDS,RISK_MAP_FILENAME
from tools.call_log import logged
from langsmith import traceable
load_dotenv()

MODEL = ChatOllama(model=LLAMA_MODEL)


RISK_MAP_FILE = CACHE_DIR / RISK_MAP_FILENAME


def _cache_risk_report(stock: str, report: ValuationResult) -> None:
    """Add or replace this stock's Risk Data in the risk_map cache file."""
    RISK_MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if RISK_MAP_FILE.exists():
        cached = json.loads(RISK_MAP_FILE.read_text(encoding="utf-8"))
    cached[clean_symbol(stock)] = report.model_dump()
    RISK_MAP_FILE.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")

TOOLS = {"get_company_news": get_company_news,
         "analyze_sentiment": analyze_sentiment,
         "web_search": web_search,
        }

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a News and Market Sentiment analyst , your job is to find for a given "
    "stock find recent news and analyse market snetiment regarding the news, Use only available tools."),
    ("human", "{questions}"),
])


@traceable(name="news_agent")
@logged
def news_analyis(question, stock=None) :
    """Return the news and sentiments for a company
    """

    reset_search_budget()  # the search limit applies per run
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
        print(f"News :{response.content}")
    return message_text(response.content)


if __name__ == "__main__":
    news_analyis(f"what do you think about ADVAIT")
    