"""Scope guardrail: only stock-related chat messages get a model reply.

Reviews are already in scope (orchestrator.route only returns 'review' for a listed company), so
this check runs only on chat messages. Anything it rejects gets DECLINE_MESSAGE instead.
"""
import json

from langchain_ollama import ChatOllama
from langsmith import traceable

from config import LLAMA_MODEL
from tools.llm_utils import message_text

# The check only returns a yes or no, so the model is constrained to this JSON shape.
SCOPE_SCHEMA = {
    "type": "object",
    "properties": {"in_scope": {"type": "boolean"}},
    "required": ["in_scope"],
}
SCOPE_MODEL = ChatOllama(model=LLAMA_MODEL, format=SCOPE_SCHEMA)
SCOPE_PROMPT = (
    "You decide whether a chat message is about stocks or companies. It is in scope if it asks about "
    "listed companies, stock prices, investing, valuation, financial statements, financial ratios, "
    "shareholding, markets or stock news, including basic finance terms such as P/E ratio or dividend. "
    "It is out of scope for anything else, such as cooking, coding, sport, weather, personal advice, "
    "creative writing, or greetings with no stock question. Answer in_scope true or false."
)
DECLINE_MESSAGE = (
    "Sorry, I can only help with questions about stocks and listed companies. "
    "I can review a company for you: give its NSE symbol, for example `review GALAPREC`, "
    "or ask a finance question such as what a P/E ratio means."
)


@traceable(name="scope_check", run_type="chain")
def is_stock_related(message: str) -> bool:
    """True if the message is about stocks or companies. Fails closed: if the answer cannot
    be read, the message is treated as out of scope and declined."""
    response = SCOPE_MODEL.invoke([("system", SCOPE_PROMPT), ("human", message)])
    try:
        return bool(json.loads(message_text(response.content))["in_scope"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return False
