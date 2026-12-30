"""Chat routing for the UI: decides whether a message is a stock review request, and answers
everything else with the chat model. Stock reviews run in agents/review_report_graph.py.
"""
import json

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langsmith import traceable

from config import LLAMA_MODEL
from tools.llm_utils import message_text

load_dotenv()

CHAT_MODEL = ChatOllama(model=LLAMA_MODEL)

# The router only classifies the message, so it is constrained to this JSON shape.
ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["review", "chat"]},
        "symbol": {"type": ["string", "null"]},
    },
    "required": ["intent", "symbol"],
}
ROUTER_MODEL = ChatOllama(model=LLAMA_MODEL, format=ROUTE_SCHEMA)
ROUTER_PROMPT = (
    "Classify the user's message. Use intent 'review' only if the user asks for a stock review, "
    "analysis or opinion on a specific listed Indian company. Put its NSE symbol in 'symbol' "
    "(upper case, for example GALAPREC), or null if no company is named. "
    "Otherwise use intent 'chat' and symbol null."
)
CHAT_SYSTEM = "You are a helpful assistant for a stock analyst. Answer briefly."


@traceable(name="route", run_type="chain")
def route(message: str) -> dict:
    """Decide whether the message asks for a stock review, and which symbol.
    Traced, so the routing decision appears as the first step of each chat turn."""
    response = ROUTER_MODEL.invoke([("system", ROUTER_PROMPT), ("human", message)])
    try:
        return json.loads(message_text(response.content))
    except json.JSONDecodeError:
        return {"intent": "chat", "symbol": None}


def _history_messages(history) -> list:
    """Chat history as (role, content) pairs for the model."""
    messages = [("system", CHAT_SYSTEM)]
    for turn in history or []:
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant"):
            messages.append((turn["role"], str(turn.get("content", ""))))
    return messages
