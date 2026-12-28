import contextvars
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from config import LLAMA_MODEL
from tools.financial_tools import get_company_data
from tools.llm_utils import message_text
from tools.news_tools import get_company_news, analyze_news_sentiment
from agents.financial_data_agent import run_llm_with_tools as financial_data_agent
from agents.risk_agent import risk_analyis as risk_agent
from agents.valuation_agent import valuation_analyis as valuation_agent
from agents.review_report import build_review
from tools.call_log import logged
from langsmith import traceable
load_dotenv()


def _run_agent(name: str, call, results: dict, progress=None) -> None:
    """Run one agent and store its result. A failure is stored as an error, not raised."""
    print(f"Running {name} agent")
    try:
        value = call()
        results[name] = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
        _report(progress, f"{name} agent finished")
    except Exception as exc:
        print(f"{name} agent failed: {exc}")
        results[name] = {"error": str(exc)}
        _report(progress, f"{name} agent failed: {exc}")


def _report(progress, message: str) -> None:
    """Send a progress message to the caller, if it asked for them."""
    if progress is not None:
        progress(message)


def _news(stock: str) -> list[dict]:
    """Recent headlines from Google News, each with its FinBERT sentiment."""
    items = get_company_news.invoke({"symbol": stock})
    return [s.model_dump(mode="json") for s in analyze_news_sentiment(items)]


@traceable(name="collect_agents")
def collect_agent_results(stock: str, progress=None) -> dict:
    """Run the agents in parallel. Financial then valuation run in order in one worker,
    because valuation needs financial data; risk and news run alongside them."""
    get_company_data(stock)  # fetch screener once, before the agents share the cached copy

    results: dict = {}

    def financial_then_valuation() -> None:
        _run_agent("financial", lambda: financial_data_agent(
            f"analyse the financial health of {stock}", stock=stock), results, progress)
        _run_agent("valuation", lambda: valuation_agent(
            f"valuation of {stock}", stock=stock), results, progress)

    def in_context(fn, *args):
        """Run fn in a copy of the current context, so LangSmith nests its runs under this review."""
        return contextvars.copy_context().run(fn, *args)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(in_context, financial_then_valuation),
            pool.submit(in_context, _run_agent, "risk", lambda: risk_agent(f"risks of {stock}", stock=stock), results, progress),
            pool.submit(in_context, _run_agent, "news", lambda: _news(stock), results, progress),
        ]
        for future in futures:
            future.result()
    return results


@traceable(name="stock_review")
@logged
def stock_analyis(question: str, stock: str, progress=None) -> str:
    """Run the agents for the stock and return the review as data-only Markdown.
    progress, if given, is called with a status message as each agent finishes."""
    start_time = datetime.now()
    start_clock = time.perf_counter()
    print(f"Stock analysis started at {start_time:%Y-%m-%d %H:%M:%S}")
    try:
        results = collect_agent_results(stock, progress)
        return build_review(stock, results)
    except Exception as exc:  # e.g. screener.in has no page for this symbol
        return f"Could not analyse {stock}: {exc}"
    finally:
        end_time = datetime.now()
        elapsed = time.perf_counter() - start_clock
        print(f"Stock analysis ended at {end_time:%Y-%m-%d %H:%M:%S}")
        print(f"Time taken: {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")


# ---------- chat entry point (used by the UI) ----------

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


def route(message: str) -> dict:
    """Decide whether the message asks for a stock review, and which symbol."""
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


def respond(message: str, history):
    """Chat reply for the UI. A review streams progress while the agents run, so the
    browser connection stays open until the report is ready."""
    decision = route(message)
    if decision.get("intent") == "review":
        symbol = (decision.get("symbol") or "").strip().upper()
        if not symbol:
            yield "Which stock should I review? Give its NSE symbol, for example GALAPREC."
            return
        yield from _stream_review(message, symbol)
        return

    messages = _history_messages(history) + [("user", message)]
    yield message_text(CHAT_MODEL.invoke(messages).content)


def _stream_review(message: str, symbol: str):
    """Run the review in a thread and yield a status line every few seconds, then the report."""
    updates: queue.Queue = queue.Queue()
    started = time.time()

    def work() -> None:
        report = stock_analyis(message, stock=symbol,
                               progress=lambda msg: updates.put(("progress", msg)))
        updates.put(("done", report))

    log = [f"Analysing {symbol}. This takes several minutes."]
    threading.Thread(target=work, daemon=True).start()
    while True:
        try:
            kind, value = updates.get(timeout=5)
        except queue.Empty:
            yield "\n".join(log) + f"\n\nElapsed: {time.time() - started:.0f} s"
            continue
        if kind == "done":
            yield value
            return
        log.append(f"- {value}")
        yield "\n".join(log) + f"\n\nElapsed: {time.time() - started:.0f} s"


if __name__ == "__main__":
    print(stock_analyis("review", stock="GALAPREC"))
