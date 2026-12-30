"""Chat UI for the stock analyst. Run with: python app.py

Chat routing and the chat model live in agents/orchestrator.py. Stock reviews run through the
LangGraph graph in agents/review_report_graph.py; this file streams its progress to the UI.
"""
import queue
import threading
import time

import gradio as gr
from dotenv import load_dotenv
from langsmith import traceable

from agents.guardrail import DECLINE_MESSAGE, is_stock_related
from agents.orchestrator import CHAT_MODEL, _history_messages, route
from agents.review_report_graph import run_review
from tools.llm_utils import message_text
load_dotenv()


def _stream_review(symbol: str):
    """Run the graph in a thread and yield a status line every few seconds, then the report."""
    updates: queue.Queue = queue.Queue()
    started = time.time()

    def work() -> None:
        try:
            report = run_review(symbol, progress=lambda msg: updates.put(("progress", msg)))
        except Exception as exc:  # e.g. screener.in has no page for this symbol
            report = f"Could not analyse {symbol}: {exc}"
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


@traceable(name="chat_turn", run_type="chain")
def respond(message: str, history):
    """Chat reply for the UI. A review streams progress while the graph runs."""
    decision = route(message)
    if decision.get("intent") == "review":
        symbol = (decision.get("symbol") or "").strip().upper()
        if not symbol:
            yield "Which stock should I review? Give its NSE symbol, for example GALAPREC."
            return
        yield from _stream_review(symbol)
        return

    if not is_stock_related(message):
        yield DECLINE_MESSAGE
        return

    messages = _history_messages(history) + [("user", message)]
    yield message_text(CHAT_MODEL.invoke(messages).content)


demo = gr.ChatInterface(
    fn=respond,
    title="Stock Analyst",
    description="Ask a question, or ask for a review of a stock, for example: 'review GALAPREC'.",
)

if __name__ == "__main__":
    demo.launch()
