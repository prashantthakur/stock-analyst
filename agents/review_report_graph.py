"""The stock review as a LangGraph graph.

Wires the existing agents into a graph: fetch, then financial/risk/news in parallel, valuation
after financial, and a finish node that builds the report. app.py runs reviews through this graph.
Run it for a stock:
    python -m agents.review_report_graph AARTIPHARM
"""
import operator
import sys
from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from tools.financial_tools import get_company_data
from tools.llm_utils import message_text
from tools.news_tools import get_company_news, analyze_news_sentiment


@traceable(name="news_step", run_type="chain")
def _news(stock: str) -> list[dict]:
    """Recent headlines from Google News, each with its FinBERT sentiment."""
    items = get_company_news.invoke({"symbol": stock})
    return [s.model_dump(mode="json") for s in analyze_news_sentiment(items)]


MAX_ATTEMPTS = 2  # per agent node; flaky sources (screener.in, Google News) get one retry


class _ReviewInput(TypedDict):
    stock: str  # required: every node reads it


class ReviewState(_ReviewInput, total=False):
    # Each parallel branch writes only its own key, so no reducer is needed for these.
    financial: dict
    valuation: dict
    risk: dict
    news: List
    # Progress lines are appended from several nodes, so they need a reducer.
    progress: Annotated[List[str], operator.add]
    report: str


def build_review_graph(agents: Dict[str, Callable[[str], Any]], build_review: Callable[[str, dict], str]):
    """Build the graph.

    agents maps 'fetch', 'financial', 'valuation', 'risk' and 'news' to functions taking the stock
    symbol and returning a value. The real app passes the existing functions here; tests pass stubs.
    """

    def fetch(state: ReviewState) -> dict:
        agents["fetch"](state["stock"])  # warms the screener cache once, before the branches read it
        return {"progress": ["screener data fetched"]}

    def run(name: str):  # no Callable annotation: LangGraph needs a parameter named `state`
        def node(state: ReviewState) -> Dict[str, Any]:
            # Retry inside the node: a failure is retried, then recorded as data, not raised.
            # (LangGraph's RetryPolicy re-raises after its last attempt, which would fail the run.)
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    value = agents[name](state["stock"])
                    value = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
                    return {name: value, "progress": [f"{name} agent finished"]}
                except Exception as exc:
                    if attempt == MAX_ATTEMPTS:
                        return {name: {"error": str(exc)}, "progress": [f"{name} agent failed: {exc}"]}
                    print(f"{name} agent attempt {attempt} failed, retrying: {exc}", flush=True)
            raise AssertionError("unreachable")  # the loop always returns on its last attempt
        return node

    def finish(state: ReviewState) -> dict:
        results = {k: state.get(k, {}) for k in ("financial", "valuation", "risk", "news")}
        return {"report": build_review(state["stock"], results)}

    g = StateGraph(ReviewState)
    g.add_node("fetch", fetch)
    g.add_node("financial", run("financial"))
    g.add_node("valuation", run("valuation"))  # needs financial's output
    g.add_node("risk", run("risk"))
    g.add_node("news", run("news"))
    g.add_node("finish", finish)

    g.add_edge(START, "fetch")
    # Fan out: financial, risk and news start together after fetch.
    g.add_edge("fetch", "financial")
    g.add_edge("fetch", "risk")
    g.add_edge("fetch", "news")
    # valuation runs after financial; the join at finish waits for all branches.
    g.add_edge("financial", "valuation")
    g.add_edge(["valuation", "risk", "news"], "finish")
    g.add_edge("finish", END)
    return g.compile()


def existing_agents() -> tuple[Dict[str, Callable[[str], Any]], Callable[[str, dict], str]]:
    """The agents and report builder the app already uses, wired to the graph's signatures."""
    # Imported here so that importing this module does not load Ollama models or the network code.
    from tools.financial_tools import get_company_data
    from agents.financial_data_agent import run_llm_with_tools as financial_agent
    from agents.valuation_agent import valuation_analyis as valuation_agent
    from agents.risk_agent import risk_analyis as risk_agent
    from agents.review_report import build_review

    agents = {
        "fetch": get_company_data,
        "financial": lambda s: financial_agent(f"analyse the financial health of {s}", stock=s),
        "valuation": lambda s: valuation_agent(f"valuation of {s}", stock=s),
        "risk": lambda s: risk_agent(f"risks of {s}", stock=s),
        "news": lambda s: _news(s),
    }
    return agents, build_review


def run_review(stock: str, progress: Optional[Callable[[str], None]] = None) -> str:
    """Run the graph once for one stock and return the Markdown review.

    progress, if given, is called with a status line as each node finishes. The report comes
    from the finish node's update in the same stream, so the agents run only once.
    """
    agents, build_review = existing_agents()
    graph = build_review_graph(agents, build_review)
    report = ""
    for update in graph.stream({"stock": stock}, stream_mode="updates"):
        for node, change in update.items():
            for line in change.get("progress", []):
                if progress is not None:
                    progress(line)
            if node == "finish":
                report = change["report"]
    return report


if __name__ == "__main__":
    print(run_review(sys.argv[1] if len(sys.argv) > 1 else "AARTIPHARM", progress=print))
