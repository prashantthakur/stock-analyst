"""Web search the LLM can call when Google News does not have enough.

Uses DuckDuckGo through the ddgs package: no API key, but unofficial, so it can
rate-limit or change without notice. Every call counts against SEARCH_MAX_CALLS for the
current agent run; reset_search_budget() starts a new run.
"""
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool

from config import SEARCH_MAX_CALLS, SEARCH_RESULTS_PER_CALL
from tools.call_log import logged


class SearchBudget:
    """Counts searches in one agent run and refuses more than the limit."""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0

    def reset(self) -> None:
        self.used = 0

    def take(self) -> bool:
        """Use one search. Returns False when the limit is already reached."""
        if self.used >= self.limit:
            return False
        self.used += 1
        return True


search_budget = SearchBudget(SEARCH_MAX_CALLS)


def reset_search_budget() -> None:
    """Call at the start of each agent run."""
    search_budget.reset()


def search_web(query: str, max_results: int = SEARCH_RESULTS_PER_CALL) -> list[dict]:
    """Search DuckDuckGo and return title, url and description for each result."""
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results)
    except DDGSException as exc:  # no hits, or DuckDuckGo rate-limited this request
        print(f"Web search returned nothing for {query!r}: {exc}")
        return []
    return [
        {"title": r.get("title", ""), "url": r.get("href", ""), "description": r.get("body", "")}
        for r in results[:max_results]
    ]


@tool
@logged
def web_search(query: str) -> list[dict] | str:
    """
    Search the web for a query (for example a company name plus 'news' or 'results')
    when the news feed does not have what is needed. Returns title, url and description.
    Limited to a few searches per run.
    """
    if not search_budget.take():
        return (f"Search limit of {search_budget.limit} reached for this run. "
                "Answer with the information already gathered.")
    print(f"Web search ({search_budget.used}/{search_budget.limit}): {query}")
    return search_web(query)
