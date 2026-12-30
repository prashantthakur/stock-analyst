# Stock Analyst

A local, chat-based fundamental analyst for Indian listed companies (NSE symbols). Ask it for a review of a stock, for example `review GALAPREC`, and it gathers financials, valuation, shareholding, risk flags and news, then writes a Markdown report with a rating.

Everything runs on your machine. The language model is served by [Ollama](https://ollama.com), and the financial data comes from [screener.in](https://www.screener.in), Google News and DuckDuckGo.

> This project is for educational purposes only. It is not financial advice.

## Features

- **Chat UI** built with Gradio. Ordinary questions get a short answer from the local model. Review requests run the full analysis and stream progress while the agents work.
- **Financial health**: revenue, profit, EPS, net worth, borrowings, operating and free cash flow, ROE and ROCE, year on year, with a verdict per year.
- **Valuation**: a DCF estimate of intrinsic value per share, compared with the current price, plus a peer P/E comparison.
- **Risk**: flags for high debt to equity, negative free cash flow, weak cash conversion (CFO/EBITDA), low ROE, and shareholding changes (promoter buying or selling).
- **News sentiment**: recent Google News headlines, each labelled positive, negative or neutral by Ollama or FinBERT.
- **Rating**: computed in code from the numbers, not written by the model. The rating combines the valuation verdict with the risk verdict (for example `STRONG SELL`, `HOLD`, `BUY`).
- **Caching**: screener.in pages and per-stock results are saved as JSON in `cache/`.

## How it works

```mermaid
flowchart TD
    User([User message]) --> App["app.py: respond"]
    App --> Route{"orchestrator.route: local LLM"}
    Route -->|chat| Guard{"guardrail: stock-related?"}
    Guard -->|yes| Chat["CHAT_MODEL reply"]
    Guard -->|no| Decline["Polite decline, suggests a review"]
    Route -->|review with symbol| Review["run_review in worker thread"]
    Route -->|review, no symbol| Ask["Ask which stock"]

    Review --> Fetch["fetch: screener.in data"]
    Fetch --> Financial["financial agent"]
    Fetch --> Risk["risk agent"]
    Fetch --> News["news agent: Google News + sentiment"]
    Financial --> Valuation["valuation agent"]
    Valuation --> Finish["finish: build_review"]
    Risk --> Finish
    News --> Finish
    Finish --> Report(["Markdown report"])

    Chat --> Out(["Shown in chat"])
    Report --> Out
    Ask --> Out
    Decline --> Out
```

The review runs as a LangGraph graph in `agents/review_report_graph.py`. `financial`, `risk` and `news` run in parallel after `fetch`. `valuation` waits for `financial`, and `finish` waits for all three branches. Each agent gets one retry on failure. If it still fails, the error is recorded in the report and the other branches continue.

### End-to-end flow

From the user's message to the reply, including the guardrail and the review graph:

```mermaid
flowchart TD
    Start([Start: user sends a message]) --> App["app.py: respond"]
    App --> Route{"orchestrator.route: local LLM"}
    Route -->|review, with symbol| Stream["_stream_review: worker thread and queue"]
    Route -->|review, no symbol| AskSymbol["Reply: which stock?"]
    Route -->|chat| Guard{"guardrail.is_stock_related"}
    Guard -->|no| Decline["Reply: polite decline with review suggestion"]
    Guard -->|yes| Chat["CHAT_MODEL reply"]

    Stream --> Graph
    subgraph Graph["review_report_graph: LangGraph"]
        direction TB
        Fetch["fetch: get_company_data"] --> Financial["financial agent"]
        Fetch --> Risk["risk agent"]
        Fetch --> News["news agent"]
        Financial --> Valuation["valuation agent"]
        Valuation --> Finish["finish: build_review"]
        Risk --> Finish
        News --> Finish
    end

    Graph --> Report(["Markdown report"])
    Chat --> Done([End: reply shown in chat])
    Report --> Done
    AskSymbol --> Done
    Decline --> Done
```

### LangGraph trace

`run_review` streams the graph with `stream_mode="updates"`, so each node reports as it finishes. Output from a stub run (stub agents, so the numbers are not real), one line per node:

```
NODE fetch      keys: progress                 progress: screener data fetched
NODE financial  keys: financial, progress      progress: financial agent finished
NODE news       keys: news, progress           progress: news agent finished
NODE risk       keys: risk, progress           progress: risk agent finished
NODE valuation  keys: valuation, progress      progress: valuation agent finished
NODE finish     keys: report                   (Markdown report)
```

`financial`, `risk` and `news` finish in any order, because they run in parallel. `valuation` always comes after `financial`, and `finish` always comes last.

With LangSmith tracing on, each chat turn appears as one trace: `chat_turn`, then `route`, then `scope_check` for chat messages, or the review run for reviews. The review nodes appear underneath it, along with the agent steps the code names: `news_step`, `financial_agent`, `build_financial_health` and `build_review`. The tracer needs one destination. If both a project and a `LANGSMITH_AGENT_ID` address are set, LangSmith reports an error and traces nothing, so keep only one of them.

### ReviewState and progress

The graph passes one state dict through every node. Each node returns only the keys it sets:

| Key | Written by | Type | Meaning |
|---|---|---|---|
| `stock` | input | `str` | NSE symbol for the review |
| `financial` | `financial` | `dict` | Financial health report, or `{"error": ...}` |
| `valuation` | `valuation` | `dict` | DCF and peer valuation, or `{"error": ...}` |
| `risk` | `risk` | `dict` | Shareholding and risk data, or `{"error": ...}` |
| `news` | `news` | `list` | Headlines with sentiment, or `{"error": ...}` |
| `progress` | every agent node | `list[str]`, appended | Status lines shown to the user |
| `report` | `finish` | `str` | Final Markdown review |

Lines in `progress` that reach the user (the chat shows each one prefixed with `- `, with an elapsed-time counter):

| Node | Progress line |
|---|---|
| `fetch` | `screener data fetched` |
| `financial`, `valuation`, `risk`, `news` | `<name> agent finished`, or `<name> agent failed: <error>` |

Each agent gets one retry. The console shows `<name> agent attempt 1 failed, retrying: <error>` for the first failure. This line is printed, not added to `progress`.

Key modules:

| Path | Purpose |
|---|---|
| `app.py` | Gradio chat UI. Streams review progress from the graph. |
| `config.py` | All settings, read from `.env` with defaults. |
| `agents/orchestrator.py` | Chat routing: decides review or chat, and the chat model. |
| `agents/guardrail.py` | Scope guardrail: chat messages not about stocks get a polite decline and a suggested review. |
| `agents/review_report_graph.py` | LangGraph graph that runs the review agents and builds the report. |
| `agents/financial_data_agent.py` | Builds the financial health report and the LLM's verdicts. |
| `agents/valuation_agent.py` | DCF and peer valuation. |
| `agents/risk_agent.py` | Risk data and risk flags. |
| `agents/news_sentiment_agent.py` | Standalone news sentiment agent (not used by the orchestrator). |
| `agents/review_report.py` | Turns agent results into the final Markdown review. Verdict rules live here. |
| `tools/financial_tools.py` | Scrapes and parses screener.in (profit and loss, balance sheet, cash flow, ratios, peers). |
| `tools/valuation_tool.py` | DCF maths and peer metrics. |
| `tools/risk_analysis_tools.py` | Shareholding pattern and risk metrics. |
| `tools/news_tools.py` | Google News RSS fetch and sentiment (Ollama or FinBERT). |
| `tools/web_search_tools.py` | DuckDuckGo search tool, capped per run. |
| `tools/call_log.py` | Logs tool calls. |
| `schema/` | Pydantic models for every data structure. |
| `health_map.py` | Builds a batch map of financial health for several symbols. |

## Requirements

- Python 3.12 or newer (the bundled `__pycache__` files are from CPython 3.12)
- [Ollama](https://ollama.com) running locally, with a model pulled. The default is `llama3.1:8b`.
- Internet access for screener.in, Google News and DuckDuckGo
- Developed on Windows. `truststore` lets HTTPS work behind a corporate proxy that re-signs traffic.

## Setup

1. Pull the model and start Ollama:

   ```powershell
   ollama pull llama3.1:8b
   ollama serve
   ```

2. Create a virtual environment and install the dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   `torch` and `transformers` are large. They are only needed when `SENTIMENT_BACKEND=finbert`.

3. Create a `.env` file in the project root. Every key is optional, and any key you leave out uses the default in `config.py`. A minimal example:

   ```ini
   LLAMA_MODEL=llama3.1:8b
   SENTIMENT_BACKEND=ollama
   DCF_DISCOUNT_RATE_PCT=12
   DCF_GROWTH_RATE_PCT=10
   DCF_TERMINAL_GROWTH_PCT=5
   ```

## Running

Start the chat UI:

```powershell
python app.py
```

Gradio prints a local URL, usually http://127.0.0.1:7860. Then try:

- `review GALAPREC`: runs the full analysis and returns the report
- `what is a P/E ratio?`: a plain chat answer

To run the review from the command line, which prints the report, without the UI:

```powershell
python -m agents.review_report_graph GALAPREC
```

To build a financial health map for several symbols, edit the list at the bottom of `health_map.py` and run:

```powershell
python health_map.py
```

## Configuration

The main settings. The full list with defaults is in [config.py](config.py).

| Setting | Default | Meaning |
|---|---|---|
| `LLAMA_MODEL` | `llama3.1:8b` | Ollama model used for routing, chat and verdicts |
| `MAX_TOOL_ROUNDS` | `10` | Maximum tool-call rounds for the financial agent |
| `SENTIMENT_BACKEND` | `ollama` | `ollama` (local LLM) or `finbert` |
| `FINBERT_MODEL` | `ProsusAI/finbert` | Hugging Face model or local folder, used with `finbert` |
| `NEWS_MAX_ITEMS` | `10` | Headlines per stock |
| `SEARCH_MAX_CALLS` | `10` | Web searches allowed per agent run |
| `PEER_COUNT` | `10` | Peers used in the P/E comparison |
| `MAX_YEARS` | `5` | Years of history read from screener.in |
| `DCF_BASE_YEARS` | `5` | Years of free cash flow averaged for the DCF base |
| `DCF_PROJECTION_YEARS` | `5` | Explicit forecast years |
| `DCF_GROWTH_RATE_PCT` | `10` | Free cash flow growth during the forecast |
| `DCF_TERMINAL_GROWTH_PCT` | `5` | Growth after the forecast |
| `DCF_DISCOUNT_RATE_PCT` | `12` | Required return (WACC proxy) |
| `REQUEST_TIMEOUT_SECONDS` | `15` | HTTP timeout |
| `CACHE_DIR` | `cache/` | Where screener.in data and results are cached |
| `REPORT_DIR` | `../report` | Report folder setting from `config.py` (default is one level above the project) |

Relative paths in `.env` are resolved from the project root.

### LangSmith tracing (optional)

The agents are decorated with LangSmith `@traceable`. Set `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT` in `.env` to send traces to LangSmith. Leave tracing off to run fully offline apart from the data sources.

## Output

A review is a Markdown document with these sections:

1. **Investment verdict**: valuation verdict, risk verdict, rating, sentiment, intrinsic value, current price, premium over DCF value
2. **Financials (year on year)**: table with revenue change and a verdict for each year
3. **Valuation and peers**: DCF and P/E figures, with a peer table
4. **Shareholding pattern**: promoter, FII, DII and public holding by period
5. **Risk factors**: triggered risk flags
6. **News and sentiment**: headlines with labels

Verdict rules (in `agents/review_report.py`):

- **Valuation**: premium over DCF value above +30% is `SIGNIFICANTLY OVERVALUED`, above +10% is `OVERVALUED`, between -10% and +10% is `FAIRLY VALUED`, and below -30% is `SIGNIFICANTLY UNDERVALUED`.
- **Risk**: 0 flags is `LOW`, 1 is `MODERATE`, 2 is `ELEVATED`, 3 or more is `HIGH`.
- **Rating**: an overvalued stock with high risk is `STRONG SELL`, and without high risk `SELL`. A fairly valued stock is `HOLD`. An undervalued stock is `BUY` (or `STRONG BUY` if significantly undervalued), unless risk is high, in which case it is `HOLD`.

The DCF is a rough estimate driven by the `DCF_*` settings. Change those settings and the verdicts change with them.

## Project layout

```
stock-analyst/
├── app.py                 Gradio chat UI
├── config.py              Settings loaded from .env
├── health_map.py          Batch financial health map
├── requirements.txt
├── agents/                LLM agents and orchestrator
├── tools/                 Scrapers, parsers, valuation, risk, news and search tools
├── schema/                Pydantic data models
├── cache/                 Cached screener.in data and agent results (JSON)
├── report/                Generated reports (CSV)
└── businessneed.txt       Sample output brief
```

## Disclaimer

The output is generated by a local language model and simple formulas applied to scraped public data. It can be wrong or out of date. Do not use it as the only basis for an investment decision.
