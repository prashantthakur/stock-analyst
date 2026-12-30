import re
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Optional

import requests
from langchain_core.tools import tool

import json

from langchain_ollama import ChatOllama

from schema.company_news import NewsItem, NewsSentiment
from tools.llm_utils import message_text
from tools.financial_tools import clean_symbol, get_company_data
from config import (
    FINBERT_MODEL, GOOGLE_NEWS_CEID, LLAMA_MODEL, SENTIMENT_BACKEND, GOOGLE_NEWS_LANGUAGE, GOOGLE_NEWS_REGION, GOOGLE_NEWS_RSS_URL,
    NEWS_MAX_ITEMS, NEWS_USER_AGENT, REQUEST_TIMEOUT_SECONDS,
)
from tools.call_log import logged
from langsmith import traceable

GOOGLE_NEWS_RSS = GOOGLE_NEWS_RSS_URL
HEADERS = {"User-Agent": NEWS_USER_AGENT}


def _parse_pub_date(text: Optional[str]) -> Optional[datetime]:
    if not text:
        return None
    try:
        return parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None


def _parse_news_feed(xml_text: str, max_items: int = NEWS_MAX_ITEMS) -> list[NewsItem]:
    """Read the items of a Google News RSS feed into NewsItem models, in feed order."""
    root = ET.fromstring(xml_text)
    items = []
    for item in root.iter("item"):
        if len(items) >= max_items:
            break
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not title or not link:
            continue
        source_el = item.find("source")
        source = source_el.text.strip() if source_el is not None and source_el.text else None
        items.append(NewsItem(
            title=title,
            source=source,
            published=_parse_pub_date(item.findtext("pubDate")),
            link=link,
        ))
    return items


def fetch_news_feed(query: str, max_items: int = NEWS_MAX_ITEMS) -> list[NewsItem]:
    """Search Google News and return the matching headlines."""
    response = requests.get(
        GOOGLE_NEWS_RSS,
        params={"q": query, "hl": GOOGLE_NEWS_LANGUAGE, "gl": GOOGLE_NEWS_REGION, "ceid": GOOGLE_NEWS_CEID},
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return _parse_news_feed(response.text, max_items)


_NAME_SUFFIXES = re.compile(r"\s+(ltd|limited|pvt|private)\.?$", re.IGNORECASE)


def build_news_query(symbol: str, company_name: Optional[str]) -> str:
    """Headlines name the company, rarely the ticker, so search both.
    Example: "Gala Precision Engineering" OR GALAPREC"""
    sym = clean_symbol(symbol)
    if not company_name:
        return f"{sym} stock"
    name = _NAME_SUFFIXES.sub("", company_name.strip())
    return f'"{name}" OR {sym}'


@tool
@logged
def get_company_news(symbol: str, max_items: int = NEWS_MAX_ITEMS) -> list[NewsItem]:
    """
    For a given stock/script fetch recent news headlines (title, source, time, link)
    from Google News, newest first.
    """
    print(f"Fetching news for symbol {symbol}")
    company_name = get_company_data(symbol).get("company_name")
    return fetch_news_feed(build_news_query(symbol, company_name), max_items)


_finbert_pipeline = None  # loaded on first use: the model download is large


def _get_finbert():
    """FinBERT text classifier. The first call downloads the model from Hugging Face."""
    global _finbert_pipeline
    if _finbert_pipeline is None:
        from transformers import pipeline
        _finbert_pipeline = pipeline("text-classification", model=FINBERT_MODEL, top_k=None)
    return _finbert_pipeline


_OLLAMA_SENTIMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
                    "positive": {"type": "number"},
                    "negative": {"type": "number"},
                    "neutral": {"type": "number"},
                },
                "required": ["index", "sentiment", "positive", "negative", "neutral"],
            },
        },
    },
    "required": ["results"],
}
_SENTIMENT_PROMPT = (
    "You classify financial news headlines about a listed company by their likely effect on the "
    "company's business and share price. For each numbered headline return its index, a sentiment "
    "of positive, negative or neutral, and three probabilities (positive, negative, neutral) that "
    "sum to 1. Use neutral when the headline has no clear effect."
)


def _classify_with_ollama(items: list[NewsItem]) -> list[NewsSentiment]:
    """Classify all headlines in one local Ollama call, constrained to a JSON shape."""
    llm = ChatOllama(model=LLAMA_MODEL, format=_OLLAMA_SENTIMENT_SCHEMA)
    numbered = "\n".join(f"{i}. {item.title}" for i, item in enumerate(items))
    reply = llm.invoke([("system", _SENTIMENT_PROMPT), ("human", numbered)])
    data = json.loads(message_text(reply.content))
    by_index = {r["index"]: r for r in data.get("results", [])}

    results, missing = [], 0
    for i, item in enumerate(items):
        r = by_index.get(i)
        if r is None:
            missing += 1  # the model skipped this headline: record it as neutral with no evidence
            scores = {"positive": 0.0, "negative": 0.0, "neutral": 1.0}
            label = "neutral"
        else:
            scores = {k: float(r[k]) for k in ("positive", "negative", "neutral")}
            label = r["sentiment"]
        results.append(NewsSentiment(
            **item.model_dump(), sentiment=label, method="ollama",
            positive=scores["positive"], negative=scores["negative"], neutral=scores["neutral"],
        ))
    if missing:
        print(f"Ollama skipped {missing} of {len(items)} headlines; they were recorded as neutral")
    return results


def _classify_with_finbert(items: list[NewsItem]) -> list[NewsSentiment]:
    classifier = _get_finbert()
    outputs = classifier([item.title for item in items], batch_size=16, truncation=True)
    results = []
    for item, scores in zip(items, outputs):
        probs = {entry["label"].lower(): float(entry["score"]) for entry in scores}
        label = max(probs, key=probs.get)
        results.append(NewsSentiment(
            **item.model_dump(), sentiment=label, method="finbert",
            positive=probs.get("positive", 0.0),
            negative=probs.get("negative", 0.0),
            neutral=probs.get("neutral", 0.0),
        ))
    return results


# Traced so the sentiment step shows its headlines and per-headline labels in LangSmith.
@traceable(name="analyze_news_sentiment", run_type="chain")
def analyze_news_sentiment(items: list[NewsItem]) -> list[NewsSentiment]:
    """Score each headline. SENTIMENT_BACKEND picks the model: 'ollama' (local LLM, default)
    or 'finbert'. Each result records which method scored it."""
    if not items:
        return []
    if SENTIMENT_BACKEND == "finbert":
        return _classify_with_finbert(items)
    return _classify_with_ollama(items)


@tool
@logged
def analyze_sentiment(news: list[NewsItem]) -> list[NewsSentiment]:
    """
    Given news items (from get_company_news), return each headline with its FinBERT
    sentiment: positive, negative or neutral, plus the probability of each.
    """
    return analyze_news_sentiment(news)
