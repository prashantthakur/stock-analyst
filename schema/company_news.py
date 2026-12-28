from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    """One news headline about a company."""

    title: str = Field(description="Headline text")
    source: Optional[str] = Field(default=None, description="Publisher name, e.g. 'Economic Times'")
    published: Optional[datetime] = Field(default=None, description="Publication time, or null")
    link: str = Field(description="URL of the article")


class NewsSentiment(NewsItem):
    """A headline with its FinBERT sentiment. Scores are probabilities that sum to about 1."""

    sentiment: Literal["positive", "negative", "neutral"] = Field(description="Most likely label")
    positive: float = Field(description="FinBERT probability of positive sentiment")
    negative: float = Field(description="FinBERT probability of negative sentiment")
    neutral: float = Field(description="Probability of neutral sentiment")
    method: str = Field(default="finbert", description="Which model scored it: finbert or ollama")
