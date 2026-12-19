"""News sentiment: GDELT headlines scored with FinBERT. Live-only.

Why live-only: GDELT's DOC 2.0 API returns article lists for roughly the last
three months only, so there is no free headline history long enough for a
2012+ walk-forward backtest. Using a feature in the backtest that only exists
for the last few months would mean either training on a tiny window or quietly
back-filling, and both would make the backtest dishonest. So headlines are
collected every day from the first live run, stored append-only, and the
feature is kept out of every model until enough history exists to test it
with the same walk-forward rules as everything else.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

import pandas as pd

from alpha_ledger.data.http import get_text

log = logging.getLogger(__name__)

GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
NEWS_COLUMNS = [
    "collected_utc",
    "as_of_date",
    "ticker",
    "n_headlines",
    "mean_sentiment",
    "pos_share",
    "neg_share",
    "model",
]


def fetch_headlines(
    query: str, end_utc: datetime, hours: int = 24, max_records: int = 50
) -> list[dict]:
    """English headlines matching ``query`` in the ``hours`` before ``end_utc``."""
    start = end_utc - timedelta(hours=hours)
    params = {
        "query": f"{query} sourcelang:english",
        "mode": "artlist",
        "format": "json",
        "maxrecords": str(max_records),
        "sort": "datedesc",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end_utc.strftime("%Y%m%d%H%M%S"),
    }
    text = get_text(GDELT_DOC, params=params, timeout=30, retries=2)
    try:
        return json.loads(text).get("articles", [])
    except json.JSONDecodeError:  # GDELT returns plain text on bad queries
        log.warning("GDELT non-JSON reply for %s: %s", query, text[:120])
        return []


class FinBert:
    """Thin CPU wrapper around a Hugging Face FinBERT model."""

    def __init__(self, model_name: str = "ProsusAI/finbert"):
        from transformers import pipeline

        self.name = model_name
        self.pipe = pipeline("text-classification", model=model_name, device=-1, top_k=None)

    def score(self, texts: list[str]) -> pd.DataFrame:
        if not texts:
            return pd.DataFrame(columns=["positive", "negative", "neutral"])
        out = self.pipe(texts, truncation=True, batch_size=16)
        rows = [{d["label"].lower(): d["score"] for d in r} for r in out]
        return pd.DataFrame(rows).reindex(columns=["positive", "negative", "neutral"]).fillna(0.0)


def summarise(scores: pd.DataFrame) -> dict:
    if scores.empty:
        return {"n_headlines": 0, "mean_sentiment": 0.0, "pos_share": 0.0, "neg_share": 0.0}
    net = scores["positive"] - scores["negative"]
    label = scores.idxmax(axis=1)
    return {
        "n_headlines": len(scores),
        "mean_sentiment": float(net.mean()),
        "pos_share": float((label == "positive").mean()),
        "neg_share": float((label == "negative").mean()),
    }


def collect_daily(
    as_of_date: pd.Timestamp,
    query_names: dict[str, str],
    model: FinBert,
    end_utc: datetime | None = None,
    max_records: int = 50,
) -> pd.DataFrame:
    """One row per ticker of headline sentiment for the 24h ending at ``end_utc``."""
    end_utc = end_utc or datetime.now(UTC)
    rows = []
    for ticker, q in query_names.items():
        try:
            arts = fetch_headlines(q, end_utc, max_records=max_records)
        except RuntimeError as e:
            log.warning("news fetch failed for %s: %s", ticker, e)
            arts = []
        titles = list(dict.fromkeys(a.get("title", "").strip() for a in arts if a.get("title")))
        rows.append(
            {
                "collected_utc": end_utc.isoformat(timespec="seconds"),
                "as_of_date": pd.Timestamp(as_of_date).strftime("%Y-%m-%d"),
                "ticker": ticker,
                **summarise(model.score(titles)),
                "model": model.name,
            }
        )
    return pd.DataFrame(rows, columns=NEWS_COLUMNS)
