"""Leakage-aware market and sentiment feature engineering for CWT."""
from __future__ import annotations

from typing import Any
import re

import numpy as np
import pandas as pd

from sentiment.analyzer import analyze_sentiment

MARKET_FEATURE_COLUMNS = [
    "return_1d",
    "return_3d",
    "return_5d",
    "volatility_5d",
    "volume_change",
    "price_vs_ma5",
]

# Keep the original public name for compatibility with the market-only model/tests.
FEATURE_COLUMNS = MARKET_FEATURE_COLUMNS

SENTIMENT_FEATURE_COLUMNS = [
    "social_sentiment_3d",
    "social_mentions_3d",
    "social_source_count_3d",
    "news_sentiment_3d",
    "news_items_3d",
    "combined_sentiment_3d",
    "sentiment_available_3d",
]

MODEL_FEATURE_COLUMNS = MARKET_FEATURE_COLUMNS + SENTIMENT_FEATURE_COLUMNS
SENTIMENT_LOOKBACK_DAYS = 3

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build market-only daily features and next-trading-day return target.

    The latest row is retained with a null target so it can be used for the
    next-period forecast. Earlier rows without sufficient market history are
    removed as before.
    """
    required = {"ticker", "timestamp_utc", "close", "volume"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    frames = []
    for ticker, group in data.groupby("ticker"):
        group = group.copy()
        group["ticker"] = str(ticker).upper().strip()
        group["timestamp_utc"] = pd.to_datetime(
            group["timestamp_utc"], utc=True, errors="coerce"
        )
        group = group.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc")
        group["close"] = pd.to_numeric(group["close"], errors="coerce")
        group["volume"] = pd.to_numeric(group["volume"], errors="coerce")
        close = group["close"]
        daily_return = close.pct_change()

        group["return_1d"] = daily_return
        group["return_3d"] = close.pct_change(3)
        group["return_5d"] = close.pct_change(5)
        group["volatility_5d"] = daily_return.rolling(5, min_periods=5).std()
        group["volume_change"] = group["volume"].pct_change()
        group["price_vs_ma5"] = (close / close.rolling(5, min_periods=5).mean()) - 1
        group["target_return"] = daily_return.shift(-1)
        group["target_timestamp_utc"] = group["timestamp_utc"].shift(-1)
        frames.append(group)

    if not frames:
        raise ValueError("No usable market-price rows were supplied")

    result = pd.concat(frames, ignore_index=True)
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=MARKET_FEATURE_COLUMNS)
    return result.sort_values(["ticker", "timestamp_utc"]).reset_index(drop=True)


def _text_value(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    value = str(value).strip()
    return "" if value.lower() in {"nan", "none", "null"} else value


def _social_event_frame(social: pd.DataFrame | None) -> pd.DataFrame:
    columns = ["ticker", "timestamp_utc", "source", "sentiment_score"]
    if social is None or social.empty:
        return pd.DataFrame(columns=columns)

    work = social.copy()
    required = {"ticker", "timestamp_utc"}
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"Social sentiment data is missing columns: {sorted(missing)}")

    work["ticker"] = work["ticker"].astype(str).str.upper().str.strip()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True, errors="coerce")
    work = work.dropna(subset=["ticker", "timestamp_utc"])
    if "source" not in work.columns:
        work["source"] = "UNKNOWN"
    work["source"] = work["source"].fillna("UNKNOWN").astype(str).str.upper()

    scores = pd.to_numeric(work.get("sentiment_score", pd.Series(np.nan, index=work.index)), errors="coerce")
    missing_score = scores.isna()
    if missing_score.any():
        text_col = "sentiment_text" if "sentiment_text" in work.columns else "text"
        if text_col not in work.columns:
            work[text_col] = ""
        computed = work[text_col].apply(lambda value: analyze_sentiment(_text_value(value))["sentiment_score"])
        scores = scores.where(~missing_score, computed)
    work["sentiment_score"] = pd.to_numeric(scores, errors="coerce").fillna(0.0).clip(-1.0, 1.0)
    return work[columns].sort_values("timestamp_utc").reset_index(drop=True)


def _news_event_frame(news: pd.DataFrame | None) -> pd.DataFrame:
    columns = ["ticker", "timestamp_utc", "sentiment_score"]
    if news is None or news.empty:
        return pd.DataFrame(columns=columns)

    work = news.copy()
    required = {"ticker", "published_at_utc"}
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"Exa news data is missing columns: {sorted(missing)}")

    work["ticker"] = work["ticker"].astype(str).str.upper().str.strip()
    work["timestamp_utc"] = pd.to_datetime(work["published_at_utc"], utc=True, errors="coerce")
    work = work.dropna(subset=["ticker", "timestamp_utc"])

    # Exa sometimes supplies a date without a clock time. Treat such an item
    # as available only at the end of that UTC date, preventing same-day
    # close-time look-ahead when the precise publication time is unknown.
    precision = work.get("published_precision", pd.Series("", index=work.index)).fillna("").astype(str).str.lower()
    raw_dates = work.get("published_date_raw", work["published_at_utc"]).fillna("").astype(str).str.strip()
    date_only = precision.eq("date") | raw_dates.str.match(_DATE_ONLY_RE)
    if date_only.any():
        work.loc[date_only, "timestamp_utc"] = (
            work.loc[date_only, "timestamp_utc"].dt.floor("D")
            + pd.Timedelta(days=1)
            - pd.Timedelta(microseconds=1)
        )

    def score_row(row: pd.Series) -> float:
        parts = [_text_value(row.get("title")), _text_value(row.get("text")), _text_value(row.get("highlights"))]
        text = " ".join(part for part in parts if part)
        return float(analyze_sentiment(text)["sentiment_score"])

    work["sentiment_score"] = work.apply(score_row, axis=1).clip(-1.0, 1.0)
    return work[columns].sort_values("timestamp_utc").reset_index(drop=True)


def prepare_sentiment_events(
    social: pd.DataFrame | None,
    news: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize collected social/news rows into timestamped score events."""
    return _social_event_frame(social), _news_event_frame(news)


def summarize_sentiment_asof(
    ticker: str,
    as_of: Any,
    social_events: pd.DataFrame,
    news_events: pd.DataFrame,
    lookback_days: int = SENTIMENT_LOOKBACK_DAYS,
) -> dict[str, float]:
    """Aggregate ticker sentiment using only events known by ``as_of``.

    Social sentiment is source-balanced: calculate each source's mean first,
    then average the source means. News sentiment is the mean of relevant
    dated Exa items. Events after ``as_of`` are never used.
    """
    point = pd.to_datetime(as_of, utc=True, errors="coerce")
    if pd.isna(point):
        raise ValueError("as_of must be a valid timezone-aware timestamp")
    ticker = str(ticker).upper().strip()
    start = point - pd.Timedelta(days=max(1, int(lookback_days)))

    social_rows = social_events[
        (social_events["ticker"] == ticker)
        & (social_events["timestamp_utc"] <= point)
        & (social_events["timestamp_utc"] > start)
    ]
    if social_rows.empty:
        social_score = 0.0
        social_count = 0
        social_sources = 0
    else:
        source_means = social_rows.groupby("source", dropna=False)["sentiment_score"].mean()
        social_score = float(source_means.mean()) if not source_means.empty else 0.0
        social_count = int(len(social_rows))
        social_sources = int(social_rows["source"].nunique(dropna=False))

    news_rows = news_events[
        (news_events["ticker"] == ticker)
        & (news_events["timestamp_utc"] <= point)
        & (news_events["timestamp_utc"] > start)
    ]
    news_score = float(news_rows["sentiment_score"].mean()) if not news_rows.empty else 0.0
    news_count = int(len(news_rows))

    available_scores = []
    if social_count:
        available_scores.append(social_score)
    if news_count:
        available_scores.append(news_score)
    combined = float(np.mean(available_scores)) if available_scores else 0.0

    return {
        "social_sentiment_3d": social_score,
        "social_mentions_3d": float(np.log1p(social_count)),
        "social_source_count_3d": float(social_sources),
        "news_sentiment_3d": news_score,
        "news_items_3d": float(np.log1p(news_count)),
        "combined_sentiment_3d": combined,
        "sentiment_available_3d": float(bool(available_scores)),
    }


def attach_sentiment_features(
    market_features: pd.DataFrame,
    social: pd.DataFrame | None,
    news: pd.DataFrame | None,
    lookback_days: int = SENTIMENT_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Attach trailing sentiment features to each bar using strict as-of joins."""
    social_events, news_events = prepare_sentiment_events(social, news)
    result = market_features.copy()
    result["timestamp_utc"] = pd.to_datetime(result["timestamp_utc"], utc=True, errors="coerce")
    feature_rows = []
    for row in result.itertuples(index=False):
        feature_rows.append(
            summarize_sentiment_asof(
                row.ticker, row.timestamp_utc, social_events, news_events, lookback_days
            )
        )
    sentiment_frame = pd.DataFrame(feature_rows, index=result.index)
    for column in SENTIMENT_FEATURE_COLUMNS:
        result[column] = pd.to_numeric(sentiment_frame[column], errors="coerce").fillna(0.0)
    result["bar_date_utc"] = result["timestamp_utc"].dt.strftime("%Y-%m-%d")
    return result


def sentiment_collection_start(
    social: pd.DataFrame | None,
    news: pd.DataFrame | None,
) -> pd.Timestamp:
    """Earliest observed event date; earlier bars have no collected sentiment history."""
    social_events, news_events = prepare_sentiment_events(social, news)
    timestamps = []
    if not social_events.empty:
        timestamps.extend(social_events["timestamp_utc"].tolist())
    if not news_events.empty:
        timestamps.extend(news_events["timestamp_utc"].tolist())
    if not timestamps:
        raise ValueError("No valid dated social or Exa sentiment records were supplied")
    return min(timestamps).floor("D")
