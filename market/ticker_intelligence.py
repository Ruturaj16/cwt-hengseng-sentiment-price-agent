"""Build per-ticker intelligence from collected social, Exa news and prices.

Requirement 2 fields: ticker/name/current price, sentiment/direction,
position availability, and recent support/resistance levels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd

from assets import get_all_assets
from sentiment.analyzer import analyze_sentiment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PRICE_FILE = RAW_DIR / "market_prices.csv"
SOCIAL_FILE = RAW_DIR / "social_posts_price_aligned.csv"
OUTPUT_FILE = PROCESSED_DIR / "ticker_intelligence.csv"


def _latest_news_file(raw_dir: Path = RAW_DIR) -> Path | None:
    files = sorted(raw_dir.glob("exa_news_*.csv"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def _read_csv(path: str | Path | None, required: set[str], label: str) -> pd.DataFrame:
    if path is None:
        raise FileNotFoundError(f"{label} file was not found")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} file is missing columns: {sorted(missing)}")
    return frame


def _score_text(value: Any) -> tuple[float | None, float]:
    if value is None or pd.isna(value) or not str(value).strip():
        return None, 0.0
    result = analyze_sentiment(str(value))
    return float(result["sentiment_score"]), float(result.get("confidence", 0.0))


def _source_balanced_social_score(posts: pd.DataFrame) -> tuple[float | None, float, str]:
    """Average source-level means so a high-volume source does not dominate."""
    if posts.empty:
        return None, 0.0, "None observed"
    work = posts.copy()
    text_col = "sentiment_text" if "sentiment_text" in work.columns else "text"
    if text_col not in work.columns:
        return None, 0.0, "None observed"
    work["_score"] = work[text_col].apply(lambda v: _score_text(v)[0])
    work["_confidence"] = work[text_col].apply(lambda v: _score_text(v)[1])
    work = work.dropna(subset=["_score"])
    if work.empty:
        source_names = sorted(posts.get("source", pd.Series(dtype=str)).dropna().astype(str).unique())
        return None, 0.0, ", ".join(source_names) if source_names else "None observed"
    if "source" not in work.columns:
        work["source"] = "UNKNOWN"
    source_means = work.groupby("source", dropna=False)["_score"].mean()
    sources = ", ".join(sorted(str(v) for v in source_means.index))
    confidence = float(work["_confidence"].mean()) if len(work) else 0.0
    return float(source_means.mean()), confidence, sources


def _news_score(news: pd.DataFrame) -> tuple[float | None, float]:
    if news.empty:
        return None, 0.0
    text_parts = []
    for col in ("title", "text"):
        if col in news.columns:
            text_parts.append(news[col].fillna("").astype(str))
    if not text_parts:
        return None, 0.0
    combined = text_parts[0]
    for part in text_parts[1:]:
        combined = combined + " " + part
    scored = combined.apply(_score_text)
    valid = [(score, confidence) for score, confidence in scored if score is not None]
    if not valid:
        return None, 0.0
    return (sum(x[0] for x in valid) / len(valid), sum(x[1] for x in valid) / len(valid))


def _direction(score: float | None) -> str:
    if score is None:
        return "Unavailable"
    if score >= 0.10:
        return "Bullish"
    if score <= -0.10:
        return "Bearish"
    return "Neutral"


def build_ticker_intelligence(
    prices_path: str | Path = PRICE_FILE,
    social_path: str | Path = SOCIAL_FILE,
    news_path: str | Path | None = None,
    output_path: str | Path = OUTPUT_FILE,
    support_window: int = 20,
) -> pd.DataFrame:
    """Build exactly one honest intelligence row per configured asset."""
    prices = _read_csv(prices_path, {"ticker", "timestamp_utc", "close", "high", "low"}, "Market prices")
    social = _read_csv(social_path, {"ticker", "exchange", "source", "timestamp_utc", "text"}, "Aligned social")
    selected_news = Path(news_path) if news_path else _latest_news_file()
    if selected_news is None:
        raise FileNotFoundError("No Exa news file found (expected data/raw/exa_news_*.csv)")
    news = _read_csv(selected_news, {"ticker", "exchange", "published_at_utc", "title", "text"}, "Exa news")

    prices = prices.copy()
    prices["ticker"] = prices["ticker"].astype(str).str.upper().str.strip()
    prices["timestamp_utc"] = pd.to_datetime(prices["timestamp_utc"], utc=True, errors="coerce")
    for col in ("close", "high", "low"):
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices = prices.dropna(subset=["ticker", "timestamp_utc", "close", "high", "low"])

    social = social.copy()
    social["ticker"] = social["ticker"].astype(str).str.upper().str.strip()
    social["timestamp_utc"] = pd.to_datetime(social["timestamp_utc"], utc=True, errors="coerce")
    social = social.dropna(subset=["ticker", "timestamp_utc"])
    social["text"] = social["text"].fillna("").astype(str)
    if "sentiment_text" in social.columns:
        # Deliberately empty sentiment_text (for URL-only messages) stays empty.
        social["sentiment_text"] = social["sentiment_text"].fillna(social["text"]).astype(str)
    else:
        social["sentiment_text"] = social["text"]

    news = news.copy()
    news["ticker"] = news["ticker"].astype(str).str.upper().str.strip()
    news["published_at_utc"] = pd.to_datetime(news["published_at_utc"], utc=True, errors="coerce")
    news = news.dropna(subset=["ticker", "published_at_utc"])

    results: list[dict[str, Any]] = []
    for asset in get_all_assets():
        ticker, exchange, company = asset["ticker"], asset["exchange"], asset["company"]
        bars = prices[prices["ticker"] == ticker].sort_values("timestamp_utc")
        if bars.empty:
            current_price = None
            price_timestamp = None
            support = None
            resistance = None
            support_count = 0
        else:
            latest = bars.iloc[-1]
            window = bars.tail(max(1, int(support_window)))
            current_price = float(latest["close"])
            price_timestamp = latest["timestamp_utc"].isoformat()
            support = float(window["low"].min())
            resistance = float(window["high"].max())
            support_count = int(len(window))

        ticker_social = social[(social["ticker"] == ticker) & (social["exchange"].astype(str).str.upper() == exchange)]
        social_score, social_confidence, source_names = _source_balanced_social_score(ticker_social)
        ticker_news = news[(news["ticker"] == ticker) & (news["exchange"].astype(str).str.upper() == exchange)]
        news_score, news_confidence = _news_score(ticker_news)
        available_scores = [v for v in (social_score, news_score) if v is not None]
        combined = sum(available_scores) / len(available_scores) if available_scores else None
        if social_score is not None and news_score is not None:
            sentiment_basis = "Social + news"
        elif social_score is not None:
            sentiment_basis = "Social only"
        elif news_score is not None:
            sentiment_basis = "News only"
        else:
            sentiment_basis = "No text signal available"

        results.append({
            "exchange": exchange,
            "ticker": ticker,
            "asset_name": company,
            "current_price": current_price,
            "price_timestamp_utc": price_timestamp,
            "sentiment_score": round(combined, 4) if combined is not None else None,
            "sentiment": _direction(combined),
            "direction": _direction(combined),
            "social_sentiment_score": round(social_score, 4) if social_score is not None else None,
            "news_sentiment_score": round(news_score, 4) if news_score is not None else None,
            "social_mentions": int(len(ticker_social)),
            "social_sources": source_names,
            "news_items": int(len(ticker_news)),
            "sentiment_basis": sentiment_basis,
            "sentiment_confidence": round((social_confidence + news_confidence) / (int(social_score is not None) + int(news_score is not None)), 4) if available_scores else 0.0,
            "position": "Not provided (no holdings/position data supplied)",
            "support_20d": support,
            "resistance_20d": resistance,
            "support_resistance_bars": support_count,
            "support_resistance_method": f"Lowest low / highest high over last {support_window} available daily bars",
        })

    result = pd.DataFrame(results)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False, encoding="utf-8-sig")
    print(f"Ticker intelligence rows: {len(result)}")
    print(f"Saved: {destination}")
    print("Coverage by exchange:")
    print(result.groupby("exchange").size().to_string())
    print("Signal basis:")
    print(result.groupby(["exchange", "sentiment_basis"]).size().to_string())
    return result


if __name__ == "__main__":
    build_ticker_intelligence()
