"""Add sentiment scores and align social posts to the latest prior price bar."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from assets import SOCIAL_LOOKBACK_DAYS
from sentiment.analyzer import analyze_sentiment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MARKET_FILE = RAW_DIR / "market_prices.csv"


def latest_social_file(raw_dir: Path = RAW_DIR) -> Path | None:
    """Find the latest timestamped social export, excluding aligned output."""
    candidates = [
        path for path in raw_dir.glob("social_posts_*.csv")
        if re.fullmatch(r"social_posts_\d{8}_\d{6}", path.stem)
    ]
    candidates.sort(key=lambda path: path.stat().st_mtime)
    return candidates[-1] if candidates else None


def align_social_with_prices(
    social_file: str | Path | None = None,
    market_file: str | Path = MARKET_FILE,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    social_path = Path(social_file) if social_file else latest_social_file()
    market_path = Path(market_file)
    if social_path is None or not social_path.exists():
        raise FileNotFoundError("No timestamped social_posts_YYYYMMDD_HHMMSS.csv file found in data/raw")
    if not market_path.exists():
        raise FileNotFoundError(f"Market price file not found: {market_path}")

    social = pd.read_csv(social_path, encoding="utf-8-sig")
    market = pd.read_csv(market_path, encoding="utf-8-sig")
    required_social = {"exchange", "ticker", "text", "timestamp_utc", "source"}
    required_market = {"ticker", "timestamp_utc", "close"}
    missing_social = required_social - set(social.columns)
    missing_market = required_market - set(market.columns)
    if missing_social:
        raise ValueError(f"Social CSV missing required columns: {sorted(missing_social)}")
    if missing_market:
        raise ValueError(f"Market CSV missing required columns: {sorted(missing_market)}")
    if social.empty or market.empty:
        raise ValueError("Social and market files must both contain records")

    social["timestamp_utc"] = pd.to_datetime(social["timestamp_utc"], utc=True, errors="coerce")
    market["timestamp_utc"] = pd.to_datetime(market["timestamp_utc"], utc=True, errors="coerce")
    social["ticker"] = social["ticker"].astype(str).str.strip().str.upper()
    market["ticker"] = market["ticker"].astype(str).str.strip().str.upper()
    social = social.dropna(subset=["timestamp_utc", "ticker"]).copy()
    market = market.dropna(subset=["timestamp_utc", "ticker", "close"]).copy()
    social["text"] = social["text"].fillna("").astype(str)
    if "sentiment_text" not in social.columns:
        social["sentiment_text"] = social["text"]
    else:
        # Empty strings are deliberate for URL-only Telegram posts. Only nulls
        # fall back to the stored post text; previews remain context, not sentiment.
        social["sentiment_text"] = social["sentiment_text"].fillna(social["text"]).astype(str)
    if social.empty or market.empty:
        raise ValueError("No rows with valid UTC timestamps and ticker identifiers remain")

    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=SOCIAL_LOOKBACK_DAYS)
    social = social[social["timestamp_utc"] >= cutoff].copy()
    if social.empty:
        raise ValueError(f"No social posts remain inside the last {SOCIAL_LOOKBACK_DAYS} days")

    aligned_frames: list[pd.DataFrame] = []
    for ticker, posts in social.groupby("ticker", sort=False):
        bars = market[market["ticker"] == ticker].copy()
        posts = posts.sort_values("timestamp_utc").copy()
        if bars.empty:
            posts["price_bar_timestamp_utc"] = pd.NaT
            posts["price_close"] = pd.NA
            posts["price_return_1d"] = pd.NA
            aligned_frames.append(posts)
            continue

        bars = bars.sort_values("timestamp_utc")
        bars["price_return_1d"] = pd.to_numeric(bars["close"], errors="coerce").pct_change()
        bar_frame = bars[["timestamp_utc", "close", "price_return_1d"]].rename(columns={
            "timestamp_utc": "price_bar_timestamp_utc", "close": "price_close",
        })
        merged = pd.merge_asof(
            posts,
            bar_frame,
            left_on="timestamp_utc",
            right_on="price_bar_timestamp_utc",
            direction="backward",
            tolerance=pd.Timedelta(days=7),
            allow_exact_matches=True,
        )
        aligned_frames.append(merged)

    result = pd.concat(aligned_frames, ignore_index=True)
    result = result.sort_values(["exchange", "ticker", "timestamp_utc", "source"]).reset_index(drop=True)
    sentiment_values = result["sentiment_text"].fillna("").astype(str).apply(analyze_sentiment)
    result["sentiment_score"] = sentiment_values.apply(lambda value: value["sentiment_score"])
    result["sentiment_label"] = sentiment_values.apply(lambda value: value["sentiment_label"])
    result["sentiment_confidence"] = sentiment_values.apply(lambda value: value["confidence"])
    result["sentiment_method"] = sentiment_values.apply(lambda value: value.get("method", "keyword_baseline"))
    result["price_alignment_status"] = result["price_bar_timestamp_utc"].notna().map({True: "matched", False: "no_prior_bar"})
    result["price_bar_age_hours"] = (
        result["timestamp_utc"] - pd.to_datetime(result["price_bar_timestamp_utc"], utc=True, errors="coerce")
    ).dt.total_seconds() / 3600.0

    result["timestamp_utc"] = result["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    result["price_bar_timestamp_utc"] = pd.to_datetime(
        result["price_bar_timestamp_utc"], utc=True, errors="coerce"
    ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    destination = Path(output_path) if output_path else RAW_DIR / "social_posts_price_aligned.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False, encoding="utf-8-sig")

    matched_count = int(result["price_alignment_status"].eq("matched").sum())
    print(f"Aligned social posts: {len(result)}")
    print(f"Posts matched to a prior price bar: {matched_count}/{len(result)}")
    print(f"Saved: {destination}")
    print("Coverage by exchange/ticker/source:")
    print(result.groupby(["exchange", "ticker", "source"]).size().to_string())
    return result


if __name__ == "__main__":
    align_social_with_prices()
