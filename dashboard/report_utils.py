"""Small, deterministic sorting helpers for the exchange sentiment reports."""
from __future__ import annotations

import pandas as pd


REQUIRED_REPORT_COLUMNS = {"ticker", "social_mentions", "sentiment_score", "direction"}
SORT_OPTIONS = ("Social mentions", "Sentiment score", "Direction")


def sort_exchange_report(report: pd.DataFrame, sort_by: str) -> pd.DataFrame:
    """Return a sorted copy of an exchange report.

    Direction order is Bullish -> Neutral -> Bearish -> Unknown. This is a
    categorical display order, not an investment recommendation.
    """
    missing = REQUIRED_REPORT_COLUMNS.difference(report.columns)
    if missing:
        raise ValueError(f"Exchange report is missing required columns: {sorted(missing)}")
    if sort_by not in SORT_OPTIONS:
        raise ValueError(f"Unsupported report sort: {sort_by!r}. Choose one of {SORT_OPTIONS}.")

    result = report.copy()
    result["social_mentions"] = pd.to_numeric(result["social_mentions"], errors="coerce").fillna(0)
    result["sentiment_score"] = pd.to_numeric(result["sentiment_score"], errors="coerce")
    result["direction"] = result["direction"].fillna("Unknown").astype(str).str.strip().str.title()

    if sort_by == "Social mentions":
        result = result.sort_values(
            ["social_mentions", "sentiment_score", "ticker"],
            ascending=[False, False, True],
            na_position="last",
            kind="mergesort",
        )
    elif sort_by == "Sentiment score":
        result = result.sort_values(
            ["sentiment_score", "social_mentions", "ticker"],
            ascending=[False, False, True],
            na_position="last",
            kind="mergesort",
        )
    else:
        direction_order = {"Bullish": 0, "Neutral": 1, "Bearish": 2}
        result["_direction_order"] = result["direction"].map(direction_order).fillna(3)
        result = result.sort_values(
            ["_direction_order", "sentiment_score", "social_mentions", "ticker"],
            ascending=[True, False, False, True],
            na_position="last",
            kind="mergesort",
        ).drop(columns="_direction_order")

    return result.reset_index(drop=True)
