"""Sentiment-aware next-trading-day prediction with chronological validation.

The model compares three forecasts on identical out-of-sample observations:
1) pooled Ridge with market + social/news sentiment features,
2) pooled Ridge with market-only features, and
3) a zero-return baseline.

Sentiment events are joined strictly as-of each price-bar timestamp. The
forecast for the latest bar uses only events published by the forecast run
(time of execution), over a trailing three-day window.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features.feature_engineering import (
    MARKET_FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    SENTIMENT_FEATURE_COLUMNS,
    SENTIMENT_LOOKBACK_DAYS,
    attach_sentiment_features,
    build_features,
    prepare_sentiment_events,
    sentiment_collection_start,
    summarize_sentiment_asof,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INPUT_FILE = RAW_DIR / "market_prices.csv"
SOCIAL_FILE = RAW_DIR / "social_posts_price_aligned.csv"
OUTPUT_FILE = PROCESSED_DIR / "predictions.csv"
OOS_OUTPUT_FILE = PROCESSED_DIR / "prediction_evaluation.csv"
METRICS_OUTPUT_FILE = PROCESSED_DIR / "prediction_metrics.csv"

MODEL_ALPHA = 5.0
MIN_TRAIN_ROWS = 26
MAX_WALK_FORWARD_TEST_DATES = 3
VALIDATION_METHOD = (
    "Expanding-window chronological walk-forward; each test date is predicted "
    "using only earlier dates; evaluation is restricted to the observed "
    "10-day sentiment collection window."
)


def _latest_news_file(raw_dir: Path = RAW_DIR) -> Path:
    files = sorted(raw_dir.glob("exa_news_*.csv"), key=lambda path: path.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No Exa news CSV found in {raw_dir}")
    return files[-1]


def _read_csv(path: str | Path, label: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if frame.empty:
        raise ValueError(f"{label} file is empty: {path}")
    return frame


def _new_model() -> Any:
    return make_pipeline(StandardScaler(), Ridge(alpha=MODEL_ALPHA))


def _metric_values(actual: np.ndarray, predicted: np.ndarray, calculate_direction: bool = True) -> dict[str, float | int]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]
    if len(actual) == 0:
        return {"mae_return": np.nan, "rmse_return": np.nan, "directional_accuracy": np.nan, "test_samples": 0}
    errors = actual - predicted
    return {
        "mae_return": float(np.mean(np.abs(errors))),
        "rmse_return": float(np.sqrt(np.mean(np.square(errors)))),
        "directional_accuracy": (
            float(np.mean(np.sign(actual) == np.sign(predicted))) if calculate_direction else np.nan
        ),
        "test_samples": int(len(actual)),
    }


def _walk_forward_predictions(recent_labelled: pd.DataFrame) -> pd.DataFrame:
    """Create expanding-window OOS predictions on the latest three labelled dates."""
    unique_dates = sorted(recent_labelled["bar_date_utc"].dropna().unique().tolist())
    if len(unique_dates) < 4:
        raise RuntimeError(
            "Insufficient dated sentiment-window market bars for chronological validation; "
            f"found {len(unique_dates)}, need at least 4. Collect more history or sentiment dates."
        )

    test_date_count = min(MAX_WALK_FORWARD_TEST_DATES, len(unique_dates) - 3)
    validation_dates = unique_dates[-test_date_count:]
    records: list[dict[str, Any]] = []

    for validation_date in validation_dates:
        train = recent_labelled[recent_labelled["bar_date_utc"] < validation_date].copy()
        test = recent_labelled[recent_labelled["bar_date_utc"] == validation_date].copy()
        train = train.dropna(subset=MODEL_FEATURE_COLUMNS + ["target_return"])
        test = test.dropna(subset=MODEL_FEATURE_COLUMNS + ["target_return"])
        if len(train) < MIN_TRAIN_ROWS or test.empty:
            continue

        market_model = _new_model()
        sentiment_model = _new_model()
        market_model.fit(train[MARKET_FEATURE_COLUMNS], train["target_return"])
        sentiment_model.fit(train[MODEL_FEATURE_COLUMNS], train["target_return"])

        market_predictions = market_model.predict(test[MARKET_FEATURE_COLUMNS])
        sentiment_predictions = sentiment_model.predict(test[MODEL_FEATURE_COLUMNS])

        for position, (_, row) in enumerate(test.iterrows()):
            close = float(row["close"])
            actual_return = float(row["target_return"])
            market_return = float(market_predictions[position])
            sentiment_return = float(sentiment_predictions[position])
            target_ts = row.get("target_timestamp_utc")
            records.append({
                "ticker": str(row["ticker"]).upper(),
                "exchange": "HKEX" if str(row["ticker"]).upper().endswith(".HK") else "KRX",
                "test_timestamp_utc": pd.Timestamp(row["timestamp_utc"]).isoformat(),
                "next_bar_timestamp_utc": pd.Timestamp(target_ts).isoformat() if pd.notna(target_ts) else None,
                "actual_next_return": actual_return,
                "market_only_predicted_return": market_return,
                "sentiment_aware_predicted_return": sentiment_return,
                "zero_return_predicted_return": 0.0,
                "actual_next_close": close * (1.0 + actual_return),
                "market_only_predicted_next_close": close * (1.0 + market_return),
                "sentiment_aware_predicted_next_close": close * (1.0 + sentiment_return),
                "last_close": close,
                "validation_date_utc": validation_date,
                "training_rows": int(len(train)),
                "training_end_date_utc": str(train["bar_date_utc"].max()),
                **{column: float(row[column]) for column in SENTIMENT_FEATURE_COLUMNS},
            })

    output = pd.DataFrame(records)
    if output.empty:
        raise RuntimeError(
            "Chronological validation produced no test predictions. "
            "Check that each validation date has a prior training window."
        )
    return output.sort_values(["test_timestamp_utc", "ticker"]).reset_index(drop=True)


def _build_metrics_table(oos: pd.DataFrame) -> pd.DataFrame:
    actual = oos["actual_next_return"].to_numpy(dtype=float)
    model_specs = [
        ("Sentiment-aware Ridge", "sentiment_aware_predicted_return"),
        ("Market-only Ridge", "market_only_predicted_return"),
        ("Zero-return baseline", "zero_return_predicted_return"),
    ]
    rows = []
    start_date = str(oos["validation_date_utc"].min())
    end_date = str(oos["validation_date_utc"].max())
    for name, column in model_specs:
        row = {"model": name, **_metric_values(
            actual, oos[column].to_numpy(dtype=float),
            calculate_direction=(name != "Zero-return baseline")
        )}
        row["oos_start_date"] = start_date
        row["oos_end_date"] = end_date
        row["validation_method"] = VALIDATION_METHOD
        rows.append(row)
    return pd.DataFrame(rows)


def _per_ticker_metrics(oos: pd.DataFrame) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for ticker, group in oos.groupby("ticker"):
        actual = group["actual_next_return"].to_numpy(dtype=float)
        sentiment = _metric_values(actual, group["sentiment_aware_predicted_return"].to_numpy(dtype=float))
        market = _metric_values(actual, group["market_only_predicted_return"].to_numpy(dtype=float))
        baseline = _metric_values(
            actual, group["zero_return_predicted_return"].to_numpy(dtype=float),
            calculate_direction=False
        )
        result[str(ticker)] = {
            "sentiment": sentiment,
            "market": market,
            "baseline": baseline,
        }
    return result


def _signal_basis(features: dict[str, float]) -> str:
    has_social = features.get("social_mentions_3d", 0.0) > 0
    has_news = features.get("news_items_3d", 0.0) > 0
    if has_social and has_news:
        return "Social + news"
    if has_social:
        return "Social only"
    if has_news:
        return "News only"
    return "No recent sentiment in lookback"


def _build_latest_predictions(
    data: pd.DataFrame,
    recent_labelled: pd.DataFrame,
    social_events: pd.DataFrame,
    news_events: pd.DataFrame,
    oos: pd.DataFrame,
    forecast_as_of: Any | None = None,
) -> pd.DataFrame:
    if len(recent_labelled) < MIN_TRAIN_ROWS:
        raise RuntimeError(
            f"Only {len(recent_labelled)} labelled rows in the sentiment collection window; "
            f"need at least {MIN_TRAIN_ROWS} to fit the sentiment-aware model."
        )

    final_market_model = _new_model()
    final_sentiment_model = _new_model()
    final_market_model.fit(recent_labelled[MARKET_FEATURE_COLUMNS], recent_labelled["target_return"])
    final_sentiment_model.fit(recent_labelled[MODEL_FEATURE_COLUMNS], recent_labelled["target_return"])

    as_of = pd.to_datetime(forecast_as_of, utc=True) if forecast_as_of is not None else pd.Timestamp.now(tz="UTC")
    ticker_metrics = _per_ticker_metrics(oos)
    rows = []

    for ticker, group in data.groupby("ticker"):
        latest = group.sort_values("timestamp_utc").iloc[-1]
        ticker = str(ticker).upper()
        live_sentiment = summarize_sentiment_asof(
            ticker, as_of, social_events, news_events, SENTIMENT_LOOKBACK_DAYS
        )
        model_input = {column: float(latest[column]) for column in MARKET_FEATURE_COLUMNS}
        model_input.update(live_sentiment)
        model_frame = pd.DataFrame([model_input], columns=MODEL_FEATURE_COLUMNS)

        sentiment_return = float(final_sentiment_model.predict(model_frame)[0])
        market_frame = pd.DataFrame(
            [{column: float(latest[column]) for column in MARKET_FEATURE_COLUMNS}],
            columns=MARKET_FEATURE_COLUMNS,
        )
        market_return = float(final_market_model.predict(market_frame)[0])
        last_close = float(latest["close"])
        metrics = ticker_metrics.get(ticker, {})
        sentiment_metrics = metrics.get("sentiment", {})
        market_metrics = metrics.get("market", {})
        baseline_metrics = metrics.get("baseline", {})

        rows.append({
            "ticker": ticker,
            "exchange": "HKEX" if ticker.endswith(".HK") else "KRX",
            "last_observed_date": pd.Timestamp(latest["timestamp_utc"]).isoformat(),
            "forecast_as_of_utc": as_of.isoformat(),
            "forecast_horizon": "next_trading_day",
            "last_close": last_close,
            "predicted_next_return": sentiment_return,
            "predicted_next_close": last_close * (1.0 + sentiment_return),
            "sentiment_aware_predicted_return": sentiment_return,
            "sentiment_aware_predicted_close": last_close * (1.0 + sentiment_return),
            "market_only_predicted_next_return": market_return,
            "market_only_predicted_next_close": last_close * (1.0 + market_return),
            # Existing dashboard column names now refer to the sentiment-aware model.
            "model_mae": sentiment_metrics.get("mae_return", np.nan),
            "baseline_mae": baseline_metrics.get("mae_return", np.nan),
            "model_rmse": sentiment_metrics.get("rmse_return", np.nan),
            "directional_accuracy": sentiment_metrics.get("directional_accuracy", np.nan),
            "test_samples": sentiment_metrics.get("test_samples", 0),
            "sentiment_aware_mae": sentiment_metrics.get("mae_return", np.nan),
            "sentiment_aware_rmse": sentiment_metrics.get("rmse_return", np.nan),
            "sentiment_aware_directional_accuracy": sentiment_metrics.get("directional_accuracy", np.nan),
            "market_only_mae": market_metrics.get("mae_return", np.nan),
            "market_only_rmse": market_metrics.get("rmse_return", np.nan),
            "market_only_directional_accuracy": market_metrics.get("directional_accuracy", np.nan),
            "baseline_directional_accuracy": baseline_metrics.get("directional_accuracy", np.nan),
            "beats_baseline": bool(
                np.isfinite(sentiment_metrics.get("mae_return", np.nan))
                and np.isfinite(baseline_metrics.get("mae_return", np.nan))
                and sentiment_metrics["mae_return"] < baseline_metrics["mae_return"]
            ),
            "beats_market_only": bool(
                np.isfinite(sentiment_metrics.get("mae_return", np.nan))
                and np.isfinite(market_metrics.get("mae_return", np.nan))
                and sentiment_metrics["mae_return"] < market_metrics["mae_return"]
            ),
            "oos_test_start_date": str(oos["validation_date_utc"].min()),
            "oos_test_end_date": str(oos["validation_date_utc"].max()),
            "event_window_start_date": str(recent_labelled["bar_date_utc"].min()),
            "event_window_end_date": str(recent_labelled["bar_date_utc"].max()),
            "validation_method": VALIDATION_METHOD,
            "training_rows": int(len(recent_labelled)),
            "market_feature_count": int(len(MARKET_FEATURE_COLUMNS)),
            "sentiment_feature_count": int(len(SENTIMENT_FEATURE_COLUMNS)),
            "sentiment_lookback_days": SENTIMENT_LOOKBACK_DAYS,
            "sentiment_signal_basis": _signal_basis(live_sentiment),
            **live_sentiment,
        })

    return pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)


def train_and_evaluate(
    input_path: str | Path = INPUT_FILE,
    social_path: str | Path = SOCIAL_FILE,
    news_path: str | Path | None = None,
    output_dir: str | Path = PROCESSED_DIR,
    forecast_as_of: Any | None = None,
) -> pd.DataFrame:
    """Train, validate, compare and forecast next trading day for all assets."""
    prices = _read_csv(input_path, "Market prices")
    social = _read_csv(social_path, "Price-aligned social posts")
    selected_news = Path(news_path) if news_path else _latest_news_file()
    news = _read_csv(selected_news, "Exa news")

    market_features = build_features(prices)
    social_events, news_events = prepare_sentiment_events(social, news)
    with_sentiment = attach_sentiment_features(
        market_features, social, news, lookback_days=SENTIMENT_LOOKBACK_DAYS
    )
    collection_start = sentiment_collection_start(social, news)
    with_sentiment["timestamp_utc"] = pd.to_datetime(with_sentiment["timestamp_utc"], utc=True)
    recent = with_sentiment[with_sentiment["timestamp_utc"] >= collection_start].copy()
    recent["bar_date_utc"] = recent["timestamp_utc"].dt.strftime("%Y-%m-%d")
    recent_labelled = recent.dropna(subset=MODEL_FEATURE_COLUMNS + ["target_return"]).copy()
    recent_labelled["target_return"] = pd.to_numeric(recent_labelled["target_return"], errors="coerce")
    recent_labelled = recent_labelled.dropna(subset=["target_return"])

    oos = _walk_forward_predictions(recent_labelled)
    metrics = _build_metrics_table(oos)
    predictions = _build_latest_predictions(
        with_sentiment, recent_labelled, social_events, news_events, oos, forecast_as_of
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(destination / "predictions.csv", index=False, encoding="utf-8-sig")
    oos.to_csv(destination / "prediction_evaluation.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(destination / "prediction_metrics.csv", index=False, encoding="utf-8-sig")

    print("\n========== SENTIMENT-AWARE N+1 PREDICTION ==========")
    print(f"Assets forecast: {predictions['ticker'].nunique()}")
    print(f"Recent labelled training rows: {len(recent_labelled)}")
    print(f"Out-of-sample observations: {len(oos)}")
    print(f"Out-of-sample dates: {oos['validation_date_utc'].nunique()}")
    print(f"Sentiment feature lookback: {SENTIMENT_LOOKBACK_DAYS} days")
    print("\nOut-of-sample metrics (return space):")
    print(metrics[["model", "test_samples", "mae_return", "rmse_return", "directional_accuracy"]].to_string(index=False))
    print("\nNext-trading-day forecasts:")
    print(predictions[["ticker", "last_close", "predicted_next_close", "sentiment_signal_basis"]].to_string(index=False))
    print(f"\nSaved: {destination / 'predictions.csv'}")
    print(f"Saved: {destination / 'prediction_evaluation.csv'}")
    print(f"Saved: {destination / 'prediction_metrics.csv'}")
    return predictions


if __name__ == "__main__":
    train_and_evaluate()
