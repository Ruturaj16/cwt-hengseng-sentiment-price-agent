"""Regression tests for leakage-aware, sentiment-aware N+1 prediction."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from assets import get_all_assets
from features.feature_engineering import (
    MARKET_FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    SENTIMENT_FEATURE_COLUMNS,
    attach_sentiment_features,
    build_features,
    prepare_sentiment_events,
    summarize_sentiment_asof,
)
from prediction.model import (
    _build_metrics_table,
    _walk_forward_predictions,
    train_and_evaluate,
)


class TestSentimentFeatureEngineering(unittest.TestCase):
    def test_social_aggregation_is_source_balanced_not_volume_weighted(self):
        timestamp = "2026-11-20T10:00:00Z"
        social = pd.DataFrame(
            [{"ticker": "0700.HK", "timestamp_utc": timestamp, "source": "NAVER", "sentiment_score": 1.0}
             for _ in range(9)]
            + [{"ticker": "0700.HK", "timestamp_utc": timestamp, "source": "LIHKG", "sentiment_score": -1.0}]
        )
        social_events, news_events = prepare_sentiment_events(social, pd.DataFrame())
        features = summarize_sentiment_asof(
            "0700.HK", "2026-11-20T11:00:00Z", social_events, news_events
        )
        self.assertAlmostEqual(features["social_sentiment_3d"], 0.0)
        self.assertEqual(features["social_source_count_3d"], 2.0)
        self.assertAlmostEqual(features["social_mentions_3d"], np.log1p(10))

    def test_future_social_and_news_events_are_not_used(self):
        social = pd.DataFrame([{
            "ticker": "0700.HK", "timestamp_utc": "2026-11-20T12:00:00Z",
            "source": "TELEGRAM", "sentiment_score": 1.0,
        }])
        news = pd.DataFrame([{
            "ticker": "0700.HK", "published_at_utc": "2026-11-20T12:30:00Z",
            "published_precision": "datetime", "published_date_raw": "2026-11-20T12:30:00Z",
            "title": "Strong bullish growth", "text": "",
        }])
        social_events, news_events = prepare_sentiment_events(social, news)
        before = summarize_sentiment_asof(
            "0700.HK", "2026-11-20T11:59:59Z", social_events, news_events
        )
        after = summarize_sentiment_asof(
            "0700.HK", "2026-11-20T13:00:00Z", social_events, news_events
        )
        self.assertEqual(before["social_mentions_3d"], 0.0)
        self.assertEqual(before["news_items_3d"], 0.0)
        self.assertGreater(after["social_mentions_3d"], 0.0)
        self.assertGreater(after["news_items_3d"], 0.0)

    def test_date_only_exa_news_is_available_only_after_utc_day_ends(self):
        news = pd.DataFrame([{
            "ticker": "0700.HK", "published_at_utc": "2026-11-20T00:00:00Z",
            "published_precision": "date", "published_date_raw": "2026-11-20",
            "title": "Strong growth and positive profit", "text": "",
        }])
        social_events, news_events = prepare_sentiment_events(pd.DataFrame(), news)
        midday = summarize_sentiment_asof(
            "0700.HK", "2026-11-20T12:00:00Z", social_events, news_events
        )
        next_day = summarize_sentiment_asof(
            "0700.HK", "2026-11-21T00:00:00Z", social_events, news_events
        )
        self.assertEqual(midday["news_items_3d"], 0.0)
        self.assertEqual(next_day["news_items_3d"], np.log1p(1))

    def test_market_features_keep_latest_unlabelled_row(self):
        dates = pd.date_range("2026-11-01", periods=8, freq="D", tz="UTC")
        frame = pd.DataFrame({
            "ticker": ["0700.HK"] * len(dates),
            "timestamp_utc": dates,
            "close": [100, 101, 102, 101, 103, 104, 105, 106],
            "volume": [1000, 1100, 900, 1050, 1000, 1200, 1300, 1250],
        })
        result = build_features(frame)
        self.assertIn("target_return", result.columns)
        self.assertTrue(pd.isna(result.iloc[-1]["target_return"]))
        self.assertEqual(result.iloc[-1]["timestamp_utc"], dates[-1])

    def test_sentiment_features_are_added_for_each_market_bar(self):
        dates = pd.date_range("2026-11-01", periods=8, freq="D", tz="UTC")
        frame = pd.DataFrame({
            "ticker": ["0700.HK"] * len(dates),
            "timestamp_utc": dates,
            "close": np.linspace(100, 110, len(dates)),
            "volume": np.linspace(1000, 1500, len(dates)),
        })
        market_features = build_features(frame)
        social = pd.DataFrame([{
            "ticker": "0700.HK", "timestamp_utc": dates[-2].isoformat(),
            "source": "TELEGRAM", "text": "bullish growth", "sentiment_score": 1.0,
        }])
        enriched = attach_sentiment_features(market_features, social, pd.DataFrame())
        self.assertTrue(set(SENTIMENT_FEATURE_COLUMNS).issubset(enriched.columns))
        self.assertTrue(set(MARKET_FEATURE_COLUMNS).issubset(enriched.columns))
        self.assertGreater(enriched.iloc[-2]["social_mentions_3d"], 0.0)


class TestWalkForwardPrediction(unittest.TestCase):
    def _synthetic_recent_data(self):
        rows = []
        dates = pd.date_range("2026-11-17", periods=5, freq="D", tz="UTC")
        tickers = [f"T{i:02d}.HK" for i in range(10)]
        for date_index, date in enumerate(dates):
            for ticker_index, ticker in enumerate(tickers):
                row = {
                    "ticker": ticker,
                    "timestamp_utc": date + pd.Timedelta(hours=16),
                    "target_timestamp_utc": date + pd.Timedelta(days=1, hours=16),
                    "bar_date_utc": date.strftime("%Y-%m-%d"),
                    "close": 100 + ticker_index + date_index,
                    "target_return": (ticker_index - 4) * 0.001 + date_index * 0.0002,
                }
                row.update({column: (ticker_index + 1) * (date_index + 1) * 0.0001 for column in MODEL_FEATURE_COLUMNS})
                rows.append(row)
        return pd.DataFrame(rows)

    def test_walk_forward_training_end_is_strictly_before_test_date(self):
        data = self._synthetic_recent_data()
        oos = _walk_forward_predictions(data)
        self.assertGreater(len(oos), 0)
        for row in oos.itertuples(index=False):
            self.assertLess(row.training_end_date_utc, row.validation_date_utc)
        self.assertEqual(oos["validation_date_utc"].nunique(), 2)

    def test_metrics_compare_sentiment_market_and_zero_return(self):
        data = self._synthetic_recent_data()
        oos = _walk_forward_predictions(data)
        metrics = _build_metrics_table(oos)
        self.assertEqual(
            set(metrics["model"]),
            {"Sentiment-aware Ridge", "Market-only Ridge", "Zero-return baseline"},
        )
        self.assertEqual(metrics["test_samples"].nunique(), 1)
        zero_direction = metrics.loc[metrics["model"] == "Zero-return baseline", "directional_accuracy"].iloc[0]
        self.assertTrue(pd.isna(zero_direction))

    def test_end_to_end_writes_ten_forecasts_and_oos_evaluation(self):
        dates = pd.date_range("2026-11-01", periods=12, freq="D", tz="UTC")
        assets = get_all_assets()
        price_rows, social_rows, news_rows = [], [], []
        for asset_index, asset in enumerate(assets):
            for day_index, date in enumerate(dates):
                close = 100.0 + asset_index * 5 + day_index * (0.4 + asset_index * 0.02)
                price_rows.append({
                    "exchange": asset["exchange"], "ticker": asset["ticker"],
                    "timestamp_utc": (date + pd.Timedelta(hours=16)).isoformat(),
                    "open": close - 0.2, "high": close + 1.0, "low": close - 1.0,
                    "close": close, "volume": 10000 + day_index * 100 + asset_index,
                })
                if day_index >= 5:
                    social_rows.append({
                        "exchange": asset["exchange"], "ticker": asset["ticker"],
                        "source": "TEST_SOURCE_A" if asset_index % 2 == 0 else "TEST_SOURCE_B",
                        "timestamp_utc": (date + pd.Timedelta(hours=15)).isoformat(),
                        "sentiment_score": 0.5 if asset_index % 2 == 0 else -0.2,
                        "text": "positive growth",
                    })
                    news_rows.append({
                        "exchange": asset["exchange"], "ticker": asset["ticker"],
                        "published_at_utc": (date + pd.Timedelta(hours=14)).isoformat(),
                        "published_precision": "datetime",
                        "published_date_raw": (date + pd.Timedelta(hours=14)).isoformat(),
                        "title": "Company outlook shows strong growth",
                        "text": "positive profit outlook",
                        "highlights": "",
                    })

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prices_path = root / "market_prices.csv"
            social_path = root / "social.csv"
            news_path = root / "news.csv"
            pd.DataFrame(price_rows).to_csv(prices_path, index=False)
            pd.DataFrame(social_rows).to_csv(social_path, index=False)
            pd.DataFrame(news_rows).to_csv(news_path, index=False)

            predictions = train_and_evaluate(
                input_path=prices_path,
                social_path=social_path,
                news_path=news_path,
                output_dir=root / "processed",
                forecast_as_of="2026-11-20T18:00:00Z",
            )
            self.assertEqual(len(predictions), 10)
            self.assertTrue((predictions["sentiment_feature_count"] == len(SENTIMENT_FEATURE_COLUMNS)).all())
            self.assertTrue((predictions["forecast_horizon"] == "next_trading_day").all())
            oos = pd.read_csv(root / "processed" / "prediction_evaluation.csv")
            metrics = pd.read_csv(root / "processed" / "prediction_metrics.csv")
            self.assertGreater(len(oos), 0)
            self.assertEqual(len(metrics), 3)
            self.assertTrue((oos["training_end_date_utc"] < oos["validation_date_utc"]).all())
            self.assertTrue((root / "processed" / "predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
