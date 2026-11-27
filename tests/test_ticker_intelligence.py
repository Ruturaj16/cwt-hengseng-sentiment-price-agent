import tempfile
import unittest
from pathlib import Path

import pandas as pd

from market.ticker_intelligence import build_ticker_intelligence
from sentiment.analyzer import analyze_sentiment
from assets import get_all_assets


class TickerIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        timestamps = pd.date_range("2026-10-01", periods=25, freq="B", tz="UTC")
        price_rows = []
        for ticker, exchange, base in [
            ("0700.HK", "HKEX", 300.0),
            ("0941.HK", "HKEX", 80.0),
            ("005930.KS", "KRX", 70000.0),
        ]:
            for index, stamp in enumerate(timestamps):
                close = base + index
                price_rows.append({
                    "exchange": exchange,
                    "ticker": ticker,
                    "timestamp_utc": stamp.isoformat(),
                    "open": close,
                    "high": close + 2,
                    "low": close - 2,
                    "close": close,
                    "volume": 1000 + index,
                })
        self.prices = self.root / "prices.csv"
        pd.DataFrame(price_rows).to_csv(self.prices, index=False)

        social_rows = [
            {
                "exchange": "HKEX", "ticker": "0700.HK", "source": "LIHKG",
                "timestamp_utc": "2026-11-27T08:00:00Z",
                "text": "bullish growth upgrade",
                "sentiment_text": "bullish growth upgrade",
            },
            {
                "exchange": "HKEX", "ticker": "0700.HK", "source": "TELEGRAM",
                "timestamp_utc": "2026-11-27T09:00:00Z",
                "text": "↑ breakout strong",
                "sentiment_text": "↑ breakout strong",
            },
        ]
        self.social = self.root / "social.csv"
        pd.DataFrame(social_rows).to_csv(self.social, index=False)

        news_rows = [
            {
                "exchange": "HKEX", "ticker": "0700.HK",
                "published_at_utc": "2026-11-27T07:00:00Z",
                "title": "Positive upgrade", "text": "profit growth bullish",
            },
            {
                "exchange": "HKEX", "ticker": "0941.HK",
                "published_at_utc": "2026-11-27T07:00:00Z",
                "title": "Risk warning", "text": "weak outlook downgrade risk",
            },
        ]
        self.news = self.root / "news.csv"
        pd.DataFrame(news_rows).to_csv(self.news, index=False)
        self.output = self.root / "intelligence.csv"

    def tearDown(self):
        self.tmp.cleanup()

    def test_builds_one_row_per_all_ten_configured_assets(self):
        result = build_ticker_intelligence(self.prices, self.social, self.news, self.output)
        self.assertEqual(len(result), 10)
        self.assertEqual(result["ticker"].nunique(), 10)
        self.assertEqual(set(result["ticker"]), {a["ticker"] for a in get_all_assets()})
        self.assertTrue(self.output.exists())

    def test_uses_social_and_news_and_exposes_support_resistance(self):
        result = build_ticker_intelligence(self.prices, self.social, self.news, self.output)
        tencent = result[result.ticker == "0700.HK"].iloc[0]
        self.assertEqual(tencent["sentiment_basis"], "Social + news")
        self.assertEqual(tencent["social_mentions"], 2)
        self.assertTrue(tencent["support_20d"] < tencent["current_price"])
        self.assertTrue(tencent["resistance_20d"] > tencent["current_price"])
        self.assertIn("Not provided", tencent["position"])
        self.assertIn("LIHKG", tencent["social_sources"])
        self.assertIn("TELEGRAM", tencent["social_sources"])

    def test_news_only_asset_is_labelled_news_only(self):
        result = build_ticker_intelligence(self.prices, self.social, self.news, self.output)
        china_mobile = result[result.ticker == "0941.HK"].iloc[0]
        self.assertEqual(china_mobile["sentiment_basis"], "News only")
        self.assertEqual(china_mobile["social_mentions"], 0)
        self.assertEqual(china_mobile["news_items"], 1)

    def test_multilingual_market_direction_glyphs_are_scored(self):
        self.assertEqual(analyze_sentiment("↑ 上升股份")["sentiment_label"], "bullish")
        self.assertEqual(analyze_sentiment("↓ 下跌")["sentiment_label"], "bearish")
        self.assertEqual(analyze_sentiment("利好突破")["sentiment_label"], "bullish")
        self.assertEqual(analyze_sentiment("利空暴跌")["sentiment_label"], "bearish")

    def test_refuses_missing_required_columns(self):
        bad_social = self.root / "bad_social.csv"
        pd.DataFrame([{"ticker": "0700.HK"}]).to_csv(bad_social, index=False)
        with self.assertRaises(ValueError):
            build_ticker_intelligence(self.prices, bad_social, self.news, self.output)


if __name__ == "__main__":
    unittest.main()
