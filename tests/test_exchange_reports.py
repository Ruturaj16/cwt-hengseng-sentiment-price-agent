import unittest

import pandas as pd

from dashboard.report_utils import SORT_OPTIONS, sort_exchange_report


class ExchangeReportSortingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            {"ticker": "0005.HK", "social_mentions": 3, "sentiment_score": -0.2, "direction": "Bearish"},
            {"ticker": "0700.HK", "social_mentions": 11, "sentiment_score": 0.55, "direction": "Bullish"},
            {"ticker": "9988.HK", "social_mentions": 12, "sentiment_score": 0.30, "direction": "Bullish"},
            {"ticker": "3690.HK", "social_mentions": 11, "sentiment_score": 0.0, "direction": "Neutral"},
            {"ticker": "0941.HK", "social_mentions": 0, "sentiment_score": 0.1, "direction": "Bullish"},
        ])

    def test_all_required_sort_modes_exist(self):
        self.assertEqual(SORT_OPTIONS, ("Social mentions", "Sentiment score", "Direction"))

    def test_social_mentions_sort_descending(self):
        result = sort_exchange_report(self.frame, "Social mentions")
        self.assertEqual(result["ticker"].tolist(), ["9988.HK", "0700.HK", "3690.HK", "0005.HK", "0941.HK"])

    def test_sentiment_score_sort_descending(self):
        result = sort_exchange_report(self.frame, "Sentiment score")
        self.assertEqual(result["ticker"].tolist(), ["0700.HK", "9988.HK", "0941.HK", "3690.HK", "0005.HK"])

    def test_direction_order_is_bullish_neutral_bearish(self):
        result = sort_exchange_report(self.frame, "Direction")
        self.assertEqual(result["direction"].tolist(), ["Bullish", "Bullish", "Bullish", "Neutral", "Bearish"])
        self.assertEqual(result["ticker"].tolist()[0], "0700.HK")

    def test_sort_does_not_mutate_input(self):
        before = self.frame.copy(deep=True)
        sort_exchange_report(self.frame, "Social mentions")
        pd.testing.assert_frame_equal(self.frame, before)

    def test_missing_columns_are_rejected(self):
        with self.assertRaises(ValueError):
            sort_exchange_report(pd.DataFrame([{"ticker": "0700.HK"}]), "Social mentions")

    def test_unknown_sort_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            sort_exchange_report(self.frame, "Most profitable")


if __name__ == "__main__":
    unittest.main()
