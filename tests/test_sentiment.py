
import unittest

from sentiment.analyzer import analyze_sentiment


class TestSentiment(unittest.TestCase):

    def test_positive_text(self):
        result = analyze_sentiment(
            "Strong growth and positive profit outlook"
        )
        self.assertEqual(result["sentiment_label"], "bullish")
        self.assertGreater(result["sentiment_score"], 0)

    def test_negative_text(self):
        result = analyze_sentiment(
            "Weak growth, loss and negative outlook"
        )
        self.assertEqual(result["sentiment_label"], "bearish")
        self.assertLess(result["sentiment_score"], 0)

    def test_neutral_text(self):
        result = analyze_sentiment(
            "The company announced a meeting today"
        )
        self.assertEqual(result["sentiment_label"], "neutral")

    def test_empty_text(self):
        result = analyze_sentiment("")
        self.assertEqual(result["sentiment_label"], "neutral")
        self.assertEqual(result["confidence"], 0.0)

    def test_chinese_positive_text(self):
        result = analyze_sentiment("公司增长强劲，利好")
        self.assertEqual(result["sentiment_label"], "bullish")

    def test_korean_negative_text(self):
        result = analyze_sentiment("실적 악재와 주가 하락")
        self.assertEqual(result["sentiment_label"], "bearish")


if __name__ == "__main__":
    unittest.main()
