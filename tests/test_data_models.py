import unittest
from datetime import datetime, timezone, timedelta

from pydantic import ValidationError

from collectors.data_models import SocialPost
from market.data_models import MarketPrice

class TestSocialPost(unittest.TestCase):

    def setUp(self):
        self.valid_post = {
            "source": "lihkg",
            "exchange": "hkex",
            "ticker": "0700.hk",
            "post_id": "post_001",
            "text": "Strong buying interest today",
            "timestamp_utc": "2026-11-27T08:30:00+08:00",
            "likes": 10,
            "reposts": 2,
            "views": 100,
            "author_followers": 500,
        }

    def test_valid_post(self):
        post = SocialPost(**self.valid_post)

        self.assertEqual(post.ticker, "0700.HK")
        self.assertEqual(post.source, "LIHKG")
        self.assertEqual(post.exchange, "HKEX")

    def test_timestamp_converted_to_utc(self):
        post = SocialPost(**self.valid_post)

        self.assertEqual(post.timestamp_utc.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self):
        data = self.valid_post.copy()
        data["timestamp_utc"] = datetime(2026, 11, 27, 8, 30)

        with self.assertRaises(ValidationError):
            SocialPost(**data)

    def test_negative_likes_rejected(self):
        data = self.valid_post.copy()
        data["likes"] = -1

        with self.assertRaises(ValidationError):
            SocialPost(**data)

    def test_empty_text_rejected(self):
        data = self.valid_post.copy()
        data["text"] = "   "

        with self.assertRaises(ValidationError):
            SocialPost(**data)

class TestMarketPrice(unittest.TestCase):

    def setUp(self):
        self.valid_price = {
            "exchange": "hkex",
            "ticker": "0700.hk",
            "timestamp_utc": "2026-11-27T01:00:00+00:00",
            "open": 500.0,
            "high": 520.0,
            "low": 490.0,
            "close": 510.0,
            "volume": 1000000,
        }

    def test_valid_market_price(self):
        price = MarketPrice(**self.valid_price)

        self.assertEqual(price.ticker, "0700.HK")
        self.assertEqual(price.exchange, "HKEX")

    def test_invalid_price_range_rejected(self):
        data = self.valid_price.copy()
        data["low"] = 530.0

        with self.assertRaises(ValidationError):
            MarketPrice(**data)

    def test_negative_volume_rejected(self):
        data = self.valid_price.copy()
        data["volume"] = -100

        with self.assertRaises(ValidationError):
            MarketPrice(**data)

    def test_naive_timestamp_rejected(self):
        data = self.valid_price.copy()
        data["timestamp_utc"] = datetime(2026, 11, 27, 1, 0)

        with self.assertRaises(ValidationError):
            MarketPrice(**data)

if __name__ == "__main__":
    unittest.main()