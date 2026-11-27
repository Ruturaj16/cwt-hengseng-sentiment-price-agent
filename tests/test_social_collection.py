import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from assets import get_all_assets
from collectors.apify_collector import (
    LIHKG_TERMS,
    TELEGRAM_CHANNELS,
    _moomoo_queries,
    normalize_lihkg,
    normalize_moomoo,
    normalize_naver,
    normalize_telegram,
    parse_timestamp,
    print_collection_summary,
    telegram_input_for_exchange,
)
from collectors.data_normalizer import align_social_with_prices
from collectors.exa_collector import parse_exa_published_date


class TestSocialCollectionNormalization(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.recent = self.now.isoformat()
        self.old = (self.now - timedelta(days=11)).isoformat()

    def test_lihkg_keeps_original_relevant_thread_and_discards_reply(self):
        rows = [
            {
                "thread_id": 123,
                "title": "Tencent discussion",
                "thread_url": "https://lihkg.com/thread/123",
                "own_text": "Tencent bullish outlook",
                "created_at": self.recent,
                "like_count": 4,
                "author": "user_a",
            },
            {
                "thread_id": 123,
                "floor": 1,
                "own_text": "reply text",
                "created_at": self.recent,
                "like_count": 1,
                "author": "user_b",
            },
            {
                "thread_id": 124,
                "title": "Unrelated Nvidia discussion",
                "thread_url": "https://lihkg.com/thread/124",
                "own_text": "Nvidia and AMD only",
                "created_at": self.recent,
            },
        ]
        result = normalize_lihkg(rows, "0700.HK", cutoff=self.now - timedelta(days=10))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["post_id"], "123")
        self.assertIn("Tencent", result[0]["text"])

    def test_lihkg_excludes_old_original_threads(self):
        rows = [{
            "thread_id": 456,
            "title": "Tencent old discussion",
            "thread_url": "https://lihkg.com/thread/456",
            "own_text": "Tencent",
            "created_at": self.old,
        }]
        self.assertEqual(normalize_lihkg(rows, "0700.HK", cutoff=self.now - timedelta(days=10)), [])

    def test_naver_keeps_only_known_recent_stock_posts(self):
        rows = [
            {
                "type": "post", "stockCode": "005930", "postId": "1",
                "title": "삼성전자 상승 전망", "text": "실적 호재",
                "writtenAt": self.recent, "author": "user", "views": 10,
                "likes": 3, "dislikes": 0, "postType": "normal",
            },
            {
                "type": "post", "stockCode": "005930", "postId": "2",
                "title": "자동 가격 알림", "text": "", "writtenAt": self.recent,
                "postType": "itemNewsPrice",
            },
            {
                "type": "post", "stockCode": "999999", "postId": "3",
                "title": "unknown stock", "text": "x", "writtenAt": self.recent,
            },
        ]
        result = normalize_naver(rows, cutoff=self.now - timedelta(days=10))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["ticker"], "005930.KS")
        self.assertEqual(result[0]["views"], 10)

    def test_telegram_actor_input_uses_known_krx_channels_and_disables_discovery(self):
        actor_input = telegram_input_for_exchange("KRX")
        self.assertTrue(actor_input["channels"])
        self.assertFalse(actor_input["discoverChannels"])
        self.assertEqual(actor_input["resultType"], "messages")
        self.assertEqual(actor_input["since"], "10 days")
        self.assertGreaterEqual(len(actor_input["keywords"]), 20)

    def test_hk_telegram_maps_company_keyword_and_keeps_channel_metrics(self):
        rows = [{
            "recordType": "message", "keyword": "Tencent", "channelUsername": "hkamericanstocks",
            "channelTitle": "HK US Stock Discussion", "channelSubscribers": 1018,
            "messageId": 7001, "date": self.recent,
            "text": "Tencent 00700 outlook is improving after earnings update",
            "views": 88, "reactionsTotal": 4, "forwards": 1,
        }]
        result = normalize_telegram(rows, "HKEX", cutoff=self.now - timedelta(days=10))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["ticker"], "0700.HK")
        self.assertEqual(result[0]["source"], "TELEGRAM")
        self.assertEqual(result[0]["channel_username"], "hkamericanstocks")
        self.assertEqual(result[0]["channel_subscribers"], 1018)
        self.assertEqual(result[0]["views"], 88)

    def test_telegram_maps_keyword_to_ticker_and_extracts_engagement(self):
        rows = [{
            "recordType": "message",
            "keyword": "삼성전자",
            "channelUsername": "FastStockNews",
            "channelTitle": "Korean stocks",
            "channelSubscribers": 12000,
            "messageId": 99,
            "url": "https://t.me/FastStockNews/99",
            "date": self.recent,
            "text": "삼성전자 실적 호재 상승",
            "views": 1500,
            "reactionsTotal": 12,
            "forwards": 3,
            "matchedText": ["삼성전자"],
        }]
        result = normalize_telegram(rows, "KRX", cutoff=self.now - timedelta(days=10))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["ticker"], "005930.KS")
        self.assertEqual(result[0]["post_id"], "FastStockNews:99")
        self.assertEqual(result[0]["views"], 1500)
        self.assertEqual(result[0]["likes"], 12)
        self.assertEqual(result[0]["reposts"], 3)
        self.assertEqual(result[0]["channel_subscribers"], 12000)
        self.assertIsNone(result[0]["author_followers"])

    def test_telegram_discards_undated_and_old_rows(self):
        rows = [
            {"recordType": "message", "keyword": "Tencent", "channelUsername": "FinanceHKG",
             "messageId": 1, "date": self.old, "text": "Tencent discussion"},
            {"recordType": "message", "keyword": "Tencent", "channelUsername": "FinanceHKG",
             "messageId": 2, "text": "Tencent discussion"},
        ]
        self.assertEqual(normalize_telegram(rows, "HKEX", cutoff=self.now - timedelta(days=10)), [])

    def test_parse_timestamp_rejects_timezone_naive(self):
        self.assertIsNone(parse_timestamp("2026-11-27T10:00:00"))
        self.assertIsNotNone(parse_timestamp("2026-11-27T10:00:00+09:00"))

    def test_exa_date_only_is_interpreted_as_utc_date_and_datetime_converted(self):
        date_value, precision = parse_exa_published_date("2026-11-27")
        self.assertEqual(date_value, "2026-11-27T00:00:00+00:00")
        self.assertEqual(precision, "date")
        stamp, precision = parse_exa_published_date("2026-11-27T10:00:00+09:00")
        self.assertEqual(stamp, "2026-11-27T01:00:00+00:00")
        self.assertEqual(precision, "datetime")

    def test_social_posts_align_to_prior_not_future_price_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            social_path = root / "social_posts_20261127_000000.csv"
            market_path = root / "market_prices.csv"
            output_path = root / "aligned.csv"
            now = pd.Timestamp.now(tz="UTC").floor("min")
            post_time = now - pd.Timedelta(hours=1)
            bar_before = now - pd.Timedelta(hours=2)
            bar_after = now + pd.Timedelta(hours=1)
            pd.DataFrame([{
                "source": "TELEGRAM", "exchange": "KRX", "ticker": "005930.KS",
                "post_id": "p1", "text": "삼성전자 상승 호재", "timestamp_utc": post_time.isoformat(),
            }]).to_csv(social_path, index=False)
            pd.DataFrame([
                {"exchange": "KRX", "ticker": "005930.KS", "timestamp_utc": bar_before.isoformat(), "close": 100.0},
                {"exchange": "KRX", "ticker": "005930.KS", "timestamp_utc": bar_after.isoformat(), "close": 110.0},
            ]).to_csv(market_path, index=False)
            aligned = align_social_with_prices(social_path, market_path, output_path)
            self.assertEqual(len(aligned), 1)
            self.assertAlmostEqual(float(aligned.loc[0, "price_close"]), 100.0)
            self.assertEqual(aligned.loc[0, "price_alignment_status"], "matched")
            self.assertTrue(output_path.exists())

    def test_moomoo_search_uses_one_bounded_query_for_both_public_feed_paths(self):
        queries = _moomoo_queries("0700.HK")
        self.assertEqual(len(queries), 1)
        self.assertIn("site:moomoo.com/community/feed", queries[0])
        self.assertIn("site:moomoo.com/hans/community/feed", queries[0])
        self.assertTrue("騰訊" in queries[0] or "Tencent" in queries[0])
        self.assertLessEqual(len(queries[0].split()), 32)

    def test_moomoo_collection_uses_async_run_not_sync_run(self):
        from unittest.mock import patch
        import collectors.apify_collector as collector

        with patch.object(collector, "start_actor_run", return_value={"id": "run-1", "dataset_id": "ds-1"}) as start, \
             patch.object(collector, "get_actor_run", return_value={"status": "SUCCEEDED", "defaultDatasetId": "ds-1"}), \
             patch.object(collector, "get_dataset_items", return_value=[]), \
             patch.object(collector, "save_json"), \
             patch.object(collector, "run_actor", side_effect=AssertionError("sync path must not be used")), \
             patch.object(collector.time, "sleep"):
            errors = []
            collector.collect_moomoo(errors)
            start.assert_called_once()
            self.assertFalse(any("sync path" in error for error in errors))

    def test_moomoo_normalizes_recent_ticker_matched_public_post(self):
        query = _moomoo_queries("0700.HK")[0]
        today = datetime.now(timezone.utc).strftime("%b %d, %Y")
        rows = [{
            "searchQuery": {"term": query},
            "organicResults": [{
                "url": "https://www.moomoo.com/community/feed/tencent-update-117123456789012",
                "title": "Tencent (00700.HK) investors discuss results",
                "description": "Tencent and 00700.HK shares drew attention today",
                "date": today,
                "author": "test_author",
                "websiteContent": {"text": "Tencent (00700.HK) outlook is positive. 1.2K Views 250 Likes 35 Shares 3.4K Followers"},
            }],
        }]
        result = normalize_moomoo(rows, cutoff=self.now - timedelta(days=10))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source"], "MOOMOO")
        self.assertEqual(result[0]["ticker"], "0700.HK")
        self.assertEqual(result[0]["author"], "test_author")
        self.assertEqual(result[0]["views"], 1200)
        self.assertEqual(result[0]["likes"], 250)
        self.assertEqual(result[0]["reposts"], 35)
        self.assertEqual(result[0]["author_followers"], 3400)
        self.assertEqual(result[0]["sentiment_text"], result[0]["text"])

    def test_moomoo_discards_posts_outside_exact_ten_day_window(self):
        query = _moomoo_queries("0700.HK")[0]
        old_date = (datetime.now(timezone.utc) - timedelta(days=12)).strftime("%b %d, %Y")
        rows = [{
            "searchQuery": {"term": query},
            "organicResults": [{
                "url": "https://www.moomoo.com/community/feed/tencent-old-117123456789013",
                "title": "Tencent (00700.HK) old discussion",
                "description": "Tencent and 00700.HK",
                "date": old_date,
                "websiteContent": {"text": "Tencent old discussion"},
            }],
        }]
        self.assertEqual(normalize_moomoo(rows, cutoff=self.now - timedelta(days=10)), [])

    def test_moomoo_rejects_non_community_and_unmatched_pages(self):
        query = _moomoo_queries("0700.HK")[0]
        rows = [{
            "searchQuery": {"term": query},
            "organicResults": [
                {"url": "https://www.moomoo.com/quote/00700-HK", "title": "Tencent quote", "description": "Tencent", "date": "Nov 27, 2026"},
                {"url": "https://www.moomoo.com/community/feed/other-post-117123456789012", "title": "Nvidia outlook", "description": "Nvidia only", "date": "Nov 27, 2026"},
                {"url": "https://www.example.com/community/feed/117123456789012", "title": "Tencent", "description": "Tencent discussion", "date": "Nov 27, 2026"},
            ],
        }]
        self.assertEqual(normalize_moomoo(rows, cutoff=self.now - timedelta(days=10)), [])

    def test_telegram_url_only_message_keeps_preview_out_of_sentiment_text(self):
        rows = [{
            "recordType": "message", "keyword": "삼성전자", "channelUsername": "stock_messenger",
            "messageId": 101, "date": self.recent,
            "text": "https://news.example.com/article/1",
            "linkPreview": {"title": "삼성전자 earnings outlook", "description": "News preview only"},
        }]
        result = normalize_telegram(rows, "KRX", cutoff=self.now - timedelta(days=10))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], "https://news.example.com/article/1")
        self.assertEqual(result[0]["sentiment_text"], "")
        self.assertIn("삼성전자 earnings outlook", result[0]["context_text"])

    def test_telegram_input_is_configured_for_both_exchanges(self):
        self.assertEqual(set(TELEGRAM_CHANNELS), {"HKEX", "KRX"})
        kr = telegram_input_for_exchange("KRX")
        self.assertEqual(kr["country"], "kr")
        self.assertEqual(kr["language"], "ko")
        hk = telegram_input_for_exchange("HKEX")
        self.assertEqual(hk["country"], "hk")
        self.assertEqual(hk["language"], "zh")
        self.assertFalse(hk["discoverChannels"])
        self.assertEqual(hk["channels"], ["StockIntelligence"])
        self.assertEqual(hk["keywords"], [])
        self.assertEqual(hk["maxMessagesPerChannel"], 100)


    def test_hk_telegram_history_splits_one_market_summary_across_tickers(self):
        text = """2026-11-27【即時排行】
--- 上升股份 ---
00700.HK #騰訊控股
即時價: 351.600 (↑10.600 ↑3.109%)
成交量: 3.02千萬
-------
09988.HK #阿里巴巴－Ｗ
即時價: 88.000 (↑5.500 ↑6.667%)
成交量: 1.01億
-------
03690.HK #美團－Ｗ
即時價: 68.000 (↑5.300 ↑8.453%)
成交量: 4.75千萬
-------
00005.HK #匯豐控股
即時價: 129.100 (↓4.200 ↓3.151%)
成交量: 1.59千萬
"""
        rows = [{
            "recordType": "message", "keyword": None,
            "channelUsername": "StockIntelligence", "channelTitle": "智能講股",
            "channelSubscribers": 2355, "messageId": 54472,
            "url": "https://t.me/StockIntelligence/54472",
            "date": self.recent, "text": text, "views": 36, "reactionsTotal": 0,
        }]
        result = normalize_telegram(rows, "HKEX", cutoff=self.now - timedelta(days=10))
        self.assertEqual({row["ticker"] for row in result}, {"0700.HK", "9988.HK", "3690.HK", "0005.HK"})
        by_ticker = {row["ticker"]: row for row in result}
        self.assertIn("00700.HK", by_ticker["0700.HK"]["sentiment_text"])
        self.assertIn("09988.HK", by_ticker["9988.HK"]["sentiment_text"])
        self.assertIn("03690.HK", by_ticker["3690.HK"]["sentiment_text"])
        self.assertIn("00005.HK", by_ticker["0005.HK"]["sentiment_text"])
        self.assertTrue(all(row["channel_subscribers"] == 2355 for row in result))
        self.assertTrue(all(row["text_source"] == "author_message_ticker_excerpt" for row in result))

    def test_hk_telegram_does_not_invent_china_mobile_from_unrelated_ranking_post(self):
        row = {
            "recordType": "message", "keyword": None,
            "channelUsername": "StockIntelligence", "messageId": 54472,
            "date": self.recent,
            "text": "00700.HK #騰訊控股\n即時價: 351.600\n09988.HK #阿里巴巴\n即時價: 88.000",
        }
        result = normalize_telegram([row], "HKEX", cutoff=self.now - timedelta(days=10))
        self.assertEqual({item["ticker"] for item in result}, {"0700.HK", "9988.HK"})
        self.assertNotIn("0941.HK", {item["ticker"] for item in result})

    def test_requirement_one_requires_expected_two_sources_per_exchange(self):
        records = [
            {"exchange": "HKEX", "ticker": "0700.HK", "source": "LIHKG"},
            {"exchange": "HKEX", "ticker": "0700.HK", "source": "TELEGRAM"},
            {"exchange": "KRX", "ticker": "005930.KS", "source": "NAVER"},
            {"exchange": "KRX", "ticker": "005930.KS", "source": "TELEGRAM"},
        ]
        missing_tickers, missing_exchanges = print_collection_summary(records, [])
        self.assertNotIn("HKEX", missing_exchanges)
        self.assertNotIn("KRX", missing_exchanges)
        self.assertIn("9988.HK", missing_tickers)

    def test_aligned_sentiment_uses_author_text_not_link_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            social_path = root / "social_posts_20261127_000000.csv"
            market_path = root / "market_prices.csv"
            output_path = root / "aligned.csv"
            now = pd.Timestamp.now(tz="UTC").floor("min")
            post_time = now - pd.Timedelta(hours=1)
            bar_time = now - pd.Timedelta(hours=2)
            pd.DataFrame([{
                "source": "TELEGRAM", "exchange": "KRX", "ticker": "005930.KS",
                "post_id": "p1", "text": "https://example.com/news",
                "sentiment_text": "", "context_text": "삼성전자 호재 상승 전망",
                "timestamp_utc": post_time.isoformat(),
            }]).to_csv(social_path, index=False)
            pd.DataFrame([{
                "exchange": "KRX", "ticker": "005930.KS", "timestamp_utc": bar_time.isoformat(), "close": 100.0,
            }]).to_csv(market_path, index=False)
            aligned = align_social_with_prices(social_path, market_path, output_path)
            self.assertEqual(len(aligned), 1)
            self.assertEqual(aligned.loc[0, "sentiment_label"], "neutral")
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
