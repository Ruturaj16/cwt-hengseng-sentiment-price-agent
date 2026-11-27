"""Collect 10-day social sentiment data via Apify.

Requirement 1 sources:
  HKEX: LIHKG + Telegram (@StockIntelligence public channel)
  KRX:  Naver Finance + Telegram (named Korean public channels)

Telegram runs asynchronously. HKEX uses the verified channel's recent public
history and splits multi-ticker ranking messages into ticker-specific excerpts.
No-public-preview Telegram groups are excluded from the source configuration.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

from assets import get_all_assets, SOCIAL_LOOKBACK_DAYS

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
load_dotenv(ROOT / ".env")

APIFY_API = "https://api.apify.com/v2"
LIHKG_ACTOR = "claude_code_reviewer/lihkg-scraper"
NAVER_ACTOR = "hgservices/naver-stock-discussion-scraper"
TELEGRAM_ACTOR = "k-data-lab/telegram-channel-scraper"
MOOMOO_SEARCH_ACTOR = "apify/google-search-scraper"

# Local/English company names and cash-tag style terms. Naver also receives
# the exact stock code plus Korean name; Telegram receives all three variants.
ASSET_TERMS: dict[str, list[str]] = {
    # Include display codes used by different HK broker/community platforms.
    "0700.HK": ["騰訊", "腾讯", "騰訊控股", "腾讯控股", "Tencent", "TENCENT", "00700", "0700", "$00700", "$0700"],
    "9988.HK": ["阿里巴巴", "Alibaba", "BABA", "09988", "9988", "$09988", "$9988"],
    "3690.HK": ["美團", "美团", "美團-W", "美团-W", "Meituan", "03690", "3690", "$03690", "$3690"],
    "0005.HK": ["滙豐", "汇丰", "滙豐控股", "汇丰控股", "HSBC", "HSBC Holdings", "00005", "0005", "$00005", "$0005"],
    "0941.HK": ["中國移動", "中国移动", "中移動", "中移动", "China Mobile", "00941", "0941", "$00941", "$0941"],
    "005930.KS": ["삼성전자", "Samsung Electronics", "Samsung", "005930", "$005930"],
    "000660.KS": ["SK하이닉스", "SK Hynix", "Hynix", "000660", "$000660"],
    "035420.KS": ["네이버", "NAVER", "035420", "$035420"],
    "005380.KS": ["현대차", "현대자동차", "Hyundai Motor", "Hyundai", "005380", "$005380"],
    "000270.KS": ["기아", "기아자동차", "Kia", "KIA Motors", "000270", "$000270"],
}

LIHKG_TERMS: dict[str, list[str]] = {
    "0700.HK": ["騰訊", "腾讯", "騰訊控股", "腾讯控股", "Tencent", "00700", "0700", "$0700", "0700.HK"],
    "9988.HK": ["阿里巴巴", "Alibaba", "BABA", "09988", "9988", "$9988", "9988.HK"],
    "3690.HK": ["美團", "美团", "Meituan", "03690", "3690", "$3690", "3690.HK"],
    "0005.HK": ["滙豐", "汇丰", "滙豐控股", "汇丰控股", "HSBC", "00005", "0005", "$0005", "0005.HK"],
    "0941.HK": ["中國移動", "中国移动", "中移動", "中移动", "China Mobile", "00941", "0941", "$0941", "0941.HK"],
}

MOOMOO_TERMS: dict[str, list[str]] = {
    ticker: list(terms) for ticker, terms in ASSET_TERMS.items() if ticker.endswith(".HK")
}

MOOMOO_QUERY_PATHS = ("site:moomoo.com/community/feed", "site:moomoo.com/hans/community/feed")


NAVER_LOCAL_NAMES = {
    "005930.KS": "삼성전자",
    "000660.KS": "SK하이닉스",
    "035420.KS": "네이버",
    "005380.KS": "현대차",
    "000270.KS": "기아",
}

# Public Telegram sources selected for relevant Hong Kong/Korean equity posts.
# Some channels are informational rather than conversational; raw channel
# attribution is retained so the analyst can distinguish their content.
TELEGRAM_CHANNELS = {
    # HKEX: @StockIntelligence is a public Telegram channel with a readable
    # web preview. Its recent market-ranking messages contain multiple HK tickers.
    # Do not include groups that the actor reports as NO_PUBLIC_PREVIEW.
    "HKEX": ["StockIntelligence"],
    "KRX": ["FastStockNews", "stock_messenger", "Jstockclass", "corevalue", "meritz_research"],
}

LIHKG_SEARCH_LIMIT = 12
NAVER_MAX_RESULTS_PER_STOCK = 20
TELEGRAM_MAX_RESULTS_PER_EXCHANGE = 160
TELEGRAM_MAX_MESSAGES_PER_CHANNEL_KEYWORD = 10
TELEGRAM_POLL_SECONDS = 4
TELEGRAM_MAX_WAIT_SECONDS = 150

TERMINAL_RUN_STATES = {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}


def require_apify_token() -> str:
    token = os.getenv("APIFY_TOKEN")
    if not token:
        raise RuntimeError("APIFY_TOKEN is missing. Add it to the project .env file.")
    return token


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def cutoff_utc(reference: datetime | None = None) -> datetime:
    return (reference or utc_now()) - timedelta(days=SOCIAL_LOOKBACK_DAYS)


def parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return None
        return parsed.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        return None


def safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, str):
            value = value.replace(",", "").strip()
        return int(float(value))
    except (ValueError, TypeError, OverflowError):
        return None


def _contains_term(text: str, term: str) -> bool:
    """Match CJK/Korean substrings and whole-word Latin/ticker terms."""
    text = str(text or "")
    term = str(term or "").strip()
    if not term:
        return False
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", term):
        return term.casefold() in text.casefold()
    pattern = r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _normalise_keyword(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def run_actor(actor_id: str, actor_input: dict[str, Any]) -> list[dict[str, Any]]:
    """Run small LIHKG/Naver jobs synchronously and return dataset rows."""
    token = require_apify_token()
    actor_path = actor_id.replace("/", "~")
    url = f"{APIFY_API}/acts/{actor_path}/run-sync-get-dataset-items"
    response = requests.post(
        url,
        params={"token": token, "format": "json"},
        headers={"Content-Type": "application/json"},
        json=actor_input,
        timeout=240,
    )
    if not response.ok:
        raise RuntimeError(f"Actor {actor_id} failed: HTTP {response.status_code}: {response.text[:1000]}")
    rows = response.json()
    if not isinstance(rows, list):
        raise RuntimeError(f"Unexpected dataset response from {actor_id}; expected a JSON list")
    return rows


def save_json(data: Any, filename: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / filename
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
    print(f"Saved JSON: {path}")
    return path


def normalize_lihkg(rows: list[dict[str, Any]], ticker: str, cutoff: datetime | None = None) -> list[dict[str, Any]]:
    """Keep only recent original LIHKG threads, not replies or off-topic hits."""
    minimum = cutoff or cutoff_utc()
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    terms = LIHKG_TERMS.get(ticker, [])

    for row in rows:
        # Thread-mode also emits replies. Originals carry a title and/or URL.
        thread_id = row.get("thread_id")
        if not thread_id or not (row.get("title") or row.get("thread_url")):
            continue
        original_timestamp = row.get("created_at")
        parsed = parse_timestamp(original_timestamp)
        if parsed is None or parsed < minimum:
            continue

        title = str(row.get("title") or "").strip()
        body = str(row.get("own_text") or row.get("content") or "").strip()
        text = " ".join(part for part in (title, body) if part).strip()
        if not text:
            continue
        matched = [term for term in terms if _contains_term(title + " " + body, term)]
        if not matched:
            continue

        post_id = str(thread_id)
        if post_id in seen:
            continue
        seen.add(post_id)

        records.append({
            "source": "LIHKG",
            "exchange": "HKEX",
            "ticker": ticker,
            "post_id": post_id,
            "text": text,
            "sentiment_text": text,
            "timestamp_utc": parsed.isoformat(),
            "timestamp_precision": "second",
            "source_timestamp": original_timestamp,
            "likes": safe_int(row.get("like_count")),
            "dislikes": safe_int(row.get("dislike_count")),
            "reposts": None,
            "views": None,
            "author": row.get("author"),
            "author_followers": None,
            "channel_subscribers": None,
            "url": row.get("thread_url"),
            "title": title,
            "matched_keywords": matched,
            "raw_source_mode": row.get("source_mode") or "thread",
        })
    return records


def normalize_naver(rows: list[dict[str, Any]], cutoff: datetime | None = None) -> list[dict[str, Any]]:
    """Normalize Naver posts, excluding automated price-alert rows."""
    minimum = cutoff or cutoff_utc()
    allowed = {asset["ticker"].replace(".KS", ""): asset["ticker"] for asset in get_all_assets() if asset["exchange"] == "KRX"}
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for row in rows:
        if row.get("type") != "post":
            continue
        if str(row.get("postType") or "").casefold() in {"itemnewsprice", "autoprice", "pricealert"}:
            continue
        code = str(row.get("stockCode") or "").strip().zfill(6)
        ticker = allowed.get(code)
        if not ticker:
            continue
        parsed = parse_timestamp(row.get("writtenAt"))
        if parsed is None or parsed < minimum:
            continue

        post_id = str(row.get("postId") or "").strip()
        key = (ticker, post_id)
        if not post_id or key in seen:
            continue
        title = str(row.get("title") or "").strip()
        body = str(row.get("text") or "").strip()
        text = " ".join(part for part in (title, body) if part).strip()
        if not text:
            continue
        seen.add(key)

        records.append({
            "source": "NAVER",
            "exchange": "KRX",
            "ticker": ticker,
            "post_id": post_id,
            "text": text,
            "sentiment_text": text,
            "timestamp_utc": parsed.isoformat(),
            "timestamp_precision": "second",
            "source_timestamp": row.get("writtenAt"),
            "likes": safe_int(row.get("likes")),
            "dislikes": safe_int(row.get("dislikes")),
            "reposts": None,
            "views": safe_int(row.get("views")),
            "author": row.get("author"),
            "author_followers": None,
            "channel_subscribers": None,
            "url": row.get("url"),
            "title": title,
            "matched_keywords": [code, row.get("stockName") or NAVER_LOCAL_NAMES.get(ticker)],
            "raw_source_mode": row.get("postType") or "post",
        })
    return records


def telegram_input_for_exchange(exchange: str) -> dict[str, Any]:
    """Build one bounded exchange-specific Telegram batch using named public groups/channels."""
    if exchange not in TELEGRAM_CHANNELS:
        raise ValueError(f"Unsupported Telegram exchange: {exchange}")
    tickers = [asset["ticker"] for asset in get_all_assets() if asset["exchange"] == exchange]
    # StockIntelligence publishes multi-ticker market-ranking posts. Export its
    # bounded recent history once, then split each post by explicit ticker/name
    # matches locally. KRX continues using keyword searches across its channels.
    keywords = [] if exchange == "HKEX" else [term for ticker in tickers for term in ASSET_TERMS[ticker]]
    return {
        "keywords": keywords,
        "channels": TELEGRAM_CHANNELS[exchange],
        "discoverChannels": False,
        "resultType": "messages",
        "since": f"{SOCIAL_LOOKBACK_DAYS} days",
        "maxResults": 100 if exchange == "HKEX" else TELEGRAM_MAX_RESULTS_PER_EXCHANGE,
        "maxMessagesPerChannel": 100 if exchange == "HKEX" else TELEGRAM_MAX_MESSAGES_PER_CHANNEL_KEYWORD,
        "onlyNewMessages": False,
        "country": "hk" if exchange == "HKEX" else "kr",
        "language": "zh" if exchange == "HKEX" else "ko",
    }


def _telegram_keyword_map(exchange: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for asset in get_all_assets():
        if asset["exchange"] != exchange:
            continue
        ticker = asset["ticker"]
        for term in ASSET_TERMS[ticker]:
            mapping[_normalise_keyword(term)] = ticker
    return mapping


def _map_telegram_ticker(row: dict[str, Any], exchange: str) -> str | None:
    keyword_map = _telegram_keyword_map(exchange)
    candidates = [row.get("keyword")]
    matched_text = row.get("matchedText")
    if isinstance(matched_text, list):
        candidates.extend(matched_text)
    elif matched_text:
        candidates.append(matched_text)
    for candidate in candidates:
        ticker = keyword_map.get(_normalise_keyword(candidate))
        if ticker:
            return ticker

    # Defensive fallback for actor output variants without the keyword field.
    text = str(row.get("text") or "")
    for asset in get_all_assets():
        if asset["exchange"] != exchange:
            continue
        if any(_contains_term(text, term) for term in ASSET_TERMS[asset["ticker"]]):
            return asset["ticker"]
    return None


def _telegram_text_tickers(text: str, exchange: str) -> dict[str, list[str]]:
    """Return every assigned ticker explicitly mentioned in a Telegram message."""
    matches: dict[str, list[str]] = {}
    for asset in get_all_assets():
        if asset["exchange"] != exchange:
            continue
        ticker = asset["ticker"]
        found = [term for term in ASSET_TERMS[ticker] if _contains_term(text, term)]
        if found:
            matches[ticker] = found
    return matches


def _telegram_ticker_excerpt(text: str, ticker: str) -> str:
    """Extract a ticker-specific block from multi-ticker market-ranking messages."""
    lines = str(text or "").splitlines()
    terms = ASSET_TERMS.get(ticker, [])
    matching_lines = [i for i, line in enumerate(lines) if any(_contains_term(line, term) for term in terms)]
    if not matching_lines:
        return str(text or "").strip()

    excerpts: list[str] = []
    separators = re.compile(r"^\s*(?:[-=]{3,}|_{3,})\s*$")
    section_markers = ("上升股份", "下跌股份", "升幅排名", "跌幅排名", "top gain", "top lose", "gainers", "losers")
    for index in matching_lines:
        start = index
        for previous in range(index - 1, max(-1, index - 5), -1):
            if any(marker.casefold() in lines[previous].casefold() for marker in section_markers):
                start = previous
                break
            if separators.match(lines[previous]):
                break
        finish = min(len(lines), index + 5)
        for nxt in range(index + 1, min(len(lines), index + 7)):
            if separators.match(lines[nxt]):
                finish = nxt
                break
        block = "\n".join(line.rstrip() for line in lines[start:finish]).strip()
        if block and block not in excerpts:
            excerpts.append(block)
    return "\n\n".join(excerpts) if excerpts else str(text or "").strip()


def normalize_telegram(rows: list[dict[str, Any]], exchange: str, cutoff: datetime | None = None) -> list[dict[str, Any]]:
    """Normalize recent Telegram messages and split multi-ticker posts by ticker."""
    minimum = cutoff or cutoff_utc()
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for row in rows:
        if row.get("recordType") not in (None, "message"):
            continue
        original_timestamp = row.get("date") or row.get("timestamp")
        parsed = parse_timestamp(original_timestamp)
        if parsed is None or parsed < minimum:
            continue

        text = str(row.get("text") or "").strip()
        if not text:
            continue
        preview = row.get("linkPreview") if isinstance(row.get("linkPreview"), dict) else {}
        preview_title = str(preview.get("title") or "").strip()
        preview_description = str(preview.get("description") or "").strip()
        context_text = " ".join(part for part in (preview_title, preview_description) if part).strip()
        url_only = bool(re.fullmatch(r"(?:https?://\S+\s*)+", text, flags=re.IGNORECASE))
        text_matches = _telegram_text_tickers(text, exchange)
        keyword_ticker = _map_telegram_ticker(row, exchange)
        # A keyword-matched record is accepted only if the actor's match maps
        # to this exchange; any additional tickers must be explicit in the text.
        candidates = dict(text_matches)
        if keyword_ticker and keyword_ticker not in candidates:
            candidates[keyword_ticker] = [str(row.get("keyword") or "actor_keyword_match")]
        if not candidates:
            continue

        channel = str(row.get("channelUsername") or row.get("channelTitle") or "").strip()
        source_post_id = str(row.get("messageId") or row.get("id") or "").strip()
        if not source_post_id:
            digest = hashlib.sha1(f"{channel}|{parsed.isoformat()}|{text}".encode("utf-8")).hexdigest()[:16]
            source_post_id = f"{channel}:{digest}"
        post_id = f"{channel}:{source_post_id}" if channel and not source_post_id.startswith(f"{channel}:") else source_post_id

        forwards = row.get("forwards")
        if forwards is None:
            forwards = row.get("forwardCount")
        reactions = row.get("reactionsTotal")
        if reactions is None and isinstance(row.get("reactions"), list):
            reactions = sum(safe_int(item.get("count")) or 0 for item in row["reactions"] if isinstance(item, dict))

        for ticker, matched_terms in candidates.items():
            unique_key = (ticker, channel.casefold(), post_id)
            if unique_key in seen:
                continue
            seen.add(unique_key)
            excerpt = "" if url_only else _telegram_ticker_excerpt(text, ticker)
            records.append({
                "source": "TELEGRAM",
                "exchange": exchange,
                "ticker": ticker,
                "post_id": post_id,
                "source_message_id": source_post_id,
                "text": text,
                "sentiment_text": excerpt,
                "context_text": context_text,
                "text_source": ("link_only" if url_only else
                                "author_message_ticker_excerpt" if len(candidates) > 1 else "author_message"),
                "timestamp_utc": parsed.isoformat(),
                "timestamp_precision": "second",
                "source_timestamp": original_timestamp,
                "likes": safe_int(reactions),
                "dislikes": None,
                "reposts": safe_int(forwards),
                "views": safe_int(row.get("views")),
                "author": row.get("authorSignature") or row.get("author"),
                "author_followers": safe_int(row.get("authorFollowers") or row.get("author_followers")),
                "channel_subscribers": safe_int(row.get("channelSubscribers")),
                "url": row.get("url"),
                "title": row.get("channelTitle"),
                "channel_username": row.get("channelUsername"),
                "matched_keywords": matched_terms,
                "raw_source_mode": "telegram_recent_channel_history_ticker_excerpt" if exchange == "HKEX" else "telegram_keyword_search_named_channels",
            })
    return records


def _date_from_moomoo(value: Any, reference: datetime | None = None) -> tuple[datetime | None, str | None]:
    """Parse Google/Moomoo date labels; date-only values are anchored at HK midnight."""
    if not value:
        return None, None
    ref = reference or utc_now()
    text = str(value).strip()
    hkt = ZoneInfo("Asia/Hong_Kong")

    # ISO dates/timestamps first.
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.astimezone(timezone.utc), "second"
        if re.search(r"\d{1,2}:\d{2}", text):
            return parsed.replace(tzinfo=hkt).astimezone(timezone.utc), "minute"
        return datetime.combine(parsed.date(), datetime.min.time(), tzinfo=hkt).astimezone(timezone.utc), "date"
    except ValueError:
        pass

    local_today = ref.astimezone(hkt).date()
    low = text.casefold()
    relative = re.search(r"(\d+)\s+(day|days|week|weeks|hour|hours)\s+ago", low)
    if relative:
        amount = int(relative.group(1))
        unit = relative.group(2)
        delta = timedelta(days=amount * (7 if unit.startswith("week") else 1))
        if unit.startswith("hour"):
            parsed = ref - timedelta(hours=amount)
            return parsed.astimezone(timezone.utc), "hour"
        day = local_today - delta
        return datetime.combine(day, datetime.min.time(), tzinfo=hkt).astimezone(timezone.utc), "date"
    if low in {"today", "just now", "now"}:
        return datetime.combine(local_today, datetime.min.time(), tzinfo=hkt).astimezone(timezone.utc), "date"
    if low == "yesterday":
        day = local_today - timedelta(days=1)
        return datetime.combine(day, datetime.min.time(), tzinfo=hkt).astimezone(timezone.utc), "date"

    # Moomoo/Google often render month names or numeric dates without a clock.
    formats = ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%m/%d/%Y")
    for fmt in formats:
        try:
            day = datetime.strptime(text, fmt).date()
            return datetime.combine(day, datetime.min.time(), tzinfo=hkt).astimezone(timezone.utc), "date"
        except ValueError:
            continue
    # A relative date with an explicit clock is more precise than a date-only label.
    clock_match = re.search(r"(today|yesterday)\s+(\d{1,2}:\d{2})", low)
    if clock_match:
        day = local_today if clock_match.group(1) == "today" else local_today - timedelta(days=1)
        hh, mm = map(int, clock_match.group(2).split(":"))
        parsed = datetime.combine(day, datetime.min.time().replace(hour=hh, minute=mm), tzinfo=hkt)
        return parsed.astimezone(timezone.utc), "minute"
    return None, None


def _query_ticker_for_moomoo(row: dict[str, Any], query_map: dict[str, str]) -> str | None:
    query = row.get("searchQuery")
    if isinstance(query, dict):
        query = query.get("term") or query.get("query")
    query = query or row.get("searchQueryTerm") or row.get("input") or row.get("query")
    if query:
        normal = _normalise_keyword(query)
        if normal in query_map:
            return query_map[normal]
    return None


def normalize_moomoo(rows: list[dict[str, Any]], cutoff: datetime | None = None) -> list[dict[str, Any]]:
    """Normalize recent, ticker-specific public Moomoo Community feed posts."""
    minimum = cutoff or cutoff_utc()
    hk_assets = [asset for asset in get_all_assets() if asset["exchange"] == "HKEX"]
    query_map: dict[str, str] = {}
    for asset in hk_assets:
        for query in _moomoo_queries(asset["ticker"]):
            query_map[_normalise_keyword(query)] = asset["ticker"]

    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for page in rows:
        if not isinstance(page, dict):
            continue
        page_ticker = _query_ticker_for_moomoo(page, query_map)
        organic = page.get("organicResults")
        if not isinstance(organic, list):
            organic = [page] if page.get("url") else []

        for result in organic:
            if not isinstance(result, dict):
                continue
            url = str(result.get("url") or "").strip()
            low_url = url.casefold()
            if "moomoo.com" not in low_url or "/community/feed/" not in low_url:
                continue
            title = str(result.get("title") or "").strip()
            description = str(result.get("description") or result.get("snippet") or "").strip()
            page_content = result.get("websiteContent") or result.get("website_content") or {}
            if isinstance(page_content, dict):
                full_text = str(page_content.get("text") or page_content.get("markdown") or "").strip()
            else:
                full_text = str(page_content or "").strip()
            if full_text:
                for marker in ("Disclaimer: Community is offered", "免责声明", "All investments involve risk"):
                    if marker in full_text:
                        full_text = full_text.split(marker, 1)[0].strip()
                text = full_text[:12000]
                text_source = "moomoo_public_page"
            else:
                text = " ".join(part for part in (title, description) if part).strip()
                text_source = "google_result_snippet"
            if not text:
                continue

            haystack = " ".join((title, description, text, url))
            # Query metadata narrows the candidate, but explicit asset text is
            # still mandatory before assigning sentiment to a ticker.
            candidate_tickers = [page_ticker] if page_ticker else []
            candidate_tickers.extend(asset["ticker"] for asset in hk_assets if asset["ticker"] not in candidate_tickers)
            ticker = None
            matched_by_ticker: list[str] = []
            for candidate in candidate_tickers:
                matches = [term for term in MOOMOO_TERMS[candidate] if _contains_term(haystack, term)]
                if matches:
                    ticker = candidate
                    matched_by_ticker = matches
                    break
            if not ticker:
                continue

            date_raw = result.get("publishedAt") or result.get("date") or result.get("dateText")
            parsed, precision = _date_from_moomoo(date_raw)
            if parsed is None or parsed < minimum or parsed > utc_now():
                continue
            if precision == "date":
                cutoff_hk_date = minimum.astimezone(ZoneInfo("Asia/Hong_Kong")).date()
                if parsed.astimezone(ZoneInfo("Asia/Hong_Kong")).date() <= cutoff_hk_date:
                    continue

            post_match = re.search(r"/(\d{8,})/?(?:\?.*)?$", url)
            post_id = post_match.group(1) if post_match else hashlib.sha1(url.encode("utf-8")).hexdigest()[:18]
            unique_key = (ticker, url)
            if unique_key in seen:
                continue
            seen.add(unique_key)

            def metric(patterns: tuple[str, ...]) -> int | None:
                for pattern in patterns:
                    match = re.search(pattern, haystack, flags=re.IGNORECASE)
                    if match:
                        return _compact_count(match.group(1))
                return None

            views = safe_int(result.get("views")) or metric((r"([\d,.]+\s*(?:萬|万|億|亿|萬|万|K|M|B)?)\s*(?:瀏覽|浏览|Views?)",))
            likes = safe_int(result.get("likes")) or metric((r"([\d,.]+)\s*(?:Likes?|個讚|个赞)", r"(?:Likes?|讚|赞)\s*([\d,.]+\s*(?:萬|万|K|M|B)?)"))
            followers = safe_int(result.get("authorFollowers") or result.get("followers")) or metric((r"([\d,.]+\s*(?:萬|万|K|M|B)?)\s*(?:粉絲|粉丝|Followers?)",))
            reposts = safe_int(result.get("reposts") or result.get("shares")) or metric((r"([\d,.]+\s*(?:萬|万|K|M|B)?)\s*(?:Shares?|轉發|转发|공유)",))
            comments = safe_int(result.get("comments")) or metric((r"(?:評論|评论|Comments?)\s*[（(]?\s*([\d,.]+\s*(?:萬|万|K|M|B)?)",))
            author = result.get("author") or result.get("authorName")

            records.append({
                "source": "MOOMOO", "exchange": "HKEX", "ticker": ticker,
                "post_id": str(post_id), "text": text, "sentiment_text": text,
                "context_text": description, "text_source": text_source,
                "timestamp_utc": parsed.isoformat(), "timestamp_precision": precision,
                "source_timestamp": date_raw, "likes": likes, "dislikes": None,
                "reposts": reposts, "views": views,
                "comments": comments, "author": author, "author_followers": followers,
                "channel_subscribers": None, "url": url, "title": title,
                "matched_keywords": matched_by_ticker,
                "raw_source_mode": "apify_google_search_moomoo_community",
            })
    return records


def _compact_count(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).replace(",", "").strip().upper()
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(萬|万|億|亿|만|억|천|K|M|B)?", text)
    if not match:
        return safe_int(text)
    number = float(match.group(1))
    suffix = match.group(2)
    factor = {"萬": 10000, "万": 10000, "만": 10000, "億": 100000000, "亿": 100000000, "억": 100000000, "천": 1000, "K": 1000, "M": 1000000, "B": 1000000000}.get(suffix, 1)
    return int(number * factor)


def _moomoo_queries(ticker: str) -> list[str]:
    """Build one bounded Google query covering both public community paths.

    The previous implementation made two searches per ticker (10 total) and
    then asked the actor to crawl every result page. One combined query per
    ticker halves the SERP work while retaining both public feed paths.
    """
    terms = MOOMOO_TERMS[ticker]
    # Use a concise but multilingual alias set so each query stays below
    # Google's 32-word query limit. Final ticker assignment still requires an
    # explicit match in the result's title/body/URL.
    selected: list[str] = []
    for term in terms:
        if term not in selected:
            selected.append(term)
        if len(selected) >= 6:
            break
    expression = " OR ".join(f'"{term}"' if " " in term else term for term in selected)
    sites = "(site:moomoo.com/community/feed OR site:moomoo.com/hans/community/feed)"
    return [f'{sites} ({expression})']


def _moomoo_query(ticker: str) -> str:
    """Compatibility helper returning the standard community feed query."""
    return _moomoo_queries(ticker)[0]


MOOMOO_POLL_SECONDS = 5
MOOMOO_MAX_WAIT_SECONDS = 210


def collect_moomoo(errors: list[str]) -> list[dict[str, Any]]:
    """Collect Moomoo Community via a bounded asynchronous Apify run.

    Never use run-sync-get-dataset-items here: the website-content add-on can
    take longer than Requests' read timeout. The async endpoint returns a run
    ID immediately, then this function polls the run and downloads its dataset
    only after the actor has succeeded.
    """
    print("\nCollecting Moomoo Community (HKEX social source 2)...")
    cutoff = cutoff_utc()
    queries = [query for asset in get_all_assets() if asset["exchange"] == "HKEX"
               for query in _moomoo_queries(asset["ticker"])]
    actor_input = {
        "queries": "\n".join(queries),
        "maxPagesPerQuery": 1,
        "countryCode": "hk",
        "languageCode": "zh-CN",
        # This is a supported Google Search Scraper input. It narrows search
        # results before scraping; normalize_moomoo independently enforces
        # the exact rolling 10-day UTC cutoff on each returned post.
        "afterDate": (cutoff - timedelta(days=1)).date().isoformat(),
        "websiteContentScraper": {"enable": True},
        "focusOnPaidAds": False,
        "saveHtml": False,
        "saveHtmlToKeyValueStore": False,
    }
    run_id: str | None = None
    try:
        print(f"  Starting one asynchronous Apify run for {len(queries)} HKEX tickers")
        run = start_actor_run(MOOMOO_SEARCH_ACTOR, actor_input)
        run_id = str(run["id"])
        print(f"  Moomoo Apify run ID: {run_id}")
        deadline = time.monotonic() + MOOMOO_MAX_WAIT_SECONDS
        last_message = None
        run_data: dict[str, Any] = {}
        while time.monotonic() < deadline:
            run_data = get_actor_run(run_id)
            status = str(run_data.get("status") or "").upper()
            message = str(run_data.get("statusMessage") or "").strip()
            if message and message != last_message:
                print(f"  Moomoo: {status or 'RUNNING'} — {message}")
                last_message = message
            if status == "SUCCEEDED":
                break
            if status in TERMINAL_RUN_STATES:
                raise RuntimeError(f"Apify Moomoo run ended with {status}: {message or 'No status message'}")
            time.sleep(MOOMOO_POLL_SECONDS)
        else:
            # Stop the actor at the bounded wait rather than leaving a costly
            # website-content crawl running after the command exits.
            abort_actor_run(run_id)
            raise TimeoutError(
                f"Moomoo Apify run {run_id} did not finish within "
                f"{MOOMOO_MAX_WAIT_SECONDS} seconds; run was asked to abort."
            )

        dataset_id = run_data.get("defaultDatasetId") or run.get("dataset_id")
        if not dataset_id:
            raise RuntimeError(f"Moomoo run {run_id} succeeded without a dataset ID")
        rows = get_dataset_items(str(dataset_id))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_json(rows, f"moomoo_raw_{stamp}.json")
        records = normalize_moomoo(rows, cutoff=cutoff)
        print(f"  Moomoo: {len(records)} relevant recent community posts across HKEX assets")
        for asset in [item for item in get_all_assets() if item["exchange"] == "HKEX"]:
            count = sum(1 for row in records if row["ticker"] == asset["ticker"])
            print(f"    {asset['ticker']}: {count} Moomoo posts")
        if not records:
            errors.append("MOOMOO: search completed, but returned no recent ticker-matched community posts")
        return records
    except Exception as exc:
        errors.append(f"MOOMOO: {type(exc).__name__}: {exc}")
        print(f"  ERROR Moomoo{f' (run {run_id})' if run_id else ''}: {exc}")
        return []


def start_actor_run(actor_id: str, actor_input: dict[str, Any]) -> dict[str, Any]:
    token = require_apify_token()
    actor_path = actor_id.replace("/", "~")
    response = requests.post(
        f"{APIFY_API}/acts/{actor_path}/runs",
        params={"token": token},
        headers={"Content-Type": "application/json"},
        json=actor_input,
        timeout=30,
    )
    if not response.ok:
        raise RuntimeError(f"Could not start {actor_id}: HTTP {response.status_code}: {response.text[:1000]}")
    data = response.json().get("data", {})
    run_id = data.get("id")
    if not run_id:
        raise RuntimeError(f"Apify did not return a run ID for {actor_id}: {response.text[:500]}")
    return {"id": run_id, "dataset_id": data.get("defaultDatasetId"), "status": data.get("status")}


def get_actor_run(run_id: str) -> dict[str, Any]:
    response = requests.get(
        f"{APIFY_API}/actor-runs/{run_id}",
        params={"token": require_apify_token()},
        timeout=20,
    )
    response.raise_for_status()
    return response.json().get("data", {})


def get_dataset_items(dataset_id: str) -> list[dict[str, Any]]:
    response = requests.get(
        f"{APIFY_API}/datasets/{dataset_id}/items",
        params={"token": require_apify_token(), "format": "json", "clean": "true", "limit": 1000},
        timeout=30,
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise RuntimeError("Telegram dataset response was not a JSON list")
    return rows


def abort_actor_run(run_id: str) -> None:
    """Best-effort cancellation when our bounded wait expires."""
    try:
        requests.post(
            f"{APIFY_API}/actor-runs/{run_id}/abort",
            params={"token": require_apify_token()},
            timeout=15,
        )
    except requests.RequestException:
        pass


def collect_telegram(
    errors: list[str], exchanges: tuple[str, ...] = ("HKEX", "KRX")
) -> list[dict[str, Any]]:
    """Collect named public Telegram channels asynchronously for selected exchanges.

    On a bounded timeout, read the current dataset before requesting an abort so
    already-pushed messages are not discarded.
    """
    print("\nCollecting Telegram (second social source for HKEX and KRX)...")
    runs: dict[str, dict[str, Any]] = {}
    all_records: list[dict[str, Any]] = []

    for exchange in exchanges:
        try:
            actor_input = telegram_input_for_exchange(exchange)
            print(f"  Starting {exchange}: {len(actor_input['keywords'])} ticker/cashtag/company terms; "
                  f"{len(actor_input['channels'])} named public channels/groups; discovery disabled")
            runs[exchange] = start_actor_run(TELEGRAM_ACTOR, actor_input)
            print(f"  {exchange} run ID: {runs[exchange]['id']}")
        except Exception as exc:
            errors.append(f"TELEGRAM {exchange} start: {type(exc).__name__}: {exc}")
            print(f"  ERROR {exchange}: {exc}")

    pending = set(runs)
    deadline = time.monotonic() + TELEGRAM_MAX_WAIT_SECONDS

    while pending and time.monotonic() < deadline:
        for exchange in list(pending):
            run_id = runs[exchange]["id"]
            try:
                run_data = get_actor_run(run_id)
                status = str(run_data.get("status") or "").upper()
                message = run_data.get("statusMessage") or ""
                if status in {"READY", "RUNNING"}:
                    if message:
                        print(f"  {exchange}: {status} — {message}")
                    continue
                if status == "SUCCEEDED":
                    dataset_id = run_data.get("defaultDatasetId") or runs[exchange].get("dataset_id")
                    if not dataset_id:
                        raise RuntimeError("Run succeeded but no default dataset ID was returned")
                    rows = get_dataset_items(dataset_id)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_json(rows, f"telegram_raw_{exchange}_{stamp}.json")
                    records = normalize_telegram(rows, exchange)
                    all_records.extend(records)
                    print(f"  {exchange}: {len(records)} valid recent ticker-matched messages")
                    pending.remove(exchange)
                elif status in TERMINAL_RUN_STATES:
                    # A failed/aborted run may still have useful dataset rows.
                    dataset_id = run_data.get("defaultDatasetId") or runs[exchange].get("dataset_id")
                    if dataset_id:
                        rows = get_dataset_items(dataset_id)
                        if rows:
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            save_json(rows, f"telegram_raw_{exchange}_{stamp}.json")
                            partial = normalize_telegram(rows, exchange)
                            all_records.extend(partial)
                            print(f"  {exchange}: recovered {len(partial)} recent messages from {status} run")
                    errors.append(f"TELEGRAM {exchange}: run ended with {status}: {message or 'No status message'}")
                    pending.remove(exchange)
                else:
                    print(f"  {exchange}: status={status or 'UNKNOWN'} {message}")
            except Exception as exc:
                errors.append(f"TELEGRAM {exchange}: {type(exc).__name__}: {exc}")
                print(f"  ERROR {exchange}: {exc}")
                pending.discard(exchange)
        if pending:
            time.sleep(TELEGRAM_POLL_SECONDS)

    for exchange in list(pending):
        run_id = runs[exchange]["id"]
        dataset_id = runs[exchange].get("dataset_id")
        try:
            # Apify writes dataset items incrementally; recover them before abort.
            if dataset_id:
                rows = get_dataset_items(dataset_id)
                if rows:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_json(rows, f"telegram_raw_{exchange}_{stamp}.json")
                    partial = normalize_telegram(rows, exchange)
                    all_records.extend(partial)
                    print(f"  {exchange}: recovered {len(partial)} recent messages before abort")
        except Exception as exc:
            errors.append(f"TELEGRAM {exchange} partial dataset read: {type(exc).__name__}: {exc}")
        abort_actor_run(run_id)
        errors.append(f"TELEGRAM {exchange}: exceeded {TELEGRAM_MAX_WAIT_SECONDS}s wait; abort requested for run {run_id}")
        print(f"  ERROR {exchange}: exceeded bounded wait; partial results retained where available")

    return all_records


def collect_lihkg(errors: list[str]) -> list[dict[str, Any]]:
    print("\nCollecting LIHKG (HKEX social source 1)...")
    all_records: list[dict[str, Any]] = []
    for ticker, terms in LIHKG_TERMS.items():
        try:
            search_rows = run_actor(LIHKG_ACTOR, {
                "mode": "search",
                "keywords": terms,
                "order": "desc_reply_time",
                "dateFrom": f"{SOCIAL_LOOKBACK_DAYS}d",
                "maxItems": LIHKG_SEARCH_LIMIT,
                "aiLabels": False,
            })
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_ticker = ticker.replace(".", "_")
            save_json(search_rows, f"lihkg_search_{safe_ticker}_{stamp}.json")
            thread_ids = list(dict.fromkeys(
                str(row.get("thread_id")) for row in search_rows if row.get("thread_id")
            ))
            if not thread_ids:
                print(f"  {ticker}: no LIHKG search hits")
                continue
            thread_rows = run_actor(LIHKG_ACTOR, {
                "mode": "thread",
                "threadIds": thread_ids,
                "maxItems": len(thread_ids),
                # Actor requires at least one reply; replies are excluded in normalization.
                "maxReplies": 1,
                "aiLabels": False,
            })
            save_json(thread_rows, f"lihkg_threads_{safe_ticker}_{stamp}.json")
            records = normalize_lihkg(thread_rows, ticker)
            all_records.extend(records)
            print(f"  {ticker}: {len(records)} relevant original threads inside the exact 10-day window")
        except Exception as exc:
            errors.append(f"LIHKG {ticker}: {type(exc).__name__}: {exc}")
            print(f"  ERROR {ticker}: {exc}")
    return all_records


def collect_naver(errors: list[str]) -> list[dict[str, Any]]:
    print("\nCollecting Naver Finance (KRX social source 1)...")
    assets = [asset for asset in get_all_assets() if asset["exchange"] == "KRX"]
    # Naver accepts both exact stock codes and names; it deduplicates aliases
    # resolving to the same stock. Codes remain the authoritative ticker key.
    stock_inputs: list[str] = []
    for asset in assets:
        code = asset["ticker"].replace(".KS", "")
        stock_inputs.extend([code, NAVER_LOCAL_NAMES.get(asset["ticker"], asset["company"])])
    date_from = (datetime.now(ZoneInfo("Asia/Seoul")) - timedelta(days=SOCIAL_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    try:
        rows = run_actor(NAVER_ACTOR, {
            "stocks": stock_inputs,
            "dateFrom": date_from,
            "maxResults": NAVER_MAX_RESULTS_PER_STOCK,
        })
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_json(rows, f"naver_raw_{stamp}.json")
        records = normalize_naver(rows)
        print(f"  Naver: {len(records)} valid original posts inside the exact 10-day window")
        return records
    except Exception as exc:
        errors.append(f"NAVER: {type(exc).__name__}: {exc}")
        print(f"  ERROR Naver: {exc}")
        return []


def save_results(records: list[dict[str, Any]]) -> tuple[Path, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = RAW_DIR / f"social_posts_{stamp}.json"
    csv_path = RAW_DIR / f"social_posts_{stamp}.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2, default=str)
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved normalized social data:\n{json_path}\n{csv_path}")
    return json_path, csv_path


def print_collection_summary(records: list[dict[str, Any]], errors: list[str]) -> tuple[list[str], list[str]]:
    print("\n========== REQUIREMENT 1 SOCIAL COVERAGE ==========")
    missing_tickers: list[str] = []
    missing_exchanges: list[str] = []
    required_sources = {"HKEX": {"LIHKG", "TELEGRAM"}, "KRX": {"NAVER", "TELEGRAM"}}
    for exchange in ("HKEX", "KRX"):
        exchange_rows = [row for row in records if row.get("exchange") == exchange]
        sources = {str(row.get("source")) for row in exchange_rows if row.get("source")}
        required = required_sources[exchange]
        print(f"\n{exchange}: {len(exchange_rows)} posts | sources: {', '.join(sorted(sources)) or 'NONE'}")
        missing_source_names = sorted(required - sources)
        if missing_source_names:
            missing_exchanges.append(exchange)
            print(f"  REQUIRED SOURCE GAP: {', '.join(missing_source_names)}")
        for asset in [item for item in get_all_assets() if item["exchange"] == exchange]:
            ticker = asset["ticker"]
            subset = [row for row in exchange_rows if row.get("ticker") == ticker]
            ticker_sources = sorted({str(row.get("source")) for row in subset if row.get("source")})
            if subset:
                print(f"  {ticker}: {len(subset)} posts | {', '.join(ticker_sources)}")
            else:
                print(f"  {ticker}: 0 posts | NO OBSERVED MENTIONS IN THE 10-DAY WINDOW")
                missing_tickers.append(ticker)
    print(f"\nCollection errors: {len(errors)}")
    for error in errors:
        print(" -", error)
    print("==================================================")
    return missing_tickers, missing_exchanges


def main_hk_telegram_only() -> None:
    """Refresh only HKEX Telegram and reuse the prior social dataset."""
    import re as _re

    candidates = [path for path in RAW_DIR.glob("social_posts_*.csv")
                  if _re.fullmatch(r"social_posts_\d{8}_\d{6}", path.stem)]
    candidates.sort(key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError("No previous timestamped social_posts_*.csv found; run the regular social collector once first.")
    previous_path = candidates[-1]
    previous_rows = pd.read_csv(previous_path, encoding="utf-8-sig").to_dict(orient="records")
    exact_cutoff = cutoff_utc()
    previous_rows = [row for row in previous_rows
                     if (parse_timestamp(row.get("timestamp_utc")) is not None
                         and parse_timestamp(row.get("timestamp_utc")) >= exact_cutoff)]
    print(f"CWT HKEX Telegram-only refresh | reusing last-10-day rows from: {previous_path.name}")

    errors: list[str] = []
    fresh_hk_telegram = collect_telegram(errors, exchanges=("HKEX",))
    combined = [
        row for row in previous_rows
        if not (str(row.get("source", "")).upper() == "TELEGRAM"
                and str(row.get("exchange", "")).upper() == "HKEX")
    ] + fresh_hk_telegram

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in combined:
        key = (str(row.get("source")), str(row.get("ticker")), str(row.get("post_id")))
        if key not in seen:
            seen.add(key)
            deduped.append(row)

    save_results(deduped)
    missing_tickers, missing_exchanges = print_collection_summary(deduped, errors)
    if missing_exchanges or errors:
        details = []
        if missing_exchanges:
            details.append("exchanges lacking two required social sources: " + ", ".join(missing_exchanges))
        if errors:
            details.append("collection errors: " + " | ".join(errors))
        raise RuntimeError("Requirement 1 social collection failed: " + "; ".join(details))
    if missing_tickers:
        print("\nNOTE: zero-hit tickers are reported as zero observed mentions; no synthetic posts or sentiment have been added.")
    print("\nSOCIAL INGESTION CHECK: PASS — two required sources represented for each exchange; zero-hit tickers disclosed.")


def main() -> None:
    print(f"CWT social collection | strict lookback: {SOCIAL_LOOKBACK_DAYS} days")
    print("Sources: HKEX=LIHKG+TELEGRAM | KRX=NAVER+TELEGRAM")
    errors: list[str] = []
    records: list[dict[str, Any]] = []
    records.extend(collect_lihkg(errors))
    records.extend(collect_naver(errors))
    records.extend(collect_telegram(errors, exchanges=("HKEX", "KRX")))

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in records:
        key = (str(row.get("source")), str(row.get("ticker")), str(row.get("post_id")))
        if key not in seen:
            seen.add(key)
            deduped.append(row)

    if deduped:
        save_results(deduped)
    missing_tickers, missing_exchanges = print_collection_summary(deduped, errors)
    if errors or missing_exchanges:
        details = []
        if missing_exchanges:
            details.append("exchanges lacking two real social sources: " + ", ".join(missing_exchanges))
        if errors:
            details.append("collection errors: " + " | ".join(errors))
        raise RuntimeError("Requirement 1 social collection failed: " + "; ".join(details))
    if missing_tickers:
        print("\nNOTE: zero-hit tickers are reported as zero observed mentions; no synthetic posts or sentiment have been added.")
    print("\nSOCIAL INGESTION CHECK: PASS — two required sources represented for each exchange; zero-hit tickers disclosed.")


if __name__ == "__main__":
    import sys
    if "--hk-telegram-only" in sys.argv[1:]:
        main_hk_telegram_only()
    else:
        main()
