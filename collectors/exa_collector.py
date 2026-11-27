"""Collect recent, asset-specific financial news using the Exa Search API."""

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from assets import get_all_assets, SOCIAL_LOOKBACK_DAYS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
load_dotenv(PROJECT_ROOT / ".env")
EXA_API_KEY = os.getenv("EXA_API_KEY")
EXA_SEARCH_URL = "https://api.exa.ai/search"
MAX_RESULTS_PER_ASSET = 5

ASSET_LOCAL_NAMES = {
    "0700.HK": ["騰訊控股", "腾讯控股"],
    "9988.HK": ["阿里巴巴", "阿里巴巴-W"],
    "3690.HK": ["美團", "美团"],
    "0005.HK": ["滙豐", "汇丰"],
    "0941.HK": ["中國移動", "中国移动"],
    "005930.KS": ["삼성전자"],
    "000660.KS": ["SK하이닉스"],
    "035420.KS": ["네이버"],
    "005380.KS": ["현대자동차", "현대차"],
    "000270.KS": ["기아"],
}


def parse_exa_published_date(value):
    """Return a UTC ISO value and precision for Exa publication date fields.

    Date-only values are interpreted as midnight UTC. Callers must apply a
    conservative cutoff rule because a date-only value has no exact clock time.
    """
    if not value:
        return None, None
    try:
        raw = str(value).strip()
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            parsed = datetime.fromisoformat(raw).replace(tzinfo=timezone.utc)
            return parsed.isoformat(), "date"
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return None, None
        return parsed.astimezone(timezone.utc).isoformat(), "datetime"
    except (ValueError, TypeError, OverflowError):
        return None, None


def iso_utc(value):
    stamp, _precision = parse_exa_published_date(value)
    return datetime.fromisoformat(stamp) if stamp else None


def collect_asset_news(asset, now=None):
    api_key = EXA_API_KEY or os.getenv("EXA_API_KEY")
    if not api_key:
        raise RuntimeError("EXA_API_KEY is missing from .env. Add your Exa key locally; do not share it in chat.")

    reference = now or datetime.now(timezone.utc)
    cutoff = reference - timedelta(days=SOCIAL_LOOKBACK_DAYS)
    ticker, company, exchange = asset["ticker"], asset["company"], asset["exchange"]
    local_names = " ".join(ASSET_LOCAL_NAMES.get(ticker, []))
    query = (
        f"Most recent relevant financial news, exchange announcements, earnings, "
        f"company developments and market catalysts for {company} ({ticker}; {local_names}). "
        f"Prioritize articles specifically about this listed company, not broad market mentions."
    )
    response = requests.post(
        EXA_SEARCH_URL,
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
        json={
            "query": query,
            "type": "auto",
            "category": "news",
            "numResults": MAX_RESULTS_PER_ASSET,
            "startPublishedDate": cutoff.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "endPublishedDate": reference.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "contents": {"highlights": True},
        },
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(f"Exa request failed: HTTP {response.status_code}: {response.text[:800]}")

    payload = response.json()
    records = []
    for item in payload.get("results", []):
        published_raw = item.get("publishedDate") or item.get("published_date")
        published_iso, published_precision = parse_exa_published_date(published_raw)
        published = datetime.fromisoformat(published_iso) if published_iso else None
        # Date-only Exa metadata cannot prove an article is newer than a same-day
        # exact cutoff. Exclude that boundary date rather than misstate recency.
        if published is None or published > reference or published < cutoff:
            continue
        if published_precision == "date" and published.date() <= cutoff.date():
            continue
        highlights = item.get("highlights") or []
        text = " ".join(str(value) for value in highlights if value).strip()
        if not text:
            text = str(item.get("text") or "").strip()
        records.append({
            "source": "EXA",
            "exchange": exchange,
            "ticker": ticker,
            "company": company,
            "title": item.get("title"),
            "url": item.get("url"),
            "author": item.get("author"),
            "published_at_utc": published.isoformat(),
            "published_date_raw": published_raw,
            "published_precision": published_precision,
            "text": text,
            "highlights": highlights,
            "score": item.get("score"),
        })
    return records


def main():
    if not (EXA_API_KEY or os.getenv("EXA_API_KEY")):
        raise RuntimeError("EXA_API_KEY is missing from .env. Add your Exa key locally before running this collector.")

    all_records, errors = [], []
    for asset in get_all_assets():
        try:
            rows = collect_asset_news(asset)
            all_records.extend(rows)
            print(f"{asset['ticker']}: {len(rows)} recent relevant news results")
        except Exception as exc:
            message = f"{asset['ticker']}: {type(exc).__name__}: {exc}"
            errors.append(message)
            print("ERROR:", message)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = RAW_DIR / f"exa_news_{stamp}.json"
    csv_path = RAW_DIR / f"exa_news_{stamp}.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(all_records, handle, ensure_ascii=False, indent=2, default=str)
    pd.DataFrame(all_records).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(all_records)} Exa news records:")
    print(json_path)
    print(csv_path)
    print("Errors:", len(errors))
    for error in errors:
        print(" -", error)
    if errors:
        raise RuntimeError("Exa API collection failed for one or more assets; see errors above.")
    if not all_records:
        raise RuntimeError("Exa returned no recent, dated news for any asset.")
    missing = [asset["ticker"] for asset in get_all_assets() if not any(r["ticker"] == asset["ticker"] for r in all_records)]
    if missing:
        print("No recent dated Exa article returned for:", ", ".join(missing))
        print("These remain explicitly empty; no placeholder or fabricated news was added.")
    print("EXA API CHECK: PASS — requests completed; all returned records have dated UTC publication times.")


if __name__ == "__main__":
    main()
