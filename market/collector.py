
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from assets import get_all_assets
from market.data_models import MarketPrice


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_ROOT / "data" / "raw" / "market_prices.csv"


def collect_market_prices(period="3mo", interval="1d"):
    records = []
    errors = []

    for asset in get_all_assets():
        ticker = asset["ticker"]
        exchange = asset["exchange"]

        print(f"Downloading {ticker} ({asset['company']})...")

        try:
            history = yf.Ticker(ticker).history(
                period=period,
                interval=interval,
                auto_adjust=True
            )

            if history.empty:
                errors.append(f"{ticker}: No market data returned")
                continue

            for index, row in history.iterrows():
                timestamp = index.to_pydatetime()

                if timestamp.tzinfo is None:
                    market_timezone = (
                        "Asia/Hong_Kong"
                        if exchange == "HKEX"
                        else "Asia/Seoul"
                    )
                    timestamp = (
                        pd.Timestamp(timestamp)
                        .tz_localize(market_timezone)
                        .to_pydatetime()
                    )

                timestamp = timestamp.astimezone(timezone.utc)

                record = MarketPrice(
                    exchange=exchange,
                    ticker=ticker,
                    timestamp_utc=timestamp,
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=float(row["Volume"]),
                )

                records.append(record.model_dump())

            print(f"  Collected {len(history)} rows")

        except Exception as exc:
            errors.append(f"{ticker}: {type(exc).__name__}: {exc}")
            print(f"  ERROR: {exc}")

    if records:
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(OUTPUT_FILE, index=False)
        print(f"\nSaved {len(records)} rows to {OUTPUT_FILE}")

    print(f"\nTotal records: {len(records)}")
    print(f"Failed assets: {len(errors)}")

    for error in errors:
        print(" -", error)

    return records, errors


if __name__ == "__main__":
    collect_market_prices()
