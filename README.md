# HengSeng Sentiment Price Prediction Agent

**Intern position assessment — CrowdWisdomTrading**

A Python research prototype that collects social-media sentiment for five Hong Kong-listed and five Korea-listed equities, retrieves recent company news through Exa, aligns social events to market-price bars, builds per-ticker intelligence, creates exchange-level visual reports, and evaluates next-trading-day price forecasts.

> Research prototype only. Not investment advice. Model results are experimental and should not be interpreted as a trading signal.

## Assignment coverage

| Requirement | Implementation |
|---|---|
| 1. Sentiment & price ingestion | Apify social collection, Exa news search, UTC timestamps, available engagement fields, strict 10-day filtering, and as-of alignment to the latest prior daily price bar. |
| 2. Per-ticker intelligence | Ticker, asset name, latest available close, social/news sentiment, direction, position availability, and 20-bar support/resistance. |
| 3. Visual exchange reports | Separate HKEX and KRX reports, sortable by observed social mentions, combined sentiment score, and direction. |
| 4. N+1 prediction and checking | Next-trading-day forecasts; expanding-window chronological out-of-sample comparison of sentiment-aware Ridge, market-only Ridge, and zero-return baseline. |

## Assets

**HKEX:** Tencent (`0700.HK`), Alibaba (`9988.HK`), Meituan (`3690.HK`), HSBC (`0005.HK`), China Mobile (`0941.HK`).

**KRX:** Samsung Electronics (`005930.KS`), SK Hynix (`000660.KS`), NAVER (`035420.KS`), Hyundai Motor (`005380.KS`), Kia (`000270.KS`).

## Data sources and Apify actor IDs

| Exchange / purpose | Source | Apify actor ID |
|---|---|---|
| HKEX social source 1 | LIHKG public forum | `claude_code_reviewer/lihkg-scraper` |
| HKEX social source 2 | Telegram public channel (`StockIntelligence`) | `k-data-lab/telegram-channel-scraper` |
| KRX social source 1 | Naver Finance stock discussion boards | `hgservices/naver-stock-discussion-scraper` |
| KRX social source 2 | Public Telegram stock channels | `k-data-lab/telegram-channel-scraper` |
| Company news | Exa Search API | Exa API (not an Apify actor) |

Telegram channels used in the recorded configuration: HKEX `StockIntelligence`; KRX `FastStockNews`, `stock_messenger`, `Jstockclass`, `corevalue`, and `meritz_research`. The production collection path uses two distinct social sources for each exchange. Some configured public channels may not expose all messages through Telegram's public web preview; the collector only counts messages actually returned by the actor.

**Tavily:** Tavily is mentioned in the email submission line, but it is not part of the technical requirements' described pipeline and was not used in this implementation. News ingestion uses Exa. No Tavily actor ID is claimed.

## Architecture / data flow

```text
Market prices (yfinance) ───────────────────────────────┐
                                                       │
Apify: LIHKG + Telegram (HKEX) ─┐                       │
                                ├─> Normalize + UTC ────┼─> As-of price alignment
Apify: Naver + Telegram (KRX) ──┘                       │
                                                       │
Exa Search API: recent asset news ─> UTC/news records ─┘
                                                       │
                       ┌───────────────────────────────┴──────────────────────────┐
                       │                                                          │
              Per-ticker intelligence                                 Model features
                       │                                                          │
              HKEX and KRX visual reports                         N+1 prediction + OOS evaluation
                       │                                                          │
                       └──────────────────── Streamlit dashboard ─────────────────┘
```

## Methodology

### Sentiment and ticker intelligence

- Sentiment analysis is a transparent, multilingual keyword baseline covering English, Traditional/Simplified Chinese, and Korean. It is not an LLM or a pretrained transformer model.
- Social sentiment is balanced at the source level so that a high-volume source does not automatically dominate the combined score.
- News sentiment is scored from Exa result titles and returned highlights/text.
- Direction is derived from the combined sentiment score (Bullish / Neutral / Bearish where a text signal is available).
- Support is the lowest low and resistance is the highest high across the last 20 available daily bars.
- Position is reported as unavailable because no holdings or portfolio-position input was supplied.

### N+1 forecast

- Forecast horizon: **next trading day**, based on daily market bars.
- Market features: 1-day, 3-day and 5-day returns, 5-day volatility, volume change, and price versus the 5-day moving average.
- Sentiment features: trailing 3-day social sentiment, social mention count, social-source count, Exa news sentiment, news item count, combined sentiment, and sentiment-availability indicator.
- Model: standardized Ridge regression.
- Validation: expanding-window chronological walk-forward; each test date is predicted using only earlier observations. No random shuffle is used.
- Baselines: market-only Ridge and zero-return baseline, evaluated on the same held-out observations.

## Latest recorded evaluation snapshot

The latest local model run reported 30 out-of-sample observations across three dates:

| Model | MAE (return) | RMSE (return) | Directional accuracy |
|---|---:|---:|---:|
| Sentiment-aware Ridge | 0.044823 | 0.055866 | 36.67% |
| Market-only Ridge | 0.041175 | 0.055052 | 43.33% |
| Zero-return baseline | 0.029730 | 0.041658 | N/A |

The sentiment-aware model did **not** outperform the market-only or zero-return baseline in this evaluation. This result is intentionally reported rather than hidden. The test period is short (three test dates / 30 observations), so the metrics are preliminary, not statistically conclusive.

## Data coverage and known limitations

The recorded collection snapshot contains 179 social posts, 50 Exa news records (five per configured asset), 640 historical market-price rows, and 179/179 social posts aligned to a prior price bar.

- China Mobile (`0941.HK`) had zero observed social posts in the collected 10-day window; its per-ticker sentiment is therefore news-only where a news text signal exists.
- Kia (`000270.KS`) had no observed Telegram posts in the recorded sample; its social observations came from Naver.
- Available social coverage is not uniform across tickers. Zero mentions means no matching post was observed, not that the asset had no discussion anywhere.
- Repost counts and author-follower counts were unavailable from the selected source outputs in the recorded snapshot. Missing values are not fabricated. Telegram channel subscriber count is not author follower count.
- The keyword sentiment method is intentionally simple and can miss nuance, sarcasm, and context in Chinese/Korean financial discussion.
- The short 10-day social/news window restricts the amount of sentiment history available for model validation.
- Current prices refer to the latest available price row in the collected snapshot, not guaranteed real-time quotes.

## Project structure

```text
CWT_Sentiment_Agent/
├── assets.py
├── collectors/
│   ├── apify_collector.py
│   ├── data_normalizer.py
│   ├── exa_collector.py
│   └── data_models.py
├── sentiment/analyzer.py
├── market/
│   ├── collector.py
│   ├── data_models.py
│   └── ticker_intelligence.py
├── features/feature_engineering.py
├── prediction/model.py
├── dashboard/
│   ├── app.py
│   └── report_utils.py
├── tests/
├── data/raw/market_prices.csv
└── data/processed/
    ├── ticker_intelligence.csv
    ├── predictions.csv
    ├── prediction_evaluation.csv
    └── prediction_metrics.csv
```

Raw scraped post/news payloads are generated locally and intentionally excluded from the public demo repository. The precomputed ticker-intelligence and prediction CSVs power the hosted dashboard snapshot. To reproduce data collection and model training, configure local API credentials and run the pipeline below.

## Local setup (Windows PowerShell)

Use Python 3.14 to match the development environment, then:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a local `.env` file in the project root (never commit it):

```dotenv
APIFY_TOKEN=your_apify_token
EXA_API_KEY=your_exa_api_key
```

### Reproduce the pipeline

Run from the project root, in this order:

```powershell
# 1. Refresh historical market bars (optional if using the committed snapshot)
python -m market.collector

# 2. Collect the 10-day social-media window via Apify
python -m collectors.apify_collector

# 3. Retrieve recent asset news through Exa
python -m collectors.exa_collector

# 4. Score and align social posts to the most recent prior market bar
python -m collectors.data_normalizer

# 5. Build per-ticker intelligence
python -m market.ticker_intelligence

# 6. Train/evaluate next-trading-day models and save forecasts
python -m prediction.model

# 7. Launch the visual dashboard
python -m streamlit run dashboard/app.py
```

### Tests

```powershell
python -m unittest discover -s tests -v
```

The recorded full test run completed with 56 tests passing before submission preparation. Re-run tests after any local changes.

## Output files

- `data/raw/market_prices.csv` — historical daily OHLCV bars.
- `data/raw/social_posts_price_aligned.csv` — local aligned social data generated by the pipeline (not committed to the public demo repository).
- `data/raw/exa_news_*.csv` — local Exa news records (not committed to the public demo repository).
- `data/processed/ticker_intelligence.csv` — aggregated 10-asset intelligence snapshot.
- `data/processed/predictions.csv` — next-trading-day forecasts.
- `data/processed/prediction_evaluation.csv` — chronological out-of-sample actual-versus-predicted rows.
- `data/processed/prediction_metrics.csv` — aggregate model/baseline comparison.

## Dashboard deployment

The dashboard is a Streamlit app. The repository includes the processed CSV snapshots so the public dashboard can run without API credentials or raw social-post text.

1. Push the project to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
3. Create an app using the repository, `main` branch, and entrypoint `dashboard/app.py`.
4. In Advanced settings, select Python 3.14 to match the tested local environment if that version is offered.
5. Deploy. The hosted app reads the committed market/prediction/intelligence snapshots; it does not run Apify or Exa collection automatically.

For a dashboard-only deployment, API secrets are not required. If the hosted app is later changed to run collectors, configure secrets in Streamlit's app settings rather than committing credentials.

## Submission credentials and security

The assignment requests a GitHub/GitLab repository link, Apify/Exa tokens, and actor IDs. Actor IDs are listed above. API tokens are secrets: **do not put them in this repository, README, screenshots, or public issue comments**. Supply the requested credentials directly to the recruiter through an appropriate private/secure channel; use dedicated keys with limited quota where possible and rotate/revoke them after the evaluation if appropriate.

The email line mentions Tavily, but the technical scope specifies Apify and Exa and this implementation uses Exa for news. Tavily was not used in this pipeline; do not claim an integration or provide a fabricated actor ID.
