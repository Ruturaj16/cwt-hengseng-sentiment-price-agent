
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure the repository root is available for imports on Streamlit Cloud.

import pandas as pd
import plotly.express as px
import streamlit as st

from market.ticker_intelligence import build_ticker_intelligence
from dashboard.report_utils import SORT_OPTIONS, sort_exchange_report


ROOT = Path(__file__).resolve().parent.parent
PRICE_FILE = ROOT / "data" / "raw" / "market_prices.csv"
PREDICTION_FILE = ROOT / "data" / "processed" / "predictions.csv"
PREDICTION_METRICS_FILE = ROOT / "data" / "processed" / "prediction_metrics.csv"
INTELLIGENCE_FILE = ROOT / "data" / "processed" / "ticker_intelligence.csv"

st.set_page_config(
    page_title="CWT Exchange Sentiment Agent",
    page_icon="Ã°Å¸â€œË†",
    layout="wide",
)

st.title("CWT Exchange Sentiment Agent")
st.caption(
    "Hong Kong Stock Exchange | Korea Exchange | "
    "Next-trading-day experimental forecasts"
)

st.info(
    "Next-trading-day forecasts use market features plus trailing social-media and Exa news sentiment. "
    "Evaluation uses expanding-window chronological out-of-sample tests; results are experimental "
    "and are not investment advice."
)


@st.cache_data
def load_data():
    if not PRICE_FILE.exists() or not PREDICTION_FILE.exists():
        raise FileNotFoundError("Required market or prediction CSV is missing.")

    prices = pd.read_csv(PRICE_FILE)
    predictions = pd.read_csv(PREDICTION_FILE)
    metrics = (
        pd.read_csv(PREDICTION_METRICS_FILE)
        if PREDICTION_METRICS_FILE.exists() else pd.DataFrame()
    )

    prices["timestamp_utc"] = pd.to_datetime(
        prices["timestamp_utc"], utc=True
    )

    return prices, predictions, metrics


try:
    prices, predictions, prediction_metrics = load_data()
except Exception as exc:
    st.error(str(exc))
    st.stop()


# Prepare leaderboard
predictions["exchange"] = predictions["ticker"].apply(
    lambda x: "HKEX" if x.endswith(".HK") else "KRX"
)

predictions["beats_baseline"] = (
    predictions["model_mae"] < predictions["baseline_mae"]
)

predictions["directional_accuracy_pct"] = (
    predictions["directional_accuracy"] * 100
)

# Ranking is a research comparison, not a trading recommendation.
ranking = predictions.sort_values(
    by=[
        "beats_baseline",
        "directional_accuracy",
        "model_mae",
    ],
    ascending=[False, False, True],
).reset_index(drop=True)

ranking.insert(0, "research_rank", range(1, len(ranking) + 1))


# Sidebar
st.sidebar.header("Dashboard Filters")

exchange_options = ["All", "HKEX", "KRX"]
selected_exchange = st.sidebar.selectbox(
    "Select exchange",
    exchange_options,
)

if selected_exchange == "All":
    filtered = predictions.copy()
else:
    filtered = predictions[
        predictions["exchange"] == selected_exchange
    ].copy()

if filtered.empty:
    st.warning("No assets available for this exchange.")
    st.stop()


# KPI metrics
col1, col2, col3, col4 = st.columns(4)

filtered_prices = prices[
    prices["ticker"].isin(filtered["ticker"])
]

col1.metric("Assets analysed", len(filtered))
col2.metric("Historical price records", len(filtered_prices))
col3.metric(
    "Average OOS directional accuracy",
    f"{filtered['directional_accuracy'].mean():.1%}",
)
col4.metric(
    "Average sentiment-aware OOS MAE",
    f"{filtered['model_mae'].mean():.4f}",
)

st.divider()


# Requirement 2: Per-ticker intelligence
st.subheader("Per-Ticker Intelligence")
st.caption(
    "Sentiment combines source-balanced social sentiment and Exa news sentiment. "
    "Support/resistance use the lowest low and highest high over the last 20 available daily bars. "
    "Position is shown as unavailable because no holdings data was supplied."
)
try:
    # Use the aggregated snapshot for reproducible, privacy-conscious deployment.
    # Fall back to the local raw-data pipeline when no snapshot exists.
    if INTELLIGENCE_FILE.exists():
        ticker_intelligence = pd.read_csv(INTELLIGENCE_FILE, encoding="utf-8-sig")
    else:
        ticker_intelligence = build_ticker_intelligence()
    if selected_exchange != "All":
        ticker_intelligence = ticker_intelligence[
            ticker_intelligence["exchange"] == selected_exchange
        ].copy()
    intel_columns = [
        "ticker", "asset_name", "current_price", "sentiment", "direction",
        "position", "support_20d", "resistance_20d", "social_mentions",
        "social_sources", "news_items", "sentiment_basis",
    ]
    st.dataframe(
        ticker_intelligence[intel_columns],
        use_container_width=True,
        hide_index=True,
        column_config={
            "current_price": st.column_config.NumberColumn("Current Price", format="%.3f"),
            "support_20d": st.column_config.NumberColumn("Support (20 bars)", format="%.3f"),
            "resistance_20d": st.column_config.NumberColumn("Resistance (20 bars)", format="%.3f"),
        },
    )
    st.download_button(
        "Download per-ticker intelligence (CSV)",
        data=ticker_intelligence.to_csv(index=False).encode("utf-8-sig"),
        file_name="cwt_ticker_intelligence.csv",
        mime="text/csv",
    )
except Exception as exc:
    ticker_intelligence = pd.DataFrame()
    st.error(f"Per-ticker intelligence could not be generated: {exc}")

st.divider()


# Requirement 3: Separate exchange sentiment reports
st.subheader("Exchange Sentiment Visual Reports")
st.caption(
    "Separate five-asset reports for HKEX and KRX. Choose rankings by observed "
    "social mentions, combined sentiment score, or direction. Zero mentions "
    "means no matching post was observed in the collected window; it is not imputed."
)

if ticker_intelligence.empty:
    st.warning("Exchange sentiment reports are unavailable because ticker intelligence could not be generated.")
else:
    hk_tab, kr_tab = st.tabs(["HKEX Sentiment Report", "KRX Sentiment Report"])
    for report_tab, exchange_name in ((hk_tab, "HKEX"), (kr_tab, "KRX")):
        with report_tab:
            exchange_report = ticker_intelligence[
                ticker_intelligence["exchange"].astype(str).str.upper() == exchange_name
            ].copy()
            if exchange_report.empty:
                st.warning(f"No {exchange_name} ticker intelligence is available.")
                continue

            sort_choice = st.selectbox(
                "Rank tickers by",
                SORT_OPTIONS,
                key=f"requirement3_sort_{exchange_name.lower()}",
            )
            ranked_report = sort_exchange_report(exchange_report, sort_choice)

            metric_cols = st.columns(3)
            metric_cols[0].metric("Assets in report", int(ranked_report["ticker"].nunique()))
            metric_cols[1].metric("Observed social mentions", int(ranked_report["social_mentions"].fillna(0).sum()))
            metric_cols[2].metric("Recent Exa news items", int(ranked_report["news_items"].fillna(0).sum()))

            chart_data = ranked_report.copy()
            chart_data["sentiment_score"] = pd.to_numeric(chart_data["sentiment_score"], errors="coerce")
            chart_data["social_mentions"] = pd.to_numeric(chart_data["social_mentions"], errors="coerce").fillna(0)
            if sort_choice == "Social mentions":
                report_figure = px.bar(
                    chart_data,
                    x="social_mentions",
                    y="ticker",
                    color="direction",
                    orientation="h",
                    title=f"{exchange_name}: Social Mentions by Ticker",
                    labels={"social_mentions": "Observed social posts", "ticker": "Ticker", "direction": "Direction"},
                    category_orders={"ticker": chart_data["ticker"].tolist()},
                )
            elif sort_choice == "Sentiment score":
                report_figure = px.bar(
                    chart_data,
                    x="sentiment_score",
                    y="ticker",
                    color="direction",
                    orientation="h",
                    title=f"{exchange_name}: Combined Sentiment Score",
                    labels={"sentiment_score": "Sentiment score (-1 to +1)", "ticker": "Ticker", "direction": "Direction"},
                    category_orders={"ticker": chart_data["ticker"].tolist()},
                )
                report_figure.update_xaxes(range=[-1, 1], zeroline=True)
            else:
                direction_counts = (
                    chart_data.groupby("direction", dropna=False)["ticker"]
                    .count().rename("assets").reset_index()
                )
                report_figure = px.bar(
                    chart_data,
                    x="ticker",
                    y="sentiment_score",
                    color="direction",
                    title=f"{exchange_name}: Direction by Ticker (Bullish Ã¢â€ â€™ Neutral Ã¢â€ â€™ Bearish)",
                    labels={"sentiment_score": "Sentiment score (-1 to +1)", "ticker": "Ticker", "direction": "Direction"},
                    category_orders={"ticker": chart_data["ticker"].tolist()},
                )
                report_figure.update_yaxes(range=[-1, 1], zeroline=True)
            report_figure.update_layout(height=360, legend_title_text="Direction")
            st.plotly_chart(report_figure, use_container_width=True)

            report_columns = [
                "ticker", "asset_name", "social_mentions", "social_sources",
                "sentiment_score", "sentiment", "direction", "news_items", "sentiment_basis",
            ]
            visible_report = ranked_report[report_columns].copy()
            visible_report.columns = [
                "Ticker", "Asset", "Social Mentions", "Social Sources",
                "Sentiment Score", "Sentiment", "Direction", "Exa News Items", "Signal Basis",
            ]
            st.dataframe(
                visible_report,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Social Mentions": st.column_config.NumberColumn(format="%d"),
                    "Sentiment Score": st.column_config.NumberColumn(format="%+.4f"),
                    "Exa News Items": st.column_config.NumberColumn(format="%d"),
                },
            )
            st.download_button(
                f"Download {exchange_name} sentiment report (CSV)",
                data=visible_report.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"cwt_{exchange_name.lower()}_sentiment_report.csv",
                mime="text/csv",
                key=f"download_requirement3_{exchange_name.lower()}",
            )

st.divider()


# Prediction table
st.subheader("Next Trading-Day Predictions")

prediction_table = filtered[
    [
        "ticker",
        "last_observed_date",
        "last_close",
        "predicted_next_close",
        "predicted_next_return",
        "model_mae",
        "market_only_mae",
        "baseline_mae",
        "directional_accuracy",
        "test_samples",
    ]
].copy()

prediction_table.columns = [
    "Ticker",
    "Last Observed Date",
    "Last Close",
    "Predicted Next Close",
    "Predicted Return",
    "Sentiment-aware MAE",
    "Market-only MAE",
    "Zero-return MAE",
    "OOS Directional Accuracy",
    "OOS Test Samples",
]

st.dataframe(
    prediction_table,
    use_container_width=True,
    hide_index=True,
    height=420,
    column_config={
        "Last Close": st.column_config.NumberColumn(
            format="%.4f"
        ),
        "Predicted Next Close": st.column_config.NumberColumn(
            format="%.4f"
        ),
        "Predicted Return": st.column_config.NumberColumn(
            format="percent"
        ),
        "Sentiment-aware MAE": st.column_config.NumberColumn(format="%.5f"),
        "Market-only MAE": st.column_config.NumberColumn(format="%.5f"),
        "Zero-return MAE": st.column_config.NumberColumn(format="%.5f"),
        "OOS Directional Accuracy": st.column_config.NumberColumn(format="percent"),
        "OOS Test Samples": st.column_config.NumberColumn(format="%d"),
    },
)

st.download_button(
    "Download prediction results (CSV)",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="cwt_prediction_results.csv",
    mime="text/csv",
)

st.divider()


# Asset ranking
st.subheader("Asset Research Ranking")

st.caption(
    "Ranking prioritises assets where the sentiment-aware model beats the zero-return "
    "baseline, followed by walk-forward directional accuracy and lower MAE. "
    "This is a research comparison, not an investment recommendation."
)

visible_ranking = ranking[
    ranking["ticker"].isin(filtered["ticker"])
][
    [
        "research_rank",
        "exchange",
        "ticker",
        "directional_accuracy_pct",
        "model_mae",
        "baseline_mae",
        "beats_baseline",
    ]
].copy()

visible_ranking.columns = [
    "Research Rank",
    "Exchange",
    "Ticker",
    "Directional Accuracy (%)",
    "Sentiment-aware MAE",
    "Zero-return MAE",
    "Beats Baseline",
]

st.dataframe(
    visible_ranking,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Directional Accuracy (%)": st.column_config.NumberColumn(
            format="%.2f%%"
        ),
        "Model MAE": st.column_config.NumberColumn(
            format="%.5f"
        ),
        "Baseline MAE": st.column_config.NumberColumn(
            format="%.5f"
        ),
        "Beats Baseline": st.column_config.CheckboxColumn(),
    },
)

st.divider()


# Model evaluation
st.subheader("Sentiment-aware vs Market-only vs Zero-Return Baseline")

comparison_columns = ["model_mae", "baseline_mae"]
if "market_only_mae" in filtered.columns:
    comparison_columns.insert(1, "market_only_mae")
evaluation = filtered.melt(
    id_vars="ticker",
    value_vars=comparison_columns,
    var_name="model",
    value_name="mae",
)
evaluation["model"] = evaluation["model"].map({
    "model_mae": "Sentiment-aware Ridge",
    "market_only_mae": "Market-only Ridge",
    "baseline_mae": "Zero-return baseline",
})

fig_eval = px.bar(
    evaluation,
    x="ticker",
    y="mae",
    color="model",
    barmode="group",
    title="Chronological Out-of-sample MAE by Asset Ã¢â‚¬â€ Lower is Better",
)

st.plotly_chart(fig_eval, use_container_width=True)

if not prediction_metrics.empty:
    st.caption("Aggregate metrics are calculated from the same chronological walk-forward test observations for all three approaches.")
    st.dataframe(
        prediction_metrics[["model", "test_samples", "mae_return", "rmse_return", "directional_accuracy", "oos_start_date", "oos_end_date"]],
        use_container_width=True, hide_index=True,
        column_config={
            "mae_return": st.column_config.NumberColumn("MAE (return)", format="%.5f"),
            "rmse_return": st.column_config.NumberColumn("RMSE (return)", format="%.5f"),
            "directional_accuracy": st.column_config.NumberColumn("Directional accuracy", format="percent"),
        },
    )


# Individual asset analysis
st.subheader("Individual Asset Analysis")

selected_ticker = st.selectbox(
    "Select an asset",
    filtered["ticker"].tolist(),
)

asset_prices = prices[
    prices["ticker"] == selected_ticker
].sort_values("timestamp_utc")

asset_prediction = filtered[
    filtered["ticker"] == selected_ticker
].iloc[0]

if not ticker_intelligence.empty:
    selected_intel = ticker_intelligence[ticker_intelligence["ticker"] == selected_ticker]
    if not selected_intel.empty:
        item = selected_intel.iloc[0]
        st.markdown(f"**{item['asset_name']} Ã¢â‚¬â€ {item['sentiment']} / {item['direction']}**")
        intel_cols = st.columns(4)
        intel_cols[0].metric("Current Price", "N/A" if pd.isna(item["current_price"]) else f"{item['current_price']:,.3f}")
        intel_cols[1].metric("Social Mentions", int(item["social_mentions"]))
        intel_cols[2].metric("Exa News Items", int(item["news_items"]))
        intel_cols[3].metric("Sentiment Score", "N/A" if pd.isna(item["sentiment_score"]) else f"{item['sentiment_score']:+.3f}")
        levels = st.columns(3)
        levels[0].metric("Support (20 bars)", "N/A" if pd.isna(item["support_20d"]) else f"{item['support_20d']:,.3f}")
        levels[1].metric("Resistance (20 bars)", "N/A" if pd.isna(item["resistance_20d"]) else f"{item['resistance_20d']:,.3f}")
        levels[2].metric("Position", "Not provided")
        st.caption(f"Signal basis: {item['sentiment_basis']} | Social sources: {item['social_sources']}")

fig_price = px.line(
    asset_prices,
    x="timestamp_utc",
    y="close",
    title=f"{selected_ticker} Ã¢â‚¬â€ Historical Adjusted Closing Price",
    labels={
        "timestamp_utc": "Date (UTC)",
        "close": "Adjusted Close",
    },
)

st.plotly_chart(fig_price, use_container_width=True)

left, right = st.columns(2)

left.metric(
    "Last observed close",
    f"{asset_prediction['last_close']:,.2f}",
)

right.metric(
    "Experimental next-day prediction",
    f"{asset_prediction['predicted_next_close']:,.2f}",
)


# Downloadable research report
st.divider()
st.subheader("Submission Research Summary")

report = f"""# CWT Exchange Sentiment Agent
## Experimental Market Analysis Report

### Coverage
- Hong Kong assets: {sum(predictions['exchange'] == 'HKEX')}
- South Korean assets: {sum(predictions['exchange'] == 'KRX')}
- Total assets: {len(predictions)}
- Historical market records: {len(prices)}

### Prediction methodology
- Target: Next trading day's closing-price return.
- Market features: 1-day, 3-day and 5-day returns, 5-day volatility,
  volume change and price relative to the 5-day moving average.
- Sentiment features: source-balanced social sentiment, social mention/source counts,
  Exa news sentiment/count and a combined sentiment signal over the trailing 3 days.
- Model: StandardScaler followed by pooled Ridge regression.
- Evaluation: Expanding-window chronological walk-forward validation over the
  observed sentiment collection period. Each test date is trained only on earlier dates.
- Comparators: market-only Ridge trained on the same dates and a zero-return baseline.

### Aggregate evaluation
- Average directional accuracy:
  {predictions['directional_accuracy'].mean():.2%}
- Average sentiment-aware OOS MAE:
  {predictions['model_mae'].mean():.6f}
- Average baseline MAE:
  {predictions['baseline_mae'].mean():.6f}
- Assets where model beats baseline:
  {int(predictions['beats_baseline'].sum())} of {len(predictions)}

### Per-ticker intelligence
- Social and Exa news sentiment are aggregated per ticker.
- Social sentiment uses source-balanced source means so a larger source does not dominate solely by volume.
- Direction is derived from the combined sentiment score.
- Support is the lowest low and resistance is the highest high over the last 20 available daily bars.
- No holdings/position data was supplied; position is therefore reported as unavailable.
- Tickers with no observed social posts are disclosed and may have news-only sentiment.

### Data limitations
- Sentiment uses a transparent multilingual keyword baseline, not a trained finance-specific language model.
- Social/news event history is limited to the collected 10-day window, so the walk-forward
  test sample is small and should be interpreted as an experimental check, not proof of profitability.
- Current results must be compared with the zero-return and market-only baselines; the
  sentiment-aware model is not assumed to outperform either one.

### Important
This report is for research and demonstration only.
It is not investment advice.
"""

st.download_button(
    "Download research report (Markdown)",
    data=report,
    file_name="CWT_Research_Report.md",
    mime="text/markdown",
)


with st.expander("Methodology and limitations"):
    st.markdown(report)


st.caption(
    "CWT Exchange Sentiment Agent | Experimental research prototype"
)
