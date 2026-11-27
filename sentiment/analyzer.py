"""Transparent multilingual keyword baseline for English, Chinese and Korean."""
import re


POSITIVE_TERMS = {
    # English
    "bullish", "buy", "buying", "growth", "profit", "upgrade", "strong",
    "positive", "outperform", "surge", "rally", "breakout", "undervalued",
    "beat", "optimistic", "record", "gain", "gains", "rise", "rising", "uptrend",
    # Simplified / Traditional Chinese
    "上涨", "上升", "看涨", "看漲", "买入", "買入", "增长", "增長",
    "盈利", "获利", "獲利", "利好", "强劲", "強勁", "突破", "升幅", "上扬", "上揚",
    # Korean
    "상승", "매수", "성장", "호재", "강세", "흑자", "급등", "돌파",
    # Explicit market-direction glyph
    "↑", "⬆",
}

NEGATIVE_TERMS = {
    # English
    "bearish", "sell", "selling", "loss", "downgrade", "weak", "negative",
    "underperform", "crash", "drop", "decline", "overvalued", "miss",
    "pessimistic", "risk", "fall", "falling", "downtrend", "slump", "plunge",
    # Simplified / Traditional Chinese
    "下跌", "看跌", "卖出", "賣出", "亏损", "虧損", "利空", "疲软", "疲弱",
    "下调", "下調", "跌幅", "下挫", "暴跌", "走弱",
    # Korean
    "하락", "매도", "손실", "악재", "약세", "적자", "급락",
    # Explicit market-direction glyph
    "↓", "⬇",
}


def analyze_sentiment(text):
    if not isinstance(text, str) or not text.strip():
        return {
            "sentiment_score": 0.0,
            "sentiment_label": "neutral",
            "confidence": 0.0,
            "method": "keyword_baseline",
        }

    normalized = text.lower()
    positive_count = sum(
        len(re.findall(re.escape(term.lower()), normalized))
        for term in POSITIVE_TERMS
    )
    negative_count = sum(
        len(re.findall(re.escape(term.lower()), normalized))
        for term in NEGATIVE_TERMS
    )
    total = positive_count + negative_count
    if total == 0:
        return {
            "sentiment_score": 0.0,
            "sentiment_label": "neutral",
            "confidence": 0.0,
            "method": "keyword_baseline",
        }

    score = (positive_count - negative_count) / total
    if score > 0.15:
        label = "bullish"
    elif score < -0.15:
        label = "bearish"
    else:
        label = "neutral"
    confidence = min(1.0, total / 3)
    return {
        "sentiment_score": round(score, 4),
        "sentiment_label": label,
        "confidence": round(confidence, 4),
        "method": "keyword_baseline",
    }
