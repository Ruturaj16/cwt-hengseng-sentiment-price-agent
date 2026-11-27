
ASSETS = {
    "HKEX": [
        {
            "ticker": "0700.HK",
            "company": "Tencent",
        },
        {
            "ticker": "9988.HK",
            "company": "Alibaba",
        },
        {
            "ticker": "3690.HK",
            "company": "Meituan",
        },
        {
            "ticker": "0005.HK",
            "company": "HSBC",
        },
        {
            "ticker": "0941.HK",
            "company": "China Mobile",
        },
    ],
    "KRX": [
        {
            "ticker": "005930.KS",
            "company": "Samsung Electronics",
        },
        {
            "ticker": "000660.KS",
            "company": "SK Hynix",
        },
        {
            "ticker": "035420.KS",
            "company": "NAVER",
        },
        {
            "ticker": "005380.KS",
            "company": "Hyundai Motor",
        },
        {
            "ticker": "000270.KS",
            "company": "Kia",
        },
    ],
}

PREDICTION_HORIZON = "next_trading_day"

SOCIAL_LOOKBACK_DAYS = 10


def get_all_assets():
    result = []

    for exchange, companies in ASSETS.items():
        for company in companies:
            result.append({
                "exchange": exchange,
                **company,
            })

    return result
