"""관심목록 카드의 장중 차트와 미국 종목명. 현재가는 공통 시세 API만 사용한다."""

from datetime import datetime, timedelta
from math import isfinite
from zoneinfo import ZoneInfo

from config import (
    CACHE_TTL_LIVE,
    MARKET_SCHEDULES,
    WATCHLIST_CHART_COUNTRIES,
    WATCHLIST_COUNTRIES,
    WATCHLIST_REFERENCE_ITEMS,
)
from services.toss_market_service import fetch_toss_candles, fetch_toss_stock_candles
from utils.normalization import normalize_exchange_symbol
from utils.realtime_quotes import resolve_toss_us_product_codes
from utils.ttl_cache import TtlCache

_INTERVAL_MINUTES = 15
_CHART_CACHE = TtlCache(CACHE_TTL_LIVE, name="watchlist_charts", max_entries=512)


def _stock_symbol(country: str, ticker: str) -> str:
    if country not in WATCHLIST_CHART_COUNTRIES:
        raise ValueError("장중 카드 차트는 미국·한국 종목만 지원합니다.")
    symbol = ticker.strip().upper()
    if not symbol or symbol in {item["symbol"] for item in WATCHLIST_REFERENCE_ITEMS}:
        raise ValueError("차트를 조회할 주식·ETF 종목코드가 필요합니다.")
    return symbol


def _latest_trading_day_points(country: str, candles: list[dict]) -> dict:
    zone = ZoneInfo(MARKET_SCHEDULES[country]["timezone"])
    points = {}
    for candle in candles:
        timestamp, close = float(candle["t"]), float(candle["c"])
        if isfinite(timestamp) and isfinite(close) and close > 0:
            points[int(timestamp)] = close
    if not points:
        raise ValueError("표시할 차트 데이터가 없습니다.")
    day = datetime.fromtimestamp(max(points) / 1000, zone).date()
    selected = [
        {"time": timestamp, "value": close}
        for timestamp, close in sorted(points.items())
        if datetime.fromtimestamp(timestamp / 1000, zone).date() == day
    ]
    return {"trading_date": day.isoformat(), "points": selected}


def load_reference_chart_closes(symbol: str, interval_minutes: int, count: int):
    import yfinance as yf

    from services.price_service import reference_quote_source_symbol
    from utils.yfinance_guard import yfinance_lock

    item = next(item for item in WATCHLIST_REFERENCE_ITEMS if item["symbol"] == symbol)
    if item["source"] == "toss":
        import pandas as pd

        candles = fetch_toss_stock_candles(
            reference_quote_source_symbol(symbol),
            securities_type=item["chart_type"],
            interval=f"min:{interval_minutes}",
            count=count,
        )
        close = pd.Series(
            [candle["c"] for candle in candles],
            index=pd.to_datetime([candle["t"] for candle in candles], unit="ms", utc=True).tz_convert(item["timezone"]),
        )
    elif item["source"] in {"fx", "yahoo"}:
        with yfinance_lock():
            bars = yf.Ticker(reference_quote_source_symbol(symbol)).history(
                period="2d", interval=f"{interval_minutes}m", timeout=8
            )
        close = bars["Close"].dropna() if not bars.empty else None
    else:
        raise ValueError(f"지원하지 않는 참고 시세 원천입니다: {item['source']}")
    if close is None or close.empty or close.index.tz is None:
        raise ValueError("시간대가 있는 매크로 차트 데이터를 받지 못했습니다.")
    return close


def _load_reference_chart(symbol: str) -> dict:
    close = load_reference_chart_closes(symbol, _INTERVAL_MINUTES, 97)
    end = close.index.max()
    selected = close[close.index >= end - timedelta(hours=24)]
    points = [
        {"time": int(timestamp.timestamp() * 1000), "value": float(value)}
        for timestamp, value in selected.items()
        if isfinite(float(value)) and float(value) > 0
    ]
    if not points:
        raise ValueError("표시할 매크로 차트 데이터가 없습니다.")
    return {
        "ticker": symbol,
        "window": "24h",
        "interval_minutes": _INTERVAL_MINUTES,
        "trading_date": end.date().isoformat(),
        "points": sorted(points, key=lambda point: point["time"]),
    }


def load_watchlist_stock_candles(country: str, symbol: str, interval_minutes: int, count: int) -> list[dict]:
    interval = f"min:{interval_minutes}"
    if country == "us":
        code = resolve_toss_us_product_codes([symbol]).get(symbol)
        if not code:
            raise ValueError(f"{symbol}의 미국 종목 코드를 확인하지 못했습니다.")
        return fetch_toss_candles(code, interval=interval, count=count)

    import re

    if not re.fullmatch(r"[0-9A-Z]{6}", symbol):
        raise ValueError("한국 종목코드는 영문·숫자 6자리여야 합니다.")
    return fetch_toss_stock_candles(f"A{symbol}", securities_type="kr-s", interval=interval, count=count)


def load_watchlist_chart(country: str, ticker: str) -> dict:
    if country not in {option["value"] for option in WATCHLIST_COUNTRIES}:
        raise ValueError("지원하지 않는 국가입니다.")
    symbol = ticker.strip().upper()
    if symbol in {item["symbol"] for item in WATCHLIST_REFERENCE_ITEMS}:
        return {
            "country": country,
            **_CHART_CACHE.get_or_compute(("reference", symbol), lambda: _load_reference_chart(symbol)),
        }
    symbol = _stock_symbol(country, ticker)

    def fetch() -> dict:
        candles = load_watchlist_stock_candles(country, symbol, _INTERVAL_MINUTES, 96)
        return {
            "country": country,
            "ticker": symbol,
            "interval_minutes": _INTERVAL_MINUTES,
            "window": "session",
            **_latest_trading_day_points(country, candles),
        }

    return _CHART_CACHE.get_or_compute((country, symbol), fetch)


def load_watchlist_us_names(tickers: str) -> dict:
    from utils.us_etf_market_service import load_us_security_master

    symbols = {symbol.strip().upper() for symbol in tickers.split(",") if symbol.strip()}
    if not symbols:
        raise ValueError("미국 종목명을 조회할 종목코드가 필요합니다.")
    symbols -= {item["symbol"] for item in WATCHLIST_REFERENCE_ITEMS}
    if not symbols:
        return {"names": {}}
    names = {normalize_exchange_symbol(row["ticker"], suffix=""): row["name"] for row in load_us_security_master()}
    return {"names": {symbol: names.get(symbol) or None for symbol in symbols}}
