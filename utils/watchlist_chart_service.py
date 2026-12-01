"""관심목록 카드의 장중 차트와 미국 종목명. 현재가는 공통 시세 API만 사용한다."""

from datetime import datetime
from math import isfinite
from zoneinfo import ZoneInfo

from config import CACHE_TTL_LIVE, MARKET_SCHEDULES, WATCHLIST_CHART_COUNTRIES, WATCHLIST_REFERENCE_ITEMS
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


def load_watchlist_chart(country: str, ticker: str) -> dict:
    symbol = _stock_symbol(country, ticker)

    def fetch() -> dict:
        if country == "us":
            code = resolve_toss_us_product_codes([symbol]).get(symbol)
            if not code:
                raise ValueError(f"{symbol}의 미국 종목 코드를 확인하지 못했습니다.")
            candles = fetch_toss_candles(code, interval=f"min:{_INTERVAL_MINUTES}", count=96)
        else:
            import re

            if not re.fullmatch(r"[0-9A-Z]{6}", symbol):
                raise ValueError("한국 종목코드는 영문·숫자 6자리여야 합니다.")
            candles = fetch_toss_stock_candles(
                f"A{symbol}", securities_type="kr-s", interval=f"min:{_INTERVAL_MINUTES}", count=96
            )
        return {
            "country": country,
            "ticker": symbol,
            "interval_minutes": _INTERVAL_MINUTES,
            **_latest_trading_day_points(country, candles),
        }

    return _CHART_CACHE.get_or_compute((country, symbol), fetch)


def load_watchlist_us_names(tickers: str) -> dict:
    from utils.us_etf_market_service import load_us_security_master

    symbols = {symbol.strip().upper() for symbol in tickers.split(",") if symbol.strip()}
    if not symbols:
        raise ValueError("미국 종목명을 조회할 종목코드가 필요합니다.")
    names = {normalize_exchange_symbol(row["ticker"], suffix=""): row["name"] for row in load_us_security_master()}
    return {"names": {symbol: names.get(symbol) or None for symbol in symbols}}
