"""관심목록 1시간 등락률에 필요한 분봉을 시세 응답과 별도로 갱신한다."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from math import isfinite
from threading import Lock
from time import monotonic

from config import CACHE_TTL_COMPUTE, CACHE_TTL_LIVE, WATCHLIST_CHART_COUNTRIES
from utils.logger import get_app_logger
from utils.ttl_cache import TtlCache
from utils.watchlist_chart_service import load_reference_chart_closes, load_watchlist_stock_candles

_INTERVAL_MINUTES = 5
_BAR_COUNT = 16
_CACHE = TtlCache(2 * CACHE_TTL_COMPUTE, name="watchlist_hour_change", max_entries=512)
_WORKER = ThreadPoolExecutor(max_workers=4, thread_name_prefix="watchlist-hour-change")
_PENDING: set[tuple[str, str]] = set()
_LOCK = Lock()
logger = get_app_logger()


def hourly_change_pct(points: list[tuple[int, float]], price: float, now: datetime) -> float | None:
    """목표 시각을 넘기지 않는 가장 가까운 5분봉과 비교한다."""
    target = int((now - timedelta(hours=1)).timestamp() * 1000)
    oldest = target - _INTERVAL_MINUTES * 60_000
    baseline = max(
        ((stamp, close) for stamp, close in points if oldest < stamp <= target and isfinite(close) and close > 0),
        default=None,
    )
    if baseline is None or not isfinite(price) or price <= 0:
        return None
    return (price / baseline[1] - 1.0) * 100.0


def _refresh(key: tuple[str, str], reference: bool) -> None:
    country, symbol = key
    try:
        if reference:
            close = load_reference_chart_closes(symbol, _INTERVAL_MINUTES, _BAR_COUNT)
            points = [(int(stamp.timestamp() * 1000), float(price)) for stamp, price in close.items()]
        else:
            candles = load_watchlist_stock_candles(country, symbol, _INTERVAL_MINUTES, _BAR_COUNT)
            points = [(int(candle["t"]), candle["c"]) for candle in candles]
    except Exception as exc:
        # 단기 분봉 장애는 해당 종목의 1시간 값만 비우고 캐시 주기 후 재시도한다.
        logger.debug("관심목록 1시간 분봉 조회 실패 (%s %s): %s", country, symbol, exc)
        points = []
    with _LOCK:
        cached = _CACHE.get(key)
        _CACHE.set(key, (points or (cached[0] if cached else []), monotonic(), bool(points)))
        _PENDING.remove(key)


def watchlist_hour_change(country: str, symbol: str, price: float, now: datetime, *, reference: bool) -> float | None:
    if country not in WATCHLIST_CHART_COUNTRIES:
        return None
    key = (country, symbol)
    with _LOCK:
        cached = _CACHE.get(key)
        points, checked_at, loaded = cached if cached is not None else ([], 0, False)
        change = hourly_change_pct(points, price, now)
        refresh_after = CACHE_TTL_COMPUTE if loaded and change is not None else CACHE_TTL_LIVE
        if (cached is None or monotonic() - checked_at >= refresh_after) and key not in _PENDING and len(_PENDING) < 64:
            _PENDING.add(key)
            _WORKER.submit(_refresh, key, reference)
    return change
