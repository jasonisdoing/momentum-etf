from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from math import isfinite
from threading import Lock
from typing import Any

from config import CACHE_TTL_COMPUTE, CACHE_TTL_LIVE, MARKET_SCHEDULES, WATCHLIST_REFERENCE_REFRESH_SECONDS
from utils.data_loader import (
    fetch_au_quoteapi_snapshot,
    fetch_naver_etf_inav_snapshot,
    fetch_naver_stock_realtime_snapshot,
    fetch_naver_worldstock_snapshot,
    fetch_toss_us_stock_snapshot,
)
from utils.data_loader import (
    get_exchange_rate_series as load_exchange_rate_series,
)
from utils.logger import get_app_logger
from utils.yfinance_guard import yfinance_lock

logger = get_app_logger()

# ────────────────────────────────────────────
# 종목별 캐시 (ticker-level cache)
# ────────────────────────────────────────────
# key: "{country}:{ticker}" → {"data": {...}, "fetched_at": dt, "expires_at": dt, "source": str}
_TICKER_PRICE_CACHE: dict[str, dict[str, Any]] = {}
_CONFIRMED_CLOSE_CACHE: dict[tuple[str, str], tuple[str, tuple[float | None, float | None], float]] = {}
# 확정 봉의 등락률은 거래일 단위로 공유하며, 최초 조회가 현재가 응답을 지연시키지 않게 한다.
_REGULAR_CHANGE_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_REGULAR_CHANGE_LOCK = Lock()
_REGULAR_CHANGE_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="regular-close")


_KOR_ACTIVE_TTL_SECONDS = CACHE_TTL_LIVE
_AU_ACTIVE_TTL_SECONDS = CACHE_TTL_LIVE
_US_ACTIVE_TTL_SECONDS = CACHE_TTL_LIVE
_WORLDSTOCK_TTL_SECONDS = CACHE_TTL_COMPUTE
_YAHOO_SYMBOL_TTL_SECONDS = CACHE_TTL_COMPUTE
_IDLE_TTL_SECONDS = CACHE_TTL_LIVE
_FX_TTL_SECONDS = CACHE_TTL_COMPUTE
_FX_STALE_MAX_AGE_SECONDS = 24 * 60 * 60
# 환율은 유효기간 내 값을 DB로 공유해 별도 배치 프로세스의 중복 조회를 줄인다.
_FX_FETCH_MAX_ATTEMPTS = 3
_FX_RETRY_BASE_SECONDS = 3.0

# 하위 호환: 기존 쿼리 단위 캐시 (환율 전용으로 유지)
_FX_CACHE: dict[str, dict[str, Any]] = {}


_SNAPSHOT_LOCKS: dict[str, Any] = {}


def get_realtime_snapshot(country_code: str, tickers: Sequence[str]) -> dict[str, dict[str, float]]:
    """기존 국가별 신선도 정책으로 공통 종목 캐시를 읽는다."""
    country = _normalize_country_code(country_code)
    return get_realtime_snapshot_with_max_age(country, tickers, _get_realtime_ttl_seconds(country))


def get_realtime_snapshot_with_max_age(
    country_code: str, tickers: Sequence[str], max_age_seconds: int
) -> dict[str, dict[str, float]]:
    """같은 캐시·가격 판정에서 요청 신선도만 달리하고 동시 만료 조회를 합친다."""
    if isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, int) or max_age_seconds <= 0:
        raise ValueError("시세 최대 수명은 양의 정수 초여야 합니다.")
    country = _normalize_country_code(country_code)
    with _SNAPSHOT_LOCKS.setdefault(country, Lock()):
        return _load_realtime_snapshot(country, tickers, max_age_seconds)


def _load_realtime_snapshot(country_code: str, tickers: Sequence[str], ttl_seconds: int) -> dict[str, dict[str, float]]:
    from utils.market_session import market_session

    country = _normalize_country_code(country_code)
    normalized_tickers = _normalize_tickers(tickers)
    if not normalized_tickers:
        return {}

    now = datetime.now()
    session = market_session(country)["session"]

    # 캐시 히트/만료 분리
    cached_result: dict[str, dict[str, float]] = {}
    expired_tickers: list[str] = []

    for ticker in normalized_tickers:
        cache_key = f"{country}:{ticker}"
        entry = _TICKER_PRICE_CACHE.get(cache_key)
        # expires_at 대신 fetched_at + 현재 TTL로 판단한다.
        # 장 전에 idle TTL(3600s)로 캐시된 항목도 개장 후 active TTL(30s) 경과 즉시 만료된다.
        fetched_at = entry.get("fetched_at") if entry else None
        is_alive = (
            entry is not None
            and entry.get("session") == session
            and isinstance(fetched_at, datetime)
            and (now - fetched_at).total_seconds() < ttl_seconds
        )
        if is_alive:
            cached_result[ticker] = entry["data"]  # type: ignore[index]
        else:
            expired_tickers.append(ticker)

    if not expired_tickers:
        return cached_result

    # 만료 종목만 벌크 조회
    try:
        fetched_data, sources = _fetch_realtime_snapshot(country, expired_tickers)
    except Exception as exc:
        # 조회 실패 시 stale 캐시 재사용
        stale_result = _reuse_stale_ticker_cache(country, expired_tickers, exc)
        return {**cached_result, **stale_result}

    # 종목별 캐시 갱신
    fetched_at = datetime.now()
    expires_at = fetched_at + timedelta(seconds=ttl_seconds)
    for ticker, data in fetched_data.items():
        _TICKER_PRICE_CACHE[f"{country}:{ticker}"] = {
            "data": data,
            "fetched_at": fetched_at,
            "expires_at": expires_at,
            "source": sources[ticker],
            "session": session,
            "is_stale": False,
        }

    # 조회 요청했지만 API 응답에 없는 종목은 stale 캐시 재사용
    missing_tickers = [t for t in expired_tickers if t not in fetched_data]
    for ticker in missing_tickers:
        cache_key = f"{country}:{ticker}"
        entry = _TICKER_PRICE_CACHE.get(cache_key)
        if entry and entry.get("session") == session and "data" in entry:
            entry["is_stale"] = True
            cached_result[ticker] = entry["data"]

    # 캐시 히트 + 새로 조회한 데이터 병합
    fetched_filtered = {t: fetched_data[t] for t in expired_tickers if t in fetched_data}
    return {**cached_result, **fetched_filtered}


def get_worldstock_snapshot(reuters_codes: Sequence[str]) -> dict[str, dict[str, float | str]]:
    """Reuters code 기반 해외 종목 지연 시세를 반환한다."""
    from utils.symbol_resolution_blacklist import get_active_blacklist

    normalized_codes = _normalize_tickers(reuters_codes)
    if not normalized_codes:
        return {}

    blacklist = get_active_blacklist()
    now = datetime.now()
    cached_result: dict[str, dict[str, float | str]] = {}
    expired_codes: list[str] = []

    for code in normalized_codes:
        if code in blacklist:
            continue
        cache_key = f"worldstock:{code}"
        entry = _TICKER_PRICE_CACHE.get(cache_key)
        fetched_at = entry.get("fetched_at") if entry else None
        is_alive = (
            entry is not None
            and isinstance(fetched_at, datetime)
            and (now - fetched_at).total_seconds() < _WORLDSTOCK_TTL_SECONDS
        )
        if is_alive:
            cached_result[code] = entry["data"]  # type: ignore[index]
        else:
            expired_codes.append(code)

    if not expired_codes:
        return cached_result

    try:
        fetched_data = fetch_naver_worldstock_snapshot(expired_codes)
    except Exception as exc:
        logger.warning("네이버 worldstock 조회 실패로 stale 캐시를 재사용합니다. error=%s", exc)
        stale_result: dict[str, dict[str, float | str]] = {}
        for code in expired_codes:
            entry = _TICKER_PRICE_CACHE.get(f"worldstock:{code}")
            if entry and "data" in entry:
                entry["is_stale"] = True
                stale_result[code] = entry["data"]
        return {**cached_result, **stale_result}

    fetched_at = datetime.now()
    expires_at = fetched_at + timedelta(seconds=_WORLDSTOCK_TTL_SECONDS)
    for code, data in fetched_data.items():
        _TICKER_PRICE_CACHE[f"worldstock:{code}"] = {
            "data": data,
            "fetched_at": fetched_at,
            "expires_at": expires_at,
            "source": "naver_worldstock",
            "is_stale": False,
        }

    fetched_filtered = {code: fetched_data[code] for code in expired_codes if code in fetched_data}

    # 일괄 조회 후 응답에 빠진 코드는 영구 누락 가능성 → 블랙리스트에 마킹
    from utils.symbol_resolution_blacklist import mark_failed

    for code in expired_codes:
        if code not in fetched_data:
            mark_failed(code, source="네이버", reason="Worldstock: 응답에 누락된 코드")

    return {**cached_result, **fetched_filtered}


def get_yahoo_symbol_snapshot(symbols: Sequence[str]) -> dict[str, dict[str, float]]:
    """Yahoo 심볼 기반 지연 시세를 반환한다."""

    normalized_symbols = _normalize_tickers(symbols)
    if not normalized_symbols:
        return {}

    now = datetime.now()
    cached_result: dict[str, dict[str, float]] = {}
    expired_symbols: list[str] = []

    for symbol in normalized_symbols:
        cache_key = f"yahoo:{symbol}"
        entry = _TICKER_PRICE_CACHE.get(cache_key)
        fetched_at = entry.get("fetched_at") if entry else None
        is_alive = (
            entry is not None
            and isinstance(fetched_at, datetime)
            and (now - fetched_at).total_seconds() < _YAHOO_SYMBOL_TTL_SECONDS
        )
        if is_alive:
            cached_result[symbol] = entry["data"]  # type: ignore[index]
        else:
            expired_symbols.append(symbol)

    if not expired_symbols:
        return cached_result

    fetched_data = _fetch_yahoo_symbol_snapshot(expired_symbols)

    fetched_at = datetime.now()
    expires_at = fetched_at + timedelta(seconds=_YAHOO_SYMBOL_TTL_SECONDS)
    for symbol, data in fetched_data.items():
        _TICKER_PRICE_CACHE[f"yahoo:{symbol}"] = {
            "data": data,
            "fetched_at": fetched_at,
            "expires_at": expires_at,
            "source": "yahoo_download",
            "is_stale": False,
        }

    fetched_filtered = {symbol: fetched_data[symbol] for symbol in expired_symbols if symbol in fetched_data}
    return {**cached_result, **fetched_filtered}


def reference_quote_source_symbol(symbol: str) -> str:
    """참고 시세·차트가 같은 원천 심볼을 사용한다. 환율 매핑은 공통 환율 설정을 따른다."""
    from config import WATCHLIST_REFERENCE_ITEMS

    item = next((item for item in WATCHLIST_REFERENCE_ITEMS if item["symbol"] == symbol), None)
    if item is None:
        raise ValueError(f"지원하지 않는 참고 항목입니다: {symbol}")
    return _FX_SYMBOL_BY_CODE[item["currency"]] if item["currency"] is not None else item["source_symbol"]


def get_toss_index_snapshot(codes: Sequence[str]) -> dict[str, dict[str, Any]]:
    """실시간 참고 시세도 공통 캐시에서 10초 신선도로 확정한다."""
    from services.toss_market_service import fetch_toss_index_quote

    result = {}
    with _SNAPSHOT_LOCKS.setdefault("toss-index", Lock()):
        for code in codes:
            key = f"toss-index:{code}"
            cached = _TICKER_PRICE_CACHE.get(key)
            now = datetime.now()
            if (
                cached
                and not cached["is_stale"]
                and (now - cached["fetched_at"]).total_seconds() < WATCHLIST_REFERENCE_REFRESH_SECONDS
            ):
                result[code] = dict(cached["data"])
                continue
            try:
                row = fetch_toss_index_quote(code)
                _, row["changeRate"] = quote_daily_change("us", code, row)
            except Exception as error:
                if cached is None:
                    raise
                logger.warning("토스 참고 시세 갱신 실패로 이전 값을 유지합니다. code=%s error=%s", code, error)
                cached["is_stale"] = True
                result[code] = dict(cached["data"])
                continue
            now = datetime.now()
            _TICKER_PRICE_CACHE[key] = {
                "data": row,
                "fetched_at": now,
                "expires_at": now + timedelta(seconds=WATCHLIST_REFERENCE_REFRESH_SECONDS),
                "is_stale": False,
                "source": "toss_index",
            }
            result[code] = dict(row)
    return result


def get_reference_quote_snapshot(symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
    """설정에 명시한 원천을 공통 시세·캐시 경로로 조회한다."""
    from config import WATCHLIST_REFERENCE_ITEMS

    selected = [item for item in WATCHLIST_REFERENCE_ITEMS if item["symbol"] in symbols]
    currencies = [item["currency"] for item in selected if item["source"] == "fx"]
    yahoo_codes = [reference_quote_source_symbol(item["symbol"]) for item in selected if item["source"] == "yahoo"]
    toss_codes = [reference_quote_source_symbol(item["symbol"]) for item in selected if item["source"] == "toss"]
    snapshots = {
        "fx": get_exchange_rates(currencies) if currencies else {},
        "yahoo": get_yahoo_symbol_snapshot(yahoo_codes) if yahoo_codes else {},
        "toss": get_toss_index_snapshot(toss_codes) if toss_codes else {},
    }
    prefixes = {"fx": "fx", "yahoo": "yahoo", "toss": "toss-index"}
    result = {}
    for item in selected:
        source = item["source"]
        code = item["currency"] if source == "fx" else reference_quote_source_symbol(item["symbol"])
        row = snapshots[source].get(code)
        if row is None:
            continue
        value = {"nowVal": row.get("rate"), "changeRate": row.get("change_pct")} if source == "fx" else dict(row)
        meta = get_realtime_cache_meta(f"{prefixes[source]}:{code}")
        result[item["symbol"]] = {
            **value,
            "delay_label": item["delay_label"],
            "refresh_ok": meta is not None and meta["is_stale"] is False,
        }
    return result


def get_exchange_rates(currencies: Sequence[str] | None = None) -> dict[str, Any]:
    """원화 환율을 반환한다 — ``currencies`` 를 주면 **그 통화만** 조회한다.

    소스는 야후 하나다. 현재가와 전일 종가가 같은 소스라 변동률 기준이 어긋나지 않는다.

    캐시는 **통화 단위**다. 예전에는 8개를 한 덩어리(`fx:major`)로 받아 캐시했는데,
    필요한 통화가 하나뿐인 화면도 8개 값을 전부 기다려야 했다(실측 3.7초). 통화별로
    나누면 이미 받아 둔 통화는 그대로 쓰고 모자란 것만 조회한다.

    ``currencies=None`` 은 지원 통화 전체다 — 무엇이 필요한지 모르는 호출부의 기본값이다.
    """
    wanted = (
        list(_FX_SYMBOL_BY_CODE)
        if currencies is None
        else [c for c in dict.fromkeys(str(c).strip().upper() for c in currencies) if c in _FX_SYMBOL_BY_CODE]
    )
    if not wanted:
        return {}

    now = datetime.now()
    rates: dict[str, Any] = {}
    missing: list[str] = []
    for currency in wanted:
        entry = _FX_CACHE.get(f"fx:{currency}")
        if _is_cache_alive(entry, now):
            rates[currency] = dict(entry["data"])
        else:
            missing.append(currency)

    if not missing:
        return rates

    from utils.db_manager import get_db_connection

    db = get_db_connection()
    if db is None:
        raise RuntimeError("환율 공유 캐시 DB 연결 실패")
    collection = db["fx_quote_cache"]
    for doc in collection.find({"_id": {"$in": missing}, "expires_at": {"$gt": datetime.utcnow()}}):
        currency = doc["_id"]
        rates[currency] = dict(doc["data"])
        _FX_CACHE[f"fx:{currency}"] = {key: doc[key] for key in ("data", "fetched_at", "expires_at")}
        # DB 시각은 UTC, 기존 메모리 캐시 시각은 로컬이다.
        remaining = max(0, (doc["expires_at"] - datetime.utcnow()).total_seconds())
        _FX_CACHE[f"fx:{currency}"]["expires_at"] = datetime.now() + timedelta(seconds=remaining)
        _FX_CACHE[f"fx:{currency}"]["fetched_at"] = datetime.now() - (datetime.utcnow() - doc["fetched_at"])
        missing.remove(currency)
    if not missing:
        return rates

    try:
        fetched = _fetch_exchange_rates(missing)
    except Exception as exc:
        for currency in missing:
            stale = _reuse_stale_fx_cache(f"fx:{currency}", exc, collection=collection, currency=currency)
            if stale is not None:
                rates[currency] = dict(stale)
        if len(rates) == len(wanted):
            return rates
        raise

    for currency in missing:
        value = fetched.get(currency)
        if not isinstance(value, dict):
            continue
        rates[currency] = value
        saved_at = datetime.utcnow()
        collection.update_one(
            {"_id": currency},
            {
                "$set": {
                    "data": dict(value),
                    "fetched_at": saved_at,
                    "expires_at": saved_at + timedelta(seconds=_FX_TTL_SECONDS),
                }
            },
            upsert=True,
        )
        _FX_CACHE[f"fx:{currency}"] = {
            "data": dict(value),
            "fetched_at": now,
            "expires_at": now + timedelta(seconds=_FX_TTL_SECONDS),
            "is_stale": False,
        }
    rates["updated_at"] = fetched.get("updated_at", now)
    return rates


def get_exchange_rate_series(
    start_date: str | Any,
    end_date: str | Any,
    symbol: str = "KRW=X",
    *,
    allow_partial: bool = False,
) -> Any:
    """환율 시계열을 반환한다."""

    return load_exchange_rate_series(
        start_date=start_date,
        end_date=end_date,
        symbol=symbol,
        allow_partial=allow_partial,
    )


def clear_price_service_cache() -> None:
    """가격 서비스 메모리 캐시를 초기화한다."""

    _TICKER_PRICE_CACHE.clear()
    _CONFIRMED_CLOSE_CACHE.clear()
    _FX_CACHE.clear()


def get_realtime_cache_meta(cache_key: str) -> dict[str, Any] | None:
    """캐시 메타데이터를 반환한다. 하위 호환용."""

    # 종목별 캐시에서 조회 시도
    entry = _TICKER_PRICE_CACHE.get(str(cache_key or "").strip())
    if not entry:
        # 환율 캐시에서 조회
        entry = _FX_CACHE.get(str(cache_key or "").strip())
    if not entry:
        return None
    return {
        "fetched_at": entry.get("fetched_at"),
        "expires_at": entry.get("expires_at"),
        "is_stale": entry.get("is_stale", False),
        "source": entry.get("source"),
        "size": 1 if "data" in entry else 0,
    }


def get_realtime_snapshot_meta(country_code: str, tickers: Sequence[str]) -> dict[str, Any] | None:
    """국가별 실시간 스냅샷 캐시 메타데이터를 반환한다."""

    country = _normalize_country_code(country_code)
    normalized_tickers = _normalize_tickers(tickers)
    if not normalized_tickers:
        return None

    # 종목별 캐시에서 가장 최근 fetched_at을 찾는다
    latest_fetched_at: datetime | None = None
    latest_expires_at: datetime | None = None
    sources: set[str] = set()
    is_any_stale = False
    count = 0

    for ticker in normalized_tickers:
        entry = _TICKER_PRICE_CACHE.get(f"{country}:{ticker}")
        if not entry:
            continue
        count += 1
        source = entry.get("source")
        if source:
            sources.add(source)
        fetched_at = entry.get("fetched_at")
        if isinstance(fetched_at, datetime):
            if latest_fetched_at is None or fetched_at > latest_fetched_at:
                latest_fetched_at = fetched_at
                latest_expires_at = entry.get("expires_at")
        if entry.get("is_stale"):
            is_any_stale = True

    if count == 0:
        return None

    source = next(iter(sources)) if len(sources) == 1 else "mixed" if sources else None
    return {
        "fetched_at": latest_fetched_at,
        "expires_at": latest_expires_at,
        "is_stale": is_any_stale,
        "source": source,
        "size": count,
    }


# ────────────────────────────────────────────
# 내부 함수
# ────────────────────────────────────────────


def _normalize_country_code(country_code: str) -> str:
    country = str(country_code or "").strip().lower()
    if not country:
        raise ValueError("country_code는 필수입니다.")
    if country not in MARKET_SCHEDULES:
        raise ValueError(f"지원하지 않는 country_code입니다: {country}")
    return country


def _normalize_tickers(tickers: Sequence[str]) -> tuple[str, ...]:
    normalized = sorted({str(ticker or "").strip().upper() for ticker in tickers if str(ticker or "").strip()})
    return tuple(normalized)


def _is_cache_alive(cache_entry: dict[str, Any] | None, now: datetime) -> bool:
    if not cache_entry:
        return False
    expires_at = cache_entry.get("expires_at")
    if not isinstance(expires_at, datetime):
        return False
    return now < expires_at


def _fill_missing_change_rate(country: str, snapshot: dict[str, dict[str, Any]]) -> None:
    """등락률이 없으면 현재 세션 가격과 기준가로 일간 등락률을 계산한다.

    기준가는 소스가 그 세션의 기준가(`prevClose`)를 주면 그 값(한국 통합 전일가), 없으면 장 마감일 때
    확정 봉의 전일 종가, 그 밖에는 정규장 종가다.
    """
    from utils.cache_utils import load_cached_close_series_bulk
    from utils.effective_prices import bar_anchor, confirmed_close_before, confirmed_close_on, last_regular_close
    from utils.market_session import CLOSED, market_session
    from utils.settings_loader import get_ticker_type_settings, list_available_ticker_types

    targets = {
        ticker: entry
        for ticker, entry in snapshot.items()
        if isinstance(entry, dict) and entry.get("changeRate") is None and entry.get("nowVal") is not None
    }
    if not targets:
        return

    anchor = bar_anchor(country)
    closed = market_session(country)["session"] == CLOSED
    missing = set(targets)
    # **그 시장의 종목풀만** 뒤진다. 다른 시장 캐시까지 훑으면 심볼이 겹치는 종목의 다른
    # 시장 종가를 집을 수 있다.
    for pool in list_available_ticker_types():
        if not missing:
            break
        if str(get_ticker_type_settings(pool).get("country_code") or "").strip().lower() != country:
            continue
        for ticker, series in (load_cached_close_series_bulk(pool, missing) or {}).items():
            entry = targets[ticker]
            regular_close = last_regular_close(entry) or confirmed_close_on(series, anchor)
            if entry.get("hasSessionTrade") is False:
                if regular_close is None:
                    continue
                entry["nowVal"] = regular_close
                entry["regularClose"] = regular_close
                entry["lastRegularClose"] = regular_close
                entry["prevClose"] = regular_close
                entry["changeRate"] = 0.0
                missing.discard(ticker)
                continue
            # 등락률 기준가 — 소스가 이 세션의 기준가를 넘겼으면 그 값(한국 = 통합 전일가, `realtime_quotes`
            # 주석)을 우선한다. 없을 때 장이 닫혔으면 확정 봉의 전일 종가, 아니면 정규장 종가.
            if entry.get("prevClose") is not None:
                comparison_close = float(entry["prevClose"])
            elif closed:
                comparison_close = confirmed_close_before(series, anchor)
            else:
                comparison_close = regular_close
            if regular_close is None or comparison_close is None:
                continue
            try:
                current_price = float(entry["nowVal"])
            except (TypeError, ValueError):
                continue
            if not isfinite(current_price) or current_price <= 0:
                continue
            entry["regularClose"] = regular_close
            entry["lastRegularClose"] = regular_close
            entry["prevClose"] = comparison_close
            entry["changeRate"] = (current_price / comparison_close - 1.0) * 100.0
            missing.discard(ticker)
    for ticker in missing:
        if targets[ticker].get("hasSessionTrade") is False:
            logger.warning("%s %s 프리장 미체결 시세 제외: 확정 종가가 없습니다.", country, ticker)
            snapshot.pop(ticker, None)


def quote_daily_change(country: str, ticker: str, entry: dict[str, Any]) -> tuple[float | None, float | None]:
    """현재가의 직전 종가와 등락률을 공통 시세·확정 일봉에서 구한다."""
    try:
        price = float(entry.get("nowVal"))
    except (TypeError, ValueError):
        return None, None
    if not isfinite(price) or price <= 0:
        return None, None
    try:
        previous = float(entry.get("prevClose"))
    except (TypeError, ValueError):
        previous = float("nan")
    if isfinite(previous) and previous > 0:
        return previous, (price / previous - 1.0) * 100.0
    try:
        change = float(entry.get("changeRate"))
    except (TypeError, ValueError):
        change = float("nan")
    factor = 1 + change / 100
    if isfinite(price) and isfinite(factor) and price > 0 and factor > 0:
        return price / factor, change
    confirmed_close, confirmed_change = get_confirmed_regular_close(country, ticker)
    if confirmed_close is None or confirmed_change is None:
        return None, None
    confirmed_factor = 1 + confirmed_change / 100
    if confirmed_factor <= 0:
        return None, None
    previous = confirmed_close / confirmed_factor
    return previous, (price / previous - 1.0) * 100.0


def _load_regular_change(country: str, ticker: str, day: str) -> None:
    """확정 봉 조회 실패는 미확인 상태로 남기며 다른 가격으로 보정하지 않는다."""
    try:
        from utils.market_session import last_closed_session_date

        _, change = get_confirmed_regular_close(country, ticker)
        if last_closed_session_date(country) != day:
            change = None
    except Exception as exc:
        logger.warning("정규장 등락률 확인 실패 (%s %s): %s", country, ticker, exc)
        change = None
    with _REGULAR_CHANGE_LOCK:
        _REGULAR_CHANGE_CACHE[(country, ticker, day)] = {
            "change": change,
            "pending": False,
            "checked_at": time.monotonic(),
        }


def _regular_change(country: str, ticker: str, day: str, entry: dict[str, Any]) -> tuple[float | None, bool]:
    """정규장 확정 응답 또는 공통 확정 봉으로 확인한 당일 기준의 등락률만 사용한다."""
    key = (country, ticker, day)
    with _REGULAR_CHANGE_LOCK:
        # 지난 거래일의 계산은 다음 거래일에 재사용하지 않는다.
        for old in [old for old in _REGULAR_CHANGE_CACHE if old[0] == country and old[2] != day]:
            del _REGULAR_CHANGE_CACHE[old]
        if entry.get("regularTradeDate") == day and entry.get("regularChangeRate") is not None:
            change = float(entry["regularChangeRate"])
            _REGULAR_CHANGE_CACHE[key] = {"change": change, "pending": False, "checked_at": time.monotonic()}
            return change, False
        cached = _REGULAR_CHANGE_CACHE.get(key)
        if cached and (
            cached["pending"]
            or cached["change"] is not None
            or time.monotonic() - cached["checked_at"] < CACHE_TTL_LIVE
        ):
            return cached["change"], cached["pending"]
        _REGULAR_CHANGE_CACHE[key] = {"change": None, "pending": True, "checked_at": time.monotonic()}
        _REGULAR_CHANGE_WORKER.submit(_load_regular_change, country, ticker, day)
    return None, True


def _extended_change(country: str, entry: dict[str, Any], session: str, now: datetime) -> float | None:
    """같은 거래 세션의 유효한 체결 가격만 마지막 정규장 종가와 비교한다."""
    from utils.market_session import (
        AFTERMARKET,
        DAYMARKET,
        PREMARKET,
        market_session,
        market_today,
        pre_open_trading_day,
    )

    if session not in (PREMARKET, DAYMARKET, AFTERMARKET) or entry.get("session") != session:
        return None
    stamp = entry.get("tradeDateTime")
    if not stamp:
        return None
    try:
        traded_at = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        price = float(entry["nowVal"])
        regular = float(entry["lastRegularClose"])
    except (ValueError, TypeError, KeyError):
        return None
    if traded_at.tzinfo is None or not all(isfinite(value) and value > 0 for value in (price, regular)):
        return None
    if market_session(country, now=traded_at)["session"] != session:
        return None
    trade_day = pre_open_trading_day(country, now=traded_at) or market_today(country, now=traded_at)
    current_day = pre_open_trading_day(country, now=now) or market_today(country, now=now)
    if trade_day != current_day:
        return None
    return (price / regular - 1.0) * 100.0


def quote_session_changes(country: str, tickers: Sequence[str], snapshot: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """시세 API가 공유하는 정규장·확장 등락률과 컬럼 표시 정책."""
    from utils.market_session import REGULAR, last_closed_session_date, market_session

    country = _normalize_country_code(country)
    now = datetime.now().astimezone()
    session = market_session(country, now=now)["session"]
    show_extended = country == "us" and session != REGULAR
    changes: dict[str, dict[str, Any]] = {}
    day = last_closed_session_date(country, now=now) if show_extended else None
    for ticker in tickers:
        entry = snapshot.get(ticker)
        if not entry:
            continue
        if not show_extended:
            changes[ticker] = {
                "regular_change_pct": entry.get("changeRate"),
                "extended_change_pct": None,
                "regular_change_pending": False,
            }
            continue
        regular, pending = _regular_change(country, ticker, day, entry)
        changes[ticker] = {
            "regular_change_pct": regular,
            "extended_change_pct": _extended_change(country, entry, session, now),
            "regular_change_pending": pending,
        }
    return {"session": session, "show_extended": show_extended, "changes": changes}


def get_confirmed_regular_close(country: str, ticker: str) -> tuple[float | None, float | None]:
    """마지막 확정 정규장 종가와 직전 종가 대비 등락률을 반환한다."""
    import pandas as pd

    from utils.effective_prices import bar_anchor, confirmed_close_before

    country = _normalize_country_code(country)
    symbol = str(ticker or "").strip().upper()
    if not symbol:
        raise ValueError("ticker는 필수입니다.")
    anchor = bar_anchor(country)
    anchor_day = anchor.date().isoformat()
    key = (country, symbol)
    cached = _CONFIRMED_CLOSE_CACHE.get(key)
    if cached and cached[0] == anchor_day and time.monotonic() - cached[2] < CACHE_TTL_LIVE:
        return cached[1]

    try:
        if country == "kor":
            from utils.naver_chart import fetch_naver_daily_ohlc

            history = fetch_naver_daily_ohlc(symbol, 14)
            closes = history["Close"] if history is not None and "Close" in history else None
        else:
            import yfinance as yf

            from utils.asx_ticker import to_yahoo_symbol
            from utils.normalization import normalize_exchange_symbol

            yahoo_symbol = to_yahoo_symbol(symbol) if country == "au" else normalize_exchange_symbol(symbol, suffix="")
            with yfinance_lock():
                history = yf.Ticker(yahoo_symbol).history(period="1mo", interval="1d")
            closes = history["Close"] if history is not None and "Close" in history else None
        if closes is None or closes.empty:
            return None, None
        series = pd.to_numeric(closes, errors="coerce").dropna()
        index = pd.DatetimeIndex(series.index)
        if index.tz is not None:
            index = index.tz_localize(None)
        eligible = series.loc[index.normalize() <= anchor]
        if eligible.empty:
            return None, None
        if pd.Timestamp(eligible.index[-1]).date() != anchor.date():
            logger.warning("확정 정규장 봉 누락 (%s %s): 기준일=%s", country, symbol, anchor.date())
            return None, None
        close = float(eligible.iloc[-1])
        previous = confirmed_close_before(eligible, eligible.index[-1])
        result = (close, (close / previous - 1.0) * 100.0 if previous else None)
    except Exception as exc:
        logger.warning("확정 정규장 종가 조회 실패 (%s %s): %s", country, symbol, exc)
        return None, None
    _CONFIRMED_CLOSE_CACHE[key] = (anchor_day, result, time.monotonic())
    return result


def _fetch_realtime_snapshot(
    country: str, tickers: Sequence[str]
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    snapshot, sources = _fetch_quotes_by_country(country, tickers)
    _normalize_closed_prices(country, snapshot)
    _fill_missing_change_rate(country, snapshot)
    return snapshot, sources


def _normalize_closed_prices(country: str, snapshot: dict[str, dict[str, Any]]) -> None:
    """소스가 전달한 정규장 종가를 마감 시세의 공통 현재가로 확정한다."""
    from utils.market_session import CLOSED, market_session

    if market_session(country)["session"] != CLOSED:
        return
    for ticker, entry in list(snapshot.items()):
        if not isinstance(entry, dict):
            continue
        regular_close = entry.get("regularClose")
        if regular_close is None:
            logger.warning("%s 마감 시세 제외 (%s): 정규장 종가가 없습니다.", country, ticker)
            snapshot.pop(ticker)
            continue
        try:
            price = float(regular_close)
        except (TypeError, ValueError):
            price = float("nan")
        if not isfinite(price) or price <= 0:
            logger.warning(
                "%s 마감 시세 제외 (%s): 정규장 종가가 유효하지 않습니다: %s", country, ticker, regular_close
            )
            snapshot.pop(ticker)
            continue
        entry["nowVal"] = price
        entry["lastRegularClose"] = price
        # 소스가 준 기준가(`prevClose`)·등락률은 그대로 둔다 — 한국 개별주는 통합 전일가, 미국은 토스 전일 종가다.
        # 소스가 주지 못한 종목만 `_fill_missing_change_rate` 가 확정 봉으로 채운다.


def _fetch_quotes_by_country(
    country: str, tickers: Sequence[str]
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    if country == "kor":
        etf_snapshot = fetch_naver_etf_inav_snapshot(tickers)
        missing_tickers = [ticker for ticker in tickers if ticker not in etf_snapshot]
        stock_snapshot = fetch_naver_stock_realtime_snapshot(missing_tickers) if missing_tickers else {}
        return {**etf_snapshot, **stock_snapshot}, {
            **dict.fromkeys(etf_snapshot, "naver_etf"),
            **dict.fromkeys(stock_snapshot, "naver_stock"),
        }
    if country == "au":
        snapshot = fetch_au_quoteapi_snapshot(tickers)
        source = "au_quoteapi"
    elif country == "us":
        snapshot = fetch_toss_us_stock_snapshot(tickers)
        source = "toss_invest"
    else:
        raise ValueError(f"지원하지 않는 country_code입니다: {country}")
    return snapshot, dict.fromkeys(snapshot, source)


def _reuse_stale_ticker_cache(
    country: str,
    tickers: Sequence[str],
    exc: Exception,
) -> dict[str, dict[str, float]]:
    """조회 실패 시 만료된 종목별 캐시를 재사용한다."""

    logger.warning("실시간 가격 조회 실패로 stale 캐시를 재사용합니다. country=%s error=%s", country, exc)
    from utils.market_session import market_session

    session = market_session(country)["session"]
    result: dict[str, dict[str, float]] = {}
    for ticker in tickers:
        cache_key = f"{country}:{ticker}"
        entry = _TICKER_PRICE_CACHE.get(cache_key)
        if entry and entry.get("session") == session and "data" in entry:
            entry["is_stale"] = True
            result[ticker] = entry["data"]
    return result


def _reuse_stale_fx_cache(
    cache_key: str,
    exc: Exception,
    *,
    collection: Any = None,
    currency: str | None = None,
) -> dict[str, Any] | None:
    cached_entry = _FX_CACHE.get(cache_key)
    if cached_entry and "data" in cached_entry:
        cached_entry["is_stale"] = True
        logger.warning("환율 조회 실패로 메모리 stale 캐시를 재사용합니다. key=%s error=%s", cache_key, exc)
        return dict(cached_entry["data"])

    if collection is None or not currency:
        return None
    cutoff = datetime.utcnow() - timedelta(seconds=_FX_STALE_MAX_AGE_SECONDS)
    doc = collection.find_one({"_id": currency, "fetched_at": {"$gte": cutoff}})
    if not doc or not isinstance(doc.get("data"), dict):
        return None
    logger.warning(
        "환율 조회 실패로 DB stale 캐시를 재사용합니다. key=%s fetched_at=%s error=%s",
        cache_key,
        doc.get("fetched_at"),
        exc,
    )
    return dict(doc["data"])


def _get_realtime_ttl_seconds(country: str) -> int:
    return CACHE_TTL_LIVE


# 지원 통화 → 야후 심볼. 조회 대상은 호출부가 고른다 — 8개를 전부 받는 데 실측 3.7초가
# 들었고(통화당 ~0.39초 순차), 국내 구성종목뿐인 ETF 상세는 그 결과를 하나도 쓰지 않았다.
_FX_SYMBOL_BY_CODE: dict[str, str] = {
    "USD": "KRW=X",
    "AUD": "AUDKRW=X",
    "JPY": "JPYKRW=X",
    "CNY": "CNYKRW=X",
    "TWD": "TWDKRW=X",
    "HKD": "HKDKRW=X",
    "GBP": "GBPKRW=X",
    "EUR": "EURKRW=X",
}


def _fetch_exchange_rates(currencies: Sequence[str] | None = None) -> dict[str, Any]:
    import yfinance as yf

    if currencies is None:
        mapping = dict(_FX_SYMBOL_BY_CODE)
    else:
        mapping = {c: _FX_SYMBOL_BY_CODE[c] for c in currencies if c in _FX_SYMBOL_BY_CODE}
    if not mapping:
        return {"updated_at": datetime.now()}

    def _put(currency: str, quote: dict[str, Any]) -> None:
        current_rate = float(quote.get("regularMarketPrice") or 0)
        previous_close = float(quote.get("regularMarketPreviousClose") or 0)
        if current_rate <= 0 or previous_close <= 0:
            # 값이 빠진 응답은 실패로 본다 — 재시도 후에도 없으면 호출부가 직전 캐시를 쓴다.
            raise ValueError(f"시세 필드 없음 (현재가={current_rate}, 전일 종가={previous_close})")
        change_pct = (current_rate - previous_close) / previous_close * 100.0
        rates[currency] = {"rate": current_rate, "change_pct": change_pct}

    rates: dict[str, Any] = {}
    # 통화별 시세(`info` 의 regularMarketPrice·regularMarketPreviousClose)로 현재가·전일 종가를 받는다.
    # 일봉에서 뽑는 값(fast_info·일봉 일괄 조회)은 야후 환율 일봉이 장중에 멈춰 현재가가 뒤처졌다
    # (관측: USD 1,356.34 vs 시세 1,363.65, 2026-11-07). 레이트리밋은 아래 재시도 + TTL 캐시로 감당한다.
    pending = dict(mapping)
    errors: dict[str, str] = {}
    for attempt in range(1, _FX_FETCH_MAX_ATTEMPTS + 1):
        failed: dict[str, str] = {}
        for currency, symbol in pending.items():
            try:
                with yfinance_lock():
                    _put(currency, yf.Ticker(symbol).info)
            except Exception as exc:
                errors[currency] = f"{type(exc).__name__}: {str(exc)[:240]}"
                if attempt >= _FX_FETCH_MAX_ATTEMPTS:
                    logger.warning("%s 환율 조회 실패: %s", currency, exc)
                failed[currency] = symbol

        # 남은 목록을 먼저 갱신한다 — 성공해서 break 할 때도 pending 이 비어야
        # 아래 최종 검사에 걸리지 않는다.
        pending = failed
        if not pending:
            break
        if attempt < _FX_FETCH_MAX_ATTEMPTS:
            logger.warning(
                "환율 일시 오류 재시도 (%d/%d): %s",
                attempt,
                _FX_FETCH_MAX_ATTEMPTS,
                ", ".join(sorted(pending)),
            )
            # 레이트리밋은 초 단위로 풀린다 — 짧게 끊지 말고 넉넉히 기다린다.
            time.sleep(_FX_RETRY_BASE_SECONDS * attempt)

    if pending:
        joined = ", ".join(sorted(pending))
        raise RuntimeError(
            f"Yahoo 환율 조회 실패 ({_FX_FETCH_MAX_ATTEMPTS}회 시도): {joined}. "
            + " | ".join(f"{currency}({mapping[currency]}): {errors[currency]}" for currency in sorted(pending))
        )

    rates["updated_at"] = datetime.now()
    return rates


def _fetch_yahoo_symbol_snapshot(symbols: Sequence[str]) -> dict[str, dict[str, float]]:
    import pandas as pd
    import yfinance as yf

    from utils.symbol_resolution_blacklist import get_active_blacklist, mark_failed

    normalized_symbols = [str(symbol or "").strip().upper() for symbol in symbols if str(symbol or "").strip()]
    if not normalized_symbols:
        return {}

    blacklist = get_active_blacklist()
    normalized_symbols = [s for s in normalized_symbols if s not in blacklist]
    if not normalized_symbols:
        return {}

    result: dict[str, dict[str, float]] = {}
    for future_symbol, future_name in (("NQ=F", "나스닥선물"), ("ES=F", "S&P500선물")):
        if future_symbol not in normalized_symbols:
            continue
        # 연속 선물 일봉은 월물 전환·사후 갱신으로 quote의 전일 기준과 달라질 수 있다.
        # 같은 응답의 가격·기준가·변동률만 사용하며 일봉이나 시간봉으로 대체하지 않는다.
        with yfinance_lock():
            metadata = yf.Ticker(future_symbol).get_history_metadata()
        values = {}
        for field in ("regularMarketPrice", "previousClose", "regularMarketChangePercent"):
            value = metadata.get(field)
            if value is None or not isfinite(float(value)):
                raise RuntimeError(f"{future_name} 시세 응답에 유효한 {field} 값이 없습니다.")
            values[field] = float(value)
        if values["regularMarketPrice"] <= 0 or values["previousClose"] <= 0:
            raise RuntimeError(f"{future_name} 현재가·전일 기준가는 양수여야 합니다.")
        quote_time = metadata.get("regularMarketTime")
        result[future_symbol] = {
            "nowVal": values["regularMarketPrice"],
            "prevClose": values["previousClose"],
            "changeRate": round(values["regularMarketChangePercent"], 2),
        }
        if quote_time is not None:
            try:
                quote_timestamp = float(quote_time)
            except (TypeError, ValueError):
                quote_timestamp = float("nan")
            if isfinite(quote_timestamp):
                result[future_symbol]["quoteTime"] = quote_timestamp
        normalized_symbols = [symbol for symbol in normalized_symbols if symbol != future_symbol]
        if not normalized_symbols:
            return result
    with yfinance_lock():
        downloaded = yf.download(
            normalized_symbols,
            period="7d",
            interval="1d",
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=False,
        )
    if downloaded is None or downloaded.empty:
        for symbol in normalized_symbols:
            mark_failed(symbol, source="야후", reason="yfinance: 일괄 조회 결과 비어있음")
        return result

    def _extract_symbol_frame(symbol: str) -> pd.DataFrame | None:
        if isinstance(downloaded.columns, pd.MultiIndex):
            if symbol not in downloaded.columns.get_level_values(0):
                return None
            frame = downloaded[symbol].copy()
        else:
            if len(normalized_symbols) != 1:
                return None
            frame = downloaded.copy()
        if frame.empty or "Close" not in frame.columns:
            return None
        return frame

    for symbol in normalized_symbols:
        frame = _extract_symbol_frame(symbol)
        if frame is None:
            mark_failed(symbol, source="야후", reason="yfinance: 가격 데이터 없음")
            continue

        close_series = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        if close_series.empty:
            continue

        now_val = float(close_series.iloc[-1])
        prev_close = None
        if len(close_series) >= 2:
            prev_close = float(close_series.iloc[-2])

        # 환율의 기존 quote 기준가 처리는 유지한다.
        if symbol.endswith("=X"):
            try:
                with yfinance_lock():
                    official_prev = float(yf.Ticker(symbol).fast_info.previous_close)
                if official_prev > 0:
                    prev_close = official_prev
            except Exception as exc:
                logger.warning("공식 전일 종가 조회 실패(%s) — 일봉 직전 종가 사용: %s", symbol, exc)

        change_rate = None
        if prev_close not in (None, 0):
            change_rate = round(((now_val - prev_close) / prev_close) * 100.0, 2)

        result[symbol] = {
            "nowVal": now_val,
            "prevClose": prev_close,
            "changeRate": change_rate,
        }

    return result


__all__ = [
    "clear_price_service_cache",
    "get_exchange_rate_series",
    "get_exchange_rates",
    "get_realtime_cache_meta",
    "get_realtime_snapshot",
    "get_realtime_snapshot_meta",
    "get_worldstock_snapshot",
    "get_yahoo_symbol_snapshot",
]
