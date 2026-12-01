"""토스증권 시세·차트(c-chart) 연동 서비스.

/live-24h 의 개별주 카드·미국 가격 캐시 보강·관심목록 참고 시세용. 비공식 API 이므로 스키마 변경에 취약하다
— 실패 시 예외를 그대로 올리고, 호출부가 카드 단위로 격리 처리한다.

    - 캔들: wts-info-api /api/v2/c-chart/us-s/{code}/{interval}?count=N
        (min:15 × 96 = 최근 24시간, 최신→과거 순으로 반환됨)
"""

from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Any

from config import TOSS_INVEST_API_BASE_URL
from utils.logger import get_app_logger
from utils.toss_session import toss_request

logger = get_app_logger()


def _parse_candle_timestamp_ms(value: Any) -> int:
    timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("토스 캔들 시간대 정보가 없습니다.")
    return int(timestamp.timestamp() * 1000)


def fetch_toss_candles(code: str, interval: str = "min:15", count: int = 96) -> list[dict[str, float]]:
    """토스 c-chart 캔들을 과거→최신 순 [{o,h,l,c}] 로 반환한다."""
    url = f"{TOSS_INVEST_API_BASE_URL}/api/v2/c-chart/us-s/{code}/{interval}"
    resp = toss_request("GET", url, params={"count": int(count)}, timeout=8)
    resp.raise_for_status()
    payload = resp.json()
    candles_raw = ((payload.get("result") or {}).get("candles")) or []
    if not candles_raw:
        raise RuntimeError(f"토스 캔들 응답이 비어 있습니다: {code}")

    candles: list[dict[str, float]] = []
    for c in reversed(candles_raw):  # API 는 최신→과거 순
        try:
            candles.append(
                {
                    "t": _parse_candle_timestamp_ms(c["dt"]),
                    "o": float(c["open"]),
                    "h": float(c["high"]),
                    "l": float(c["low"]),
                    "c": float(c["close"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return candles


def fetch_toss_stock_candles(
    code: str,
    *,
    securities_type: str,
    interval: str,
    count: int,
) -> list[dict[str, float]]:
    """토스 주식·지수·암호화폐 캔들을 과거→최신 순으로 반환한다."""
    if securities_type not in {"kr-s", "us-s", "crypto"}:
        raise ValueError(f"지원하지 않는 토스 증권 유형입니다: {securities_type}")
    url = f"{TOSS_INVEST_API_BASE_URL}/api/v1/c-chart/{securities_type}/{code}/{interval}"
    resp = toss_request("GET", url, params={"count": int(count)}, timeout=8)
    resp.raise_for_status()
    candles_raw = ((resp.json().get("result") or {}).get("candles")) or []
    if not candles_raw:
        raise RuntimeError(f"토스 주식 캔들 응답이 비어 있습니다: {code}")

    candles: list[dict[str, float]] = []
    for candle in reversed(candles_raw):
        try:
            candles.append(
                {
                    "t": _parse_candle_timestamp_ms(candle["dt"]),
                    "o": float(candle["open"]),
                    "h": float(candle["high"]),
                    "l": float(candle["low"]),
                    "c": float(candle["close"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return candles


def fetch_toss_us_daily_ohlcv(code: str, count: int = 60) -> list[dict[str, float | str]]:
    """미국 주식 일봉을 과거→최신 순으로 반환한다.

    네이버 해외 일봉에는 없는 거래량을 미국 가격 캐시가 보강할 때 쓴다.
    """
    url = f"{TOSS_INVEST_API_BASE_URL}/api/v2/c-chart/us-s/{code}/day:1"
    resp = toss_request("GET", url, params={"count": int(count)}, timeout=8)
    resp.raise_for_status()
    candles_raw = ((resp.json().get("result") or {}).get("candles")) or []
    if not candles_raw:
        raise RuntimeError(f"토스 미국주식 일봉 응답이 비어 있습니다: {code}")

    candles: list[dict[str, float | str]] = []
    for candle in reversed(candles_raw):
        try:
            candles.append(
                {
                    "date": str(candle["dt"])[:10],
                    "open": float(candle["open"]),
                    "high": float(candle["high"]),
                    "low": float(candle["low"]),
                    "close": float(candle["close"]),
                    "volume": float(candle["volume"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return candles


def fetch_toss_index_quote(code: str) -> dict[str, float]:
    """토스 지수 응답의 현재가·같은 응답 기준가를 공통 시세 필드로 변환한다."""
    response = toss_request("GET", f"{TOSS_INVEST_API_BASE_URL}/api/v1/index-prices/{code}", timeout=8)
    response.raise_for_status()
    row = response.json().get("result")
    if not isinstance(row, dict):
        raise ValueError(f"{code} 토스 시세 응답이 없습니다.")
    values = {}
    for source, target in (("close", "nowVal"), ("base", "prevClose")):
        value = row.get(source)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            raise ValueError(f"{code} 토스 시세의 {source} 값이 올바르지 않습니다.")
        values[target] = float(value)
    return values
