"""미국 개별주 시가총액 리스트 — 네이버 금융 API 기반."""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from math import isclose
from typing import Any
from urllib.parse import quote

import requests

from config import NAVER_FINANCE_HEADERS, NAVER_US_STOCK_MARKET_VALUE_URL
from utils.index_constituents_loader import load_index_constituents, load_index_meta
from utils.industry_map import us_display_industry, us_display_sector, us_sector_label
from utils.market_service import load_ticker_pool_map, load_ticker_pool_type_map
from utils.portfolio_io import load_all_holding_tickers

logger = logging.getLogger(__name__)

_SUPPORTED_MARKETS = {"NYS", "NSQ"}
_NAVER_EXCHANGE_BY_MARKET = {"NSQ": "NASDAQ", "NYS": "NYSE", "AMX": "AMEX"}
_NAVER_US_PAGE_SIZE_MAX = 100


class _NaverPageServerError(RuntimeError):
    """특정 종목이 포함된 페이지에서 발생할 수 있는 HTTP 500."""


def _parse_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _parse_int(value: Any) -> int | None:
    parsed = _parse_float(value)
    if parsed is None:
        return None
    return int(parsed)


def _fetch_us_market_value_page(
    market: str, start_idx: int, page_size: int, *, max_attempts: int = 3
) -> list[dict[str, Any]]:
    params = {
        "nationType": "USA",
        "exchangeType": _NAVER_EXCHANGE_BY_MARKET[market],
        "sortType": "marketCap",
        "index": start_idx,
        "size": page_size,
    }
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.get(
                NAVER_US_STOCK_MARKET_VALUE_URL, params=params, headers=NAVER_FINANCE_HEADERS, timeout=10
            )
            resp.raise_for_status()
            payload = resp.json()
        except requests.RequestException as exc:
            status = (
                exc.response.status_code if isinstance(exc, requests.HTTPError) and exc.response is not None else None
            )
            retryable = status is None or status in (408, 429) or status >= 500
            if retryable and attempt < max_attempts:
                logger.warning(
                    "네이버 미국 주식 리스트 일시 오류 재시도 (%d/%d, market=%s): %s",
                    attempt,
                    max_attempts,
                    market,
                    exc,
                )
                time.sleep(0.7 * attempt)
                continue
            error_type = _NaverPageServerError if status == 500 else RuntimeError
            raise error_type(f"네이버 미국 주식 리스트 조회 실패 ({market}, {start_idx}페이지): {exc}") from exc

        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise RuntimeError(f"네이버 미국 주식 리스트 응답 형식 오류 ({market}, {start_idx}페이지)")
        return items

    raise RuntimeError("네이버 미국 주식 리스트 조회에 실패했습니다.")


# 페이지를 쪼갤 때 쓰는 크기 사다리 — 앞 크기가 다음 크기의 정수배라 `index`(쪽 번호)가 정확히 이어진다.
_SPLIT_PAGE_SIZES = (_NAVER_US_PAGE_SIZE_MAX, 50, 25, 5, 1)
# 한 번의 시총 수집에서 건너뛸 수 있는 항목 수 — 이보다 많으면 항목 문제가 아니라 장애로 보고 실패시킨다.
_MAX_SKIPPED_ITEMS = 3


def _fetch_page_skipping_bad_items(
    market: str, page_index: int, page_size: int, skipped: list[int]
) -> list[dict[str, Any]]:
    """한 쪽을 받되, 특정 항목 때문에 쪽 전체가 500 이면 쪽을 쪼개 그 항목만 건너뛴다.

    건너뛴 항목의 개수를 `skipped` 에 쌓고, 한도를 넘으면 장애로 보고 예외를 낸다.
    """
    try:
        return _fetch_us_market_value_page(market, start_idx=page_index, page_size=page_size, max_attempts=2)
    except _NaverPageServerError as exc:
        if page_size == 1:
            skipped.append(page_index)
            logger.warning(
                "네이버 미국 시총 목록의 읽을 수 없는 항목을 건너뜁니다 (market=%s, 위치=%d): %s",
                market,
                page_index,
                exc,
            )
            if len(skipped) > _MAX_SKIPPED_ITEMS:
                raise RuntimeError(
                    f"네이버 미국 시총 목록에서 읽을 수 없는 항목이 {len(skipped)}개를 넘었습니다: {market}"
                ) from exc
            return []
        smaller = _SPLIT_PAGE_SIZES[_SPLIT_PAGE_SIZES.index(page_size) + 1]
        factor = page_size // smaller
        items: list[dict[str, Any]] = []
        for part in range(factor):
            items.extend(_fetch_page_skipping_bad_items(market, page_index * factor + part, smaller, skipped))
        return items


# 네이버 미국 상장 회사 명단에 넣는 시장 — NASDAQ·NYSE 와 그 밖의 거래소 묶음(AMX: NYSE American·Cboe 등).
# AMX 를 빼면 Cboe 상장인 CBOE 같은 S&P500 종목이 명단에서 빠진다.
_US_MARKET_CAP_MARKETS = ("NSQ", "NYS", "AMX")
# 대표 클래스가 화면 순위 밖에 있어도 함께 읽는다. 포착 범위는 시장별 시총 목록 3페이지다.
_CLASS_LOOKAHEAD_PAGES = 3
_CLASS_SUFFIX = re.compile(r"\s+Class\s+([A-Z])$", re.IGNORECASE)
_NAVER_US_STOCK_BASIC_URL = "https://api.stock.naver.com/stock/{symbol}/basic"
# 순위에서 빼는 업종 — 로이터 업종 코드 5550(집합투자: 폐쇄형 펀드·뮤추얼 펀드·투자 신탁·ETF).
# 시총 순위는 「미국 상장 회사」 순위라 PHYS·CEF 같은 펀드가 끼어 회사들이 밀리면 안 된다.
_FUND_INDUSTRY_CODE_PREFIX = "5550"
# 우선주 시리즈 — 네이버 심볼 'TFIN PR'·'BAC PRL' 처럼 보통주 뒤에 PR(+시리즈 문자)이 붙는다.
# 회사가 아니라 같은 회사의 다른 증권이고, 시총 칸에 엉뚱한 값이 오기도 한다(TFIN PR 380억 달러,
# 2026-10-26). 클래스 주식(BRK B·HEI A)은 남긴다.
_PREFERRED_SYMBOL = re.compile(r"\S+ PR[A-Z]?")
# 심볼에 PR 이 없는 우선주(GOOGM·GOOGN 「Alphabet … Mandatory Conv Prf Shs」, STRC)는 이름으로 거른다.
# 단 ADR 은 남긴다 — 해외 회사의 미국 상장이 우선주 ADR 하나뿐인 경우가 있다(BBD 브라데스코).
_PREFERRED_NAME = re.compile(r"\b(?:Prf|Pref|Preferred)\b|우선주", re.IGNORECASE)
_ADR_NAME = re.compile(r"\bADRs?\b", re.IGNORECASE)


def _normalize_us_company_ticker(item: dict[str, Any]) -> str:
    """네이버 미국 시총 항목의 티커를 표준 하이픈 표기로 정규화한다."""
    return str(item.get("symbolCode") or "").strip().upper().replace(".", "-").replace(" ", "-")


def _is_eligible_us_company_item(item: dict[str, Any]) -> bool:
    """미국 상장 회사(펀드 업종·우선주·거래정지 제외) 여부."""
    if str(item.get("sectorCode") or "").startswith(_FUND_INDUSTRY_CODE_PREFIX):
        return False
    if _PREFERRED_SYMBOL.fullmatch(str(item.get("symbolCode") or "").strip()):
        return False
    name = str(item.get("itemName") or "")
    if _PREFERRED_NAME.search(name) and not _ADR_NAME.search(name):
        return False
    return item.get("tradableStatus") != "halt"


def _has_naver_class_market_cap(candidate: dict[str, Any]) -> bool:
    """상세의 같은 시점 종가·상장주식수로 목록의 보통주 클래스 시총을 확인한다."""
    item = candidate["source"]
    reuters = str(item.get("reutersCode") or "").strip()
    traded_at = item.get("localTradedAt")
    if not reuters or not traded_at:
        return False
    try:
        response = requests.get(
            _NAVER_US_STOCK_BASIC_URL.format(symbol=quote(reuters, safe="")),
            headers=NAVER_FINANCE_HEADERS,
            timeout=4,
        )
        response.raise_for_status()
        detail = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("네이버 미국 클래스 시총 확인 실패 (%s): %s", reuters, exc)
        return False
    if not isinstance(detail, dict):
        return False
    currency = detail.get("currencyType")
    if (
        _normalize_us_company_ticker(detail) != candidate["ticker"]
        or detail.get("stockCodeClassificationType") != "ORD"
        or not isinstance(currency, dict)
        or currency.get("code") != "USD"
        or detail.get("localTradedAt") != traded_at
        or _parse_float(detail.get("marketValueFullRaw")) != candidate["market_cap"]
    ):
        return False
    shares = _parse_int(detail.get("countOfListedStock"))
    price = _parse_float(detail.get("closePriceRaw"))
    # 상세 시총은 달러 정수로 내려오므로 1달러 이내의 절사 차이만 허용한다.
    return bool(shares and price and isclose(shares * price, candidate["market_cap"], rel_tol=0, abs_tol=1))


def _merge_naver_company_classes(candidates: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """같은 거래소의 같은 회사명으로 확인된 보통주를 묶고 앞선 클래스를 대표로 둔다."""
    groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for ticker, candidate in candidates.items():
        name = candidate["name"]
        match = _CLASS_SUFFIX.search(name)
        exchange = candidate["source"].get("exchangeCode")
        if match and exchange:
            groups[(str(exchange), name[: match.start()].strip().casefold())].append((match[1].upper(), ticker))

    for members in groups.values():
        if len(members) < 2 or len({letter for letter, _ in members}) != len(members):
            continue
        tickers = [ticker for _, ticker in sorted(members)]
        if not all(_has_naver_class_market_cap(candidates[ticker]) for ticker in tickers):
            logger.warning("네이버 클래스별 시총을 검증하지 못해 합산 생략: %s", ", ".join(tickers))
            continue
        representative, *dupes = tickers
        candidates[representative]["market_cap"] = sum(candidates[ticker]["market_cap"] for ticker in tickers)
        for ticker in dupes:
            del candidates[ticker]
    return [{k: row[k] for k in ("ticker", "name", "market_cap")} for row in candidates.values()]


def load_us_top_market_cap_companies(limit: int) -> list[dict[str, Any]]:
    """네이버 미국 시총 명단(NSQ·NYS·AMX)에서 상위 N개 상장 회사를 가져온다."""
    if limit <= 0:
        raise ValueError(f"시총 상위 개수는 1 이상이어야 합니다: {limit}")
    skipped: list[int] = []
    by_ticker: dict[str, dict[str, Any]] = {}
    for market in _US_MARKET_CAP_MARKETS:
        page_index = 0
        market_tickers: set[str] = set()
        collected = 0
        while page_index < _CLASS_LOOKAHEAD_PAGES or collected < limit:
            skipped_before = len(skipped)
            items = _fetch_page_skipping_bad_items(market, page_index, _NAVER_US_PAGE_SIZE_MAX, skipped)
            page_skipped = len(skipped) - skipped_before
            if not items and not page_skipped:
                if page_index == 0:
                    raise RuntimeError(f"네이버 미국 시총 명단이 비어 있습니다: {market}")
                break

            page_tickers: set[str] = set()
            for item in items:
                ticker = _normalize_us_company_ticker(item)
                if not ticker:
                    raise RuntimeError(f"네이버 미국 시총 명단에 티커가 없습니다: {market} {page_index}페이지")
                if ticker in market_tickers or ticker in page_tickers:
                    raise RuntimeError(f"네이버 미국 시총 명단의 페이지가 중복되었습니다: {market} {ticker}")
                page_tickers.add(ticker)
                if not _is_eligible_us_company_item(item):
                    continue
                cap = _parse_float(item.get("marketCap"))
                if cap is None or not 0 < cap < float("inf"):
                    continue
                name = str(item.get("itemName") or ticker).strip()
                current = by_ticker.get(ticker)
                if current is None or cap > current["market_cap"]:
                    by_ticker[ticker] = {"ticker": ticker, "name": name, "market_cap": cap, "source": item}
                collected += 1

            market_tickers.update(page_tickers)
            if len(items) + page_skipped < _NAVER_US_PAGE_SIZE_MAX:
                break
            page_index += 1

    if not by_ticker:
        raise RuntimeError("미국 시총 상위 종목을 불러오지 못했습니다.")
    companies = _merge_naver_company_classes(by_ticker)
    return sorted(companies, key=lambda row: (-row["market_cap"], row["ticker"]))[:limit]


def load_us_stock_market(market: str, limit: int, min_market_cap_ukm: int = 0) -> dict[str, Any]:
    """네이버 API에서 미국 시가총액 상위 종목 리스트를 가져온다."""
    if market not in _SUPPORTED_MARKETS:
        raise ValueError(f"지원하지 않는 마켓입니다: {market}")
    if limit not in (50, 100, 150, 200):
        raise ValueError(f"지원하지 않는 시가총액 상위 개수입니다: {limit}")

    # 미국 풀만 매칭 (호주 동일 심볼과 혼동 방지)
    ticker_pool_map = load_ticker_pool_map(country_code="us")
    # 화면이 "이미 이 풀에 있는 종목"을 걸러내려면 이름이 아니라 풀 id 가 필요하다.
    ticker_pool_type_map = load_ticker_pool_type_map(country_code="us")
    held_tickers = load_all_holding_tickers(country_code="us")

    target_count = limit
    min_market_cap_usd = min_market_cap_ukm * 100_000_000
    rows: list[dict[str, Any]] = []

    start_idx = 0
    page_size = _NAVER_US_PAGE_SIZE_MAX

    while len(rows) < target_count:
        items = _fetch_us_market_value_page(market, start_idx=start_idx, page_size=page_size)
        if not items:
            break

        for item in items:
            market_cap = _parse_float(item.get("marketCap"))
            if market_cap is None or market_cap < min_market_cap_usd:
                continue

            ticker = _normalize_us_company_ticker(item)
            if not ticker:
                continue

            current_price = _parse_float(item.get("currentPrice"))
            change_pct = _parse_float(item.get("changeRate"))

            rows.append(
                {
                    "rank": 0,
                    "ticker": ticker,
                    "name": item.get("itemName") or ticker,
                    "english_name": "",
                    "industry": item.get("sectorName") or "",
                    "market": market,
                    "ticker_pools": ", ".join(ticker_pool_map.get(ticker, [])),
                    "ticker_pool_types": ticker_pool_type_map.get(ticker, []),
                    "is_held": ticker in held_tickers,
                    "current_price": current_price,
                    "change_pct": change_pct,
                    "volume": _parse_int(item.get("tradingVolume")),
                    "market_cap": market_cap,
                    "return_1m_base_date": None,
                    "return_1m_base_price": None,
                    "return_1m_pct": None,
                    "return_3m_base_date": None,
                    "return_3m_base_price": None,
                    "return_3m_pct": None,
                    "return_12m_base_date": None,
                    "return_12m_base_price": None,
                    "return_12m_pct": None,
                    "mdd_12m_pct": None,
                    "sortino_12m": None,
                }
            )
            if len(rows) >= target_count:
                break

        if len(items) < page_size:
            break
        start_idx += 1

    _apply_us_realtime_overlay(rows)
    rows.sort(key=lambda row: (-(row["market_cap"] or 0), row["ticker"]))
    for idx, row in enumerate(rows[:limit], start=1):
        row["rank"] = idx

    return {
        "market": market,
        "total_count": len(rows),
        "count": len(rows[:limit]),
        "rows": rows[:limit],
    }


def load_index_stock_market(index: str, min_market_cap_ukm: int = 0) -> dict[str, Any]:
    """저장된 지수 구성종목(S&P500·나스닥100)에 실시간 시세를 붙인다."""
    constituents = load_index_constituents(index)
    meta = load_index_meta(index)

    ticker_pool_map = load_ticker_pool_map(country_code="us")
    # 화면이 "이미 이 풀에 있는 종목"을 걸러내려면 이름이 아니라 풀 id 가 필요하다.
    ticker_pool_type_map = load_ticker_pool_type_map(country_code="us")
    held_tickers = load_all_holding_tickers(country_code="us")

    min_market_cap_usd = min_market_cap_ukm * 100_000_000

    rows: list[dict[str, Any]] = []
    for item in constituents:
        ticker = str(item.get("ticker") or "").strip().upper()
        if not ticker:
            continue
        sector = str(item.get("sector") or "").strip()
        industry = str(item.get("industry") or "").strip()
        market_cap = item.get("market_cap")
        if min_market_cap_usd > 0 and (market_cap is None or market_cap < min_market_cap_usd):
            continue
        rows.append(
            {
                "rank": 0,
                "ticker": ticker,
                "name": item.get("name") or ticker,
                "english_name": item.get("name") or "",
                "industry": us_display_industry(sector, industry) if industry else us_sector_label(sector),
                "sector": us_display_sector(sector, industry),
                "market": "",
                "ticker_pools": ", ".join(ticker_pool_map.get(ticker, [])),
                "ticker_pool_types": ticker_pool_type_map.get(ticker, []),
                "is_held": ticker in held_tickers,
                "current_price": None,
                "change_pct": None,
                "volume": item.get("volume"),
                "market_cap": market_cap,
                "return_1m_base_date": item.get("return_1m_base_date"),
                "return_1m_base_price": item.get("return_1m_base_price"),
                "return_1m_pct": item.get("return_1m_pct"),
                "return_3m_base_date": item.get("return_3m_base_date"),
                "return_3m_base_price": item.get("return_3m_base_price"),
                "return_3m_pct": item.get("return_3m_pct"),
                "return_12m_base_date": item.get("return_12m_base_date"),
                "return_12m_base_price": item.get("return_12m_base_price"),
                "return_12m_pct": item.get("return_12m_pct"),
                "mdd_12m_pct": item.get("mdd_12m_pct"),
                "sortino_12m": item.get("sortino_12m"),
                # 같은 회사의 클래스 중복(GOOGL/GOOG 등) — 배치가 거래량 큰 클래스만 대표로 남긴다.
                "duplicate_class": bool(item.get("duplicate_class")),
            }
        )

    rows.sort(key=lambda r: (-(r["market_cap"] or 0), r["ticker"]))
    _apply_us_realtime_overlay(rows)

    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx

    return {
        "index": index.upper(),
        "updated_at": meta.get("updated_at", ""),
        "total_count": len(rows),
        "count": len(rows),
        "rows": rows,
    }


def fetch_naver_us_stock_info_map(tickers: set[str] | list[str] | tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """네이버 미국 종목 API에서 요청 티커의 이름·거래소·업종 정보를 조회한다."""
    targets = {str(ticker or "").strip().upper() for ticker in tickers if str(ticker or "").strip()}
    if not targets:
        return {}

    found: dict[str, dict[str, Any]] = {}
    for market in ("NSQ", "NYS"):
        start_idx = 0
        while targets - set(found):
            try:
                page = _fetch_us_market_value_page(market, start_idx=start_idx, page_size=_NAVER_US_PAGE_SIZE_MAX)
            except RuntimeError as exc:
                # 업종/거래소/시총/배당은 보조 enrichment 다. 재시도 후에도 네이버가 실패하면
                # 전체 메타 업데이트를 죽이지 않고, 지금까지 모은 부분 맵으로 진행한다.
                # 누락된 종목은 호출측에서 enrichment 가 스킵되어 기존 DB 값이 보존된다 (가짜값 X).
                logger.warning(
                    "네이버 미국 업종맵 조회 실패 — 보조 데이터 일부/전체 생략하고 진행 (수집 %d건): %s",
                    len(found),
                    exc,
                )
                return found
            if not page:
                break

            for item in page:
                ticker = _normalize_us_company_ticker(item)
                if ticker not in targets or ticker in found:
                    continue
                found[ticker] = {
                    "ticker": ticker,
                    "name": item.get("itemName") or ticker,
                    "english_name": "",
                    "market": market,
                    "industry": item.get("sectorName") or "",
                    "market_cap": _parse_float(item.get("marketCap")),
                    "dividend_yield_ttm": _parse_float(item.get("dividendYield")),
                    "dividend_per_share_ttm": _parse_float(item.get("dps")),
                    "listing_date": None,
                }

            if len(page) < _NAVER_US_PAGE_SIZE_MAX:
                break
            start_idx += 1

    return found


def _apply_us_realtime_overlay(rows: list[dict[str, Any]]) -> None:
    """Toss API를 통해 실시간 가격 정보를 오버레이합니다."""
    tickers = [str(row.get("ticker") or "").strip().upper() for row in rows if row.get("ticker")]
    if not tickers:
        return

    try:
        from services.price_service import get_realtime_snapshot

        snapshot = get_realtime_snapshot("us", tickers)
    except Exception as exc:
        logger.warning("미국 개별주 실시간 가격 오버레이 실패: %s", exc)
        return

    for row in rows:
        ticker = str(row.get("ticker") or "").strip().upper()
        realtime = snapshot.get(ticker)
        if not realtime:
            continue

        now_val = realtime.get("nowVal")
        if now_val is not None:
            row["current_price"] = now_val

        change_rate = realtime.get("changeRate")
        if change_rate is not None:
            row["change_pct"] = change_rate

        for months in (1, 3, 12):
            base_price = _parse_float(row.get(f"return_{months}m_base_price"))
            if base_price is not None and base_price > 0 and row.get("current_price") is not None:
                row[f"return_{months}m_pct"] = round(((float(row["current_price"]) / base_price) - 1.0) * 100.0, 4)
