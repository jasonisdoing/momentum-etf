"""실시간 시세 조회 — 화면이 표시용 현재가·등락률만 자주 갱신할 때 쓴다.

전략 화면의 선정·판정은 무거워서 5분 캐시(`CACHE_TTL_COMPUTE`)를 쓴다. 그 안에서
바뀌는 건 표시용 가격뿐이므로, 계산 전체를 다시 돌리는 대신 이 API 로 가격만 덮어쓴다.
표준·관심목록 조회는 같은 가격 캐시와 판정을 사용하고, 서버 정책에 따라 신선도만 구분한다.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query

from config import (
    WATCHLIST_CHART_COUNTRIES,
    WATCHLIST_MARKET_CAP_TABS,
    WATCHLIST_REFERENCE_ITEMS,
    watchlist_quote_refresh_seconds,
)
from fastapi_app.dependencies import require_internal_token

router = APIRouter(prefix="/internal/quotes", tags=["quotes"])


@router.get("")
def get_quotes(
    country: str = Query(...),
    tickers: str = Query(..., description="쉼표로 구분한 티커 목록"),
    profile: Literal["standard", "watchlist", "market-cap"] = Query("standard"),
    _: None = Depends(require_internal_token),
    hour_change: bool = False,
) -> dict:
    """티커별 현재가와 등락률을 돌려준다 — `{ticker: {price, change_pct}}`."""
    from services.price_service import (
        get_realtime_cache_meta,
        get_realtime_snapshot,
        get_realtime_snapshot_with_max_age,
        get_reference_quote_snapshot,
        quote_session_changes,
    )

    codes = [code.strip() for code in tickers.split(",") if code.strip()]
    if not codes:
        return {"quotes": {}}

    watchlist = profile in ("watchlist", "market-cap")
    reference_codes = {item["symbol"] for item in WATCHLIST_REFERENCE_ITEMS} if watchlist else set()
    stocks = [code for code in codes if code not in reference_codes]
    references = [code for code in codes if code in reference_codes]
    if not stocks:
        snapshot = {}
    elif watchlist:
        snapshot = get_realtime_snapshot_with_max_age(country, stocks, watchlist_quote_refresh_seconds(country))
    else:
        snapshot = get_realtime_snapshot(country, stocks)
    session_changes = quote_session_changes(country, stocks, snapshot) if watchlist else None
    from utils.market_session import REGULAR

    include_hour_change = (
        hour_change
        and country in WATCHLIST_CHART_COUNTRIES
        and session_changes is not None
        and session_changes["session"] == REGULAR
    )
    now = datetime.now().astimezone()
    futures_by_index = {}
    if profile == "market-cap" and session_changes is not None and session_changes["show_extended"]:
        tab = next((tab for tab in WATCHLIST_MARKET_CAP_TABS if tab["country"] == country), None)
        if tab is not None:
            futures_by_index = {
                symbol: future for symbol, future in tab["extended_futures"].items() if symbol in references
            }
    reference_quotes = get_reference_quote_snapshot([*references, *futures_by_index.values()]) if references else {}
    if reference_quotes:
        snapshot = {
            **snapshot,
            **{symbol: reference_quotes[symbol] for symbol in references if symbol in reference_quotes},
        }
    quotes: dict[str, dict] = {}
    for ticker, entry in (snapshot or {}).items():
        price = (entry or {}).get("nowVal")
        if price is None:
            continue
        change = (entry or {}).get("changeRate")
        quotes[ticker] = {
            "price": float(price),
            "change_pct": float(change) if change is not None else None,
        }
        if watchlist:
            quotes[ticker]["delay_label"] = entry.get("delay_label")
            if ticker in reference_codes:
                quotes[ticker]["refresh_ok"] = entry["refresh_ok"]
            else:
                meta = get_realtime_cache_meta(f"{country}:{ticker}")
                quotes[ticker]["refresh_ok"] = meta is not None and meta["is_stale"] is False
        if session_changes is not None and ticker in session_changes["changes"]:
            quotes[ticker].update(session_changes["changes"][ticker])
        if include_hour_change and quotes[ticker]["refresh_ok"] and entry.get("hasSessionTrade") is not False:
            from utils.watchlist_hour_change import watchlist_hour_change

            quotes[ticker]["hour_change_pct"] = watchlist_hour_change(
                country, ticker, float(price), now, reference=ticker in reference_codes
            )
        if ticker in futures_by_index:
            future = reference_quotes.get(futures_by_index[ticker], {})
            quotes[ticker].update(
                extended_source="futures",
                extended_change_pct=future.get("changeRate") if future.get("refresh_ok") is True else None,
            )
    result = {"quotes": quotes}
    if session_changes is not None:
        result.update(
            session=session_changes["session"],
            show_extended=session_changes["show_extended"],
            show_hour_change=include_hour_change,
        )
    return result
