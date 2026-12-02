"""미니앱·다른 화면이 공유하는 관심목록 API."""

from fastapi import APIRouter, Body, Depends, HTTPException, Query

from fastapi_app.dependencies import require_internal_token
from utils.watchlist_service import WatchlistConflictError, load_watchlists, resolve_watchlist_stock, save_watchlists

router = APIRouter(prefix="/internal/watchlists", tags=["watchlists"])


@router.get("")
def get_watchlists(_: None = Depends(require_internal_token)) -> dict:
    return load_watchlists()


@router.put("")
def put_watchlists(payload: dict = Body(...), _: None = Depends(require_internal_token)) -> dict:
    try:
        return save_watchlists(payload)
    except WatchlistConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get("/resolve")
def resolve_watchlist_ticker(
    ticker: str = Query(...), country: str = Query(...), _: None = Depends(require_internal_token)
) -> dict:
    return resolve_watchlist_stock(ticker, country)


@router.get("/chart")
def get_watchlist_chart(
    country: str = Query(...), ticker: str = Query(...), _: None = Depends(require_internal_token)
) -> dict:
    from utils.watchlist_chart_service import load_watchlist_chart

    return load_watchlist_chart(country, ticker)


@router.get("/names")
def get_watchlist_names(
    country: str = Query(...), tickers: str = Query(...), _: None = Depends(require_internal_token)
) -> dict:
    from utils.watchlist_service import load_watchlist_names

    return load_watchlist_names(country, tickers)


@router.get("/editor-options")
def get_watchlist_editor_options(country: str = Query(...), _: None = Depends(require_internal_token)) -> dict:
    from utils.watchlist_service import load_watchlist_editor_options

    return load_watchlist_editor_options(country)


@router.get("/market-cap")
def get_watchlist_market_cap(country: str = Query(...), _: None = Depends(require_internal_token)) -> dict:
    from utils.watchlist_service import load_watchlist_market_cap_top

    return load_watchlist_market_cap_top(country)
