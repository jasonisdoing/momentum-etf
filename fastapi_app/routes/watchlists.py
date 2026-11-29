"""미니앱·다른 화면이 공유하는 관심목록 API."""

from fastapi import APIRouter, Body, Depends, HTTPException, Query

from fastapi_app.dependencies import require_internal_token
from utils.watchlist_service import WatchlistConflictError, load_watchlists, save_watchlists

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
def resolve_watchlist_ticker(ticker: str = Query(...), _: None = Depends(require_internal_token)) -> dict:
    from utils.realtime_quotes import resolve_toss_us_ticker
    from utils.watchlist_service import COUNTRY

    return {"ticker": resolve_toss_us_ticker(ticker), "country_code": COUNTRY}
