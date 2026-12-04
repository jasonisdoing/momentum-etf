import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from utils.env import load_env_if_present

from .routes.account_settings import router as account_settings_router
from .routes.alarms import router as alarms_router
from .routes.assets import router as assets_router
from .routes.broker_api import router as broker_api_router
from .routes.broker_mock_orders import router as broker_mock_orders_router
from .routes.daily import router as daily_router
from .routes.dashboard import router as dashboard_router
from .routes.data_sources import router as data_sources_router
from .routes.data_tables import router as data_tables_router
from .routes.holdings import router as holdings_router
from .routes.holdings_components import router as holdings_components_router
from .routes.kor_dividend import router as kor_dividend_router
from .routes.kor_market_stocks import router as kor_market_stocks_router
from .routes.leverage import router as leverage_router
from .routes.live_24h import router as live_24h_router
from .routes.market import router as market_router
from .routes.market_trend import router as market_trend_router
from .routes.memos import router as memos_router
from .routes.monthly import router as monthly_router
from .routes.note import router as note_router
from .routes.pool_backtest import router as pool_backtest_router
from .routes.pool_risk_return import router as pool_risk_return_router
from .routes.pool_settings import router as pool_settings_router
from .routes.quotes import router as quotes_router
from .routes.rank import router as rank_router
from .routes.slack_interactions import router as slack_interactions_router
from .routes.snapshots import router as snapshots_router
from .routes.stocks import router as stocks_router
from .routes.strategy_core_trade import router as strategy_core_trade_router
from .routes.strategy_mix import router as strategy_mix_router
from .routes.strategy_momentum import router as strategy_momentum_router
from .routes.strategy_new_high import router as strategy_new_high_router
from .routes.strategy_portfolio import router as strategy_portfolio_router
from .routes.strategy_trade import router as strategy_trade_router
from .routes.system import router as system_router
from .routes.ticker_detail import router as ticker_detail_router
from .routes.us_market_stocks import router as us_market_stocks_router
from .routes.watchlists import router as watchlists_router
from .routes.weekly import router as weekly_router
from .routes.yearly import router as yearly_router

load_env_if_present()

logger = logging.getLogger(__name__)

app = FastAPI(title="Momentum ETF Internal API")


@app.exception_handler(ValueError)
async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
    """클라이언트 입력 오류 → 400."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_request: Request, exc: RuntimeError) -> JSONResponse:
    """서버 내부 오류 → 500. 스택트레이스는 로그에만 남긴다."""
    logger.exception("RuntimeError in request handler")
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(_request: Request, exc: FileNotFoundError) -> JSONResponse:
    """파일 누락 오류 → 500."""
    logger.exception("FileNotFoundError in request handler")
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def generic_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """처리되지 않은 예외 → 500. 상세 메시지를 클라이언트에 전달한다."""
    logger.exception("Unhandled exception in request handler")
    return JSONResponse(status_code=500, content={"detail": str(exc)})


app.include_router(alarms_router)
app.include_router(assets_router)
app.include_router(holdings_router)
app.include_router(leverage_router)
app.include_router(live_24h_router)
app.include_router(holdings_components_router)
app.include_router(dashboard_router)
app.include_router(daily_router)
app.include_router(data_sources_router)
app.include_router(data_tables_router)
app.include_router(kor_dividend_router)
app.include_router(kor_market_stocks_router)
app.include_router(market_router)
app.include_router(memos_router)
app.include_router(market_trend_router)
app.include_router(note_router)
app.include_router(pool_settings_router)
app.include_router(pool_backtest_router)
app.include_router(pool_risk_return_router)
app.include_router(account_settings_router)
app.include_router(broker_api_router)
app.include_router(broker_mock_orders_router)
app.include_router(quotes_router)
app.include_router(rank_router)
app.include_router(slack_interactions_router)
app.include_router(snapshots_router)
app.include_router(stocks_router)
app.include_router(strategy_mix_router)
app.include_router(strategy_new_high_router)
app.include_router(strategy_portfolio_router)
app.include_router(strategy_momentum_router)
app.include_router(strategy_trade_router)
app.include_router(strategy_core_trade_router)
from fastapi import Request
from pymongo.errors import ConnectionFailure, NetworkTimeout, PyMongoError, ServerSelectionTimeoutError
from starlette.responses import JSONResponse

from utils.db_manager import _reset_connection


@app.middleware("http")
async def catch_mongodb_errors(request: Request, call_next):
    try:
        response = await call_next(request)
        return response
    except Exception as exc:
        msg = str(exc).lower()
        is_db_timeout = isinstance(exc, (NetworkTimeout, ServerSelectionTimeoutError, ConnectionFailure)) or (
            isinstance(exc, PyMongoError) and ("timed out" in msg or "time out" in msg)
        )

        if is_db_timeout:
            global _LAST_DB_ERROR_TIME
            _LAST_DB_ERROR_TIME = time.time()
            # 끊어진 MongoClient 를 초기화해 다음 요청에서 새 연결로 바로 복구되게 한다.
            _reset_connection()
            return JSONResponse(
                status_code=503, content={"detail": "몽고디비 서버 연결 지연(타임아웃)이 발생했습니다."}
            )
        raise exc


app.include_router(system_router)
app.include_router(ticker_detail_router)
app.include_router(us_market_stocks_router)
app.include_router(watchlists_router)
app.include_router(weekly_router)
app.include_router(monthly_router)
app.include_router(yearly_router)
import time

_LAST_DB_ERROR_TIME = 0.0


@app.post("/internal/health/report_error")
def report_error() -> dict[str, str]:
    global _LAST_DB_ERROR_TIME
    _LAST_DB_ERROR_TIME = time.time()
    return {"status": "ok"}


@app.get("/internal/health/diagnostic")
def health_diagnostic() -> dict[str, str | None]:
    from utils.db_manager import get_db_connection_diagnostic

    return get_db_connection_diagnostic()


@app.get("/internal/health")
def health() -> dict[str, str]:
    from utils.db_manager import get_db_connection, get_db_connection_diagnostic

    db = get_db_connection()
    if db is None:
        diag = get_db_connection_diagnostic()
        return JSONResponse(status_code=503, content={"status": "error", **diag})

    if time.time() - _LAST_DB_ERROR_TIME < 60:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": "다른 API에서 최근 DB 통신 타임아웃이 보고되었습니다."},
        )

    try:
        db.command("ping")
        # 실제 쿼리가 처리되는지만 점검하기 위해 timeLimit을 2초로 줍니다.
        db.stock_meta.find_one({}, max_time_ms=2000)
    except Exception as e:
        logger.warning(f"Health check DB query failed: {e}")
        return JSONResponse(status_code=503, content={"status": "error", "detail": f"DB 쿼리 시간 초과: {e}"})

    return {"status": "ok"}
