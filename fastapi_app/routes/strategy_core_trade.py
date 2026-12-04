"""코어 사고팔기 운용 현황 API — 코어 설정·계좌 요약·오늘의 코어 액션."""

from fastapi import APIRouter, Body, Depends, Query

from fastapi_app.dependencies import require_internal_token
from utils.core_trade_service import load_core_trade_view, save_core_trade_settings

router = APIRouter(prefix="/internal/strategy-core-trade", tags=["strategy-core-trade"])


@router.get("")
def get_strategy_core_trade(
    account_id: str | None = Query(None),
    _: None = Depends(require_internal_token),
) -> dict:
    """코어 사고팔기 계좌 목록과 고른 계좌(없으면 첫 계좌)의 코어 설정·요약·오늘의 코어 액션을 반환한다."""
    return load_core_trade_view(account_id)


@router.put("/settings")
def put_strategy_core_trade_settings(
    payload: dict = Body(...),
    _: None = Depends(require_internal_token),
) -> dict:
    """코어 종목풀·사고팔기 원금·코어 최소 비중을 함께 저장하고 갱신된 화면 데이터를 반환한다."""
    account_id = str(payload.get("account_id") or "").strip()
    if not account_id:
        raise ValueError("account_id 가 필요합니다.")
    return save_core_trade_settings(account_id, payload)
