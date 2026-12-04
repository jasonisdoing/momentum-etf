"""사고팔기 주문 기록 — 우리가 증권사에 보낸 주문과 그 상태(API 주문).

주문은 사다리 지정가를 미리 걸지 않고 **그 순간의 같은 쪽 1호가를 지정가로** 낸다(매수는 매수 1호가, 매도는 매도
1호가). 자동·화면 수동 주문의 잔량은 배치가 같은 쪽 1호가를 최초 주문가 ± 간격의 20% 한계까지 따라 정정한다(`follow_record`).
기록은 **무엇을 보냈는지**(전략·방향·가격·수량)를 남기고, 상태(대기중·부분체결·완료·취소·거부)는
**증권사 체결 조회가 진실**이라 조회할 때마다 거기서 갱신한다. 우리가 상태를 추측하지 않는다.

- 가격·수량은 클라이언트가 보내지 않는다. 서버가 증권사 1호가와 전략 운용 현황(`strategy_trade_service`)의
  매수는 회차 금액과 주문가로 수량을 계산하고 매도는 해당 회차의 남은 수량을 읽는다.
- 증권사는 계좌 설정의 연동으로 정한다(`services.broker_trade_service`, 나무·메리츠). 기록은 계좌 ID 로 묶는다.
- 주문번호 대응: 주문 응답의 주문번호를 그날 주문내역의 주문번호와 같은 번호로 본다(나무는 시장주문번호·통합주문번호가
  같은 번호 공간). 조회 결과에서 못 찾으면 상태를 바꾸지 않고 그 사실을 메시지로 남긴다 — 속성으로 짐작해 맞추지 않는다.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from bson import ObjectId

from core.strategy.trade.rules import WITHDRAWAL_GAP_FRACTION, is_valid_quote, tick_within
from services.broker_api_service import BrokerApiError, OrderUncertainError
from services.broker_trade_service import (
    account_country,
    account_env,
    cancel_order,
    fetch_best_quote,
    list_day_orders,
    list_order_states,
    place_limit_order,
)
from services.broker_trade_service import (
    modify_order as broker_modify_order,
)
from utils.account_settings_store import ACCOUNT_ENV_MOCK, load_account_docs
from utils.db_manager import get_db_connection
from utils.logger import get_app_logger
from utils.market_session import is_instrument_trading_time, trading_time_closed_message
from utils.portfolio_io import return_pct_from_avg_price
from utils.strategy_trade_config import (
    TRADE_MODE_DISABLED,
    round_amount_manwon,
    round_buy_quantity,
    trade_limit_bucket,
    trade_side_mode,
)
from utils.strategy_trade_ledger import (
    SOURCE_API,
    SOURCE_AUTO,
    SOURCE_CONFIRMED,
    SOURCE_MANUAL_ORDER,
    is_buy,
)
from utils.strategy_trade_market import (
    broker_order_date,
    close_text,
    closing_windows,
    format_money,
    is_order_open,
    krw_rate,
    order_venue,
    session_trade_date,
)
from utils.strategy_trade_service import load_settings, load_strategy_view
from utils.strategy_trade_signal_lock import order_limit_lock
from utils.strategy_trade_threads import SIGNAL_RETENTION_DAYS

logger = get_app_logger()
KST = ZoneInfo("Asia/Seoul")
COLLECTION = "strategy_trade_orders"
# 신호 스레드 기록은 사고팔기 설정 문서의 `signal_threads` 목록에 둔다 — 완료하면 지우고, 날짜가 바뀌어도 이어 추적한다.
_CONFIG_COLLECTION = "system_config"
_SETTINGS_KEY = "strategy_trade_settings"
#: 아직 끝나지 않은 상태 — 이 동안 체결 조회로 상태를 갱신한다.
ACTIVE_STATUSES = ("submitting", "pending", "partial")
#: 끝난 상태 — 만료는 접수일이 지났는데도 증권사가 미체결로 답하는 당일 주문이다.
FINISHED_STATUSES = ("filled", "canceled", "rejected", "expired")
#: 전송 결과를 모른 채 이 시간이 지난 기록은 거부로 정리한다.
_SUBMIT_TIMEOUT_SECONDS = 120
#: 합성 신호 주문의 따라가기 정정 한계(%) — 최초 주문가 기준 매수 +1% / 매도 -1%.
MIX_FOLLOW_LIMIT_PCT = 1.0
_AMOUNT_LIMIT_KEYS = {"long": "api_order_max_amount", "short": "api_order_max_short_amount"}
AMOUNT_LIMIT_LABELS = {"long": "롱", "short": "숏"}
AMOUNT_CONFIRMATION_NUMBERS = ("limit_krw", "used_krw", "amount_krw", "projected_krw")


class RoundNotOrderableError(BrokerApiError):
    """주문하려던 회차가 이미 주문 대상이 아니다(보유 상태가 바뀜) — 다시 눌러도 같은 결과라 슬랙 버튼을 되살리지 않는다.

    ``done`` 은 그 회차가 이미 처리됐는지(다른 주문으로 체결됨)다 — 참이면 실패가 아니라 완료로 다룬다.
    """

    def __init__(self, message: str, *, done: bool) -> None:
        super().__init__(message)
        self.done = done


class OrderPrecheckError(BrokerApiError):
    """최초 주문 전송 전 검증 실패 — 접수 여부 불명과 구분한다."""


class OrderAmountLimitError(OrderPrecheckError):
    """순매수 금액 한도 초과. 수동 주문 확인에 같은 계산값을 사용한다."""

    def __init__(self, terms: dict[str, Any]) -> None:
        self.terms = terms
        super().__init__(
            f"오늘 {AMOUNT_LIMIT_LABELS[terms['bucket']]} 주문 금액 한도({terms['limit_krw']:,}원)를 넘습니다 — "
            f"순매수 이미 {terms['used_krw']:,}원, 이번 {terms['amount_krw']:,}원입니다."
        )


def _amount_limit_excess(bucket: str, limit_krw: int, used_krw: int, amount_krw: int) -> dict[str, Any] | None:
    projected_krw = used_krw + amount_krw
    if projected_krw <= limit_krw:
        return None
    return {
        "bucket": bucket,
        "limit_krw": limit_krw,
        "used_krw": used_krw,
        "amount_krw": amount_krw,
        "projected_krw": projected_krw,
    }


def buy_amount_limit_preview(account_id: str, amount: int | float, country: str, bucket: str) -> dict[str, Any] | None:
    """수동 매수 확인용. 주문 단계에서 계좌 잠금 안에 같은 계산을 다시 한다."""
    if account_env(account_id) == ACCOUNT_ENV_MOCK:
        return None
    usage = order_limit_usage(account_id)
    if not usage["enabled"]:
        return None
    limit = usage["amounts"][bucket]
    if not limit["max_amount"]:
        raise _missing_amount_limit(account_id, bucket)
    return _amount_limit_excess(bucket, limit["max_amount"], limit["used_amount"], round(amount * krw_rate(country)))


def amount_limit_approval_covers(terms: dict[str, Any], approved: dict[str, Any] | None) -> bool:
    return bool(
        approved
        and approved.get("day") == _now().date().isoformat()
        and terms["bucket"] == approved.get("bucket")
        and terms["limit_krw"] == approved["limit_krw"]
        and terms["amount_krw"] <= approved["amount_krw"]
        and terms["projected_krw"] <= approved["projected_krw"]
    )


@contextmanager
def order_precheck(account_id: str, strategy_id: str, side: str):
    """최초 주문 전 검증 구간만 표시한다. 주문 접수 이후에는 사용하지 않는다."""
    try:
        yield
    except (RoundNotOrderableError, OrderAmountLimitError):
        raise
    except Exception as exc:
        logger.warning(
            "[BROKER-ORDER] stage=precheck account=%s strategy=%s side=%s order_sent=false error=%s",
            account_id,
            strategy_id,
            side,
            type(exc).__name__,
        )
        raise OrderPrecheckError(
            f"주문 전 확인에 실패했습니다. 주문은 전송하지 않았습니다. 다시 시도해주세요. 상세: {exc}"
        ) from exc


_index_ready = False


def _orders():
    global _index_ready
    db = get_db_connection()
    if db is None:
        raise RuntimeError("MongoDB 연결에 실패했습니다.")
    collection = db[COLLECTION]
    if not _index_ready:
        collection.create_index([("account_id", 1), ("created_at", -1)])
        _index_ready = True
    return collection


def _now() -> datetime:
    return datetime.now(KST)


def _require_round_state(strategy: dict[str, Any], side: str, round_no: int) -> dict[str, Any]:
    """그 회차가 지금도 주문 대상인지 보유 상태로만 확인한다 — 매도는 보유 중, 매수는 다음 회차.

    가격은 보지 않는다: 신호 가격과의 차이는 슬랙 확인 모달이 보여 주고 사람이 승인한다.
    """
    row = next((item for item in strategy["rounds"] if item["round"] == round_no), None)
    if row is None:
        raise BrokerApiError(f"{strategy['label']} 에 {round_no}호 회차가 없습니다.")
    orderable = row["held"] and round_no == strategy["status"]["held_count"] if side == "sell" else row["is_next"]
    if not orderable:
        word = "매도" if side == "sell" else "매수"
        raise RoundNotOrderableError(
            f"{strategy['label']} {round_no}호는 지금 {word}할 수 있는 회차가 아닙니다.",
            done=round_done(strategy, {"side": side, "round": round_no}),
        )
    return row


def find_duplicate_order(account_id: str, strategy_id: str, side: str) -> dict[str, Any] | None:
    """일부 체결로 보유 회차 번호가 바뀌어도 같은 방향의 진행 중인 주문을 찾는다."""
    return _orders().find_one(
        {"account_id": account_id, "strategy_id": strategy_id, "side": side, "status": {"$in": list(ACTIVE_STATUSES)}}
    )


def thread_has_filled_order(thread_ts: str) -> bool:
    """이 신호 스레드로 낸 주문 중 체결된 것이 있는지 — 있으면 체결 결과는 주문 결과 알림(`notify_finished_orders`)이 이미 알린다."""
    return _orders().find_one({"slack.thread_ts": thread_ts, "filled_quantity": {"$gt": 0}}, {"_id": 1}) is not None


def _signal_order_keys(strategy_ids: list[str], status_filter: dict[str, Any]) -> set[tuple[str, int, str]]:
    records = _orders().find(
        {"strategy_id": {"$in": strategy_ids}, **status_filter, "round": {"$ne": None}},
        {"strategy_id": 1, "round": 1, "side": 1},
    )
    return {(record["strategy_id"], record["round"], record["side"]) for record in records}


def active_order_keys(strategy_ids: list[str]) -> set[tuple[str, int, str]]:
    """이 전략들의 아직 끝나지 않은 신호 주문 — (전략, 회차, 구분) 집합(화면 표시용)."""
    return _signal_order_keys(strategy_ids, {"status": {"$in": list(ACTIVE_STATUSES)}})


def finished_since_keys(strategy_ids: list[str], since: str) -> set[tuple[str, int, str]]:
    """``since``(KST ISO) 이후에 끝난 신호 주문 — (전략, 회차, 구분) 집합.

    그 시각 전에 계산한 원장은 이 주문의 체결을 아직 모를 수 있어, 그 원장으로 낸 트리거를 거르는 데 쓴다.
    """
    return _signal_order_keys(strategy_ids, {"status": {"$in": list(FINISHED_STATUSES)}, "updated_at": {"$gt": since}})


def filled_since_keys(ledger_at_by_strategy: dict[str, str]) -> set[tuple[str, int, str]]:
    """전략별 원장 계산 시각 이후 체결 완료(`filled`)됐으나 원장에 아직 반영되지 않은 (전략, 회차, 구분) 집합."""
    if not ledger_at_by_strategy:
        return set()
    earliest = min(ledger_at_by_strategy.values())
    records = _orders().find(
        {
            "strategy_id": {"$in": list(ledger_at_by_strategy)},
            "status": "filled",
            "round": {"$ne": None},
            "updated_at": {"$gt": earliest},
        },
        {"strategy_id": 1, "round": 1, "side": 1, "updated_at": 1},
    )
    return {
        (record["strategy_id"], record["round"], record["side"])
        for record in records
        if str(record.get("updated_at") or "") > ledger_at_by_strategy[record["strategy_id"]]
    }


def active_order_count(account_id: str) -> int:
    """이 계좌의 아직 끝나지 않은 신호 주문 수(요약 알림용)."""
    return _orders().count_documents({"account_id": account_id, "status": {"$in": list(ACTIVE_STATUSES)}})


def _require_no_duplicate(account_id: str, strategy_id: str, side: str) -> None:
    found = find_duplicate_order(account_id, strategy_id, side)
    if found is not None:
        raise BrokerApiError(f"{'매도' if side == 'sell' else '매수'} 주문이 이미 있습니다({found['status']}).")


def _require_no_manual_order(strategy: dict[str, Any], side: str) -> None:
    """증권사에 같은 종목·같은 구분의 미체결 수동 주문이 걸려 있으면 막는다 — 중복 주문을 피하려면 그 주문부터 정리해야 한다."""
    found = [order for order in strategy["manual_orders"] if order["side"] == side]
    if found:
        word = "매도" if side == "sell" else "매수"
        detail = ", ".join(f"{order['price']:,.0f}원 {order['quantity']:,}주" for order in found)
        raise BrokerApiError(
            f"{strategy['label']}에 증권사 미체결 {word} 주문이 있어 주문할 수 없습니다({detail}) — 먼저 정리하세요."
        )


def _today_api_orders(account_id: str) -> list[dict[str, Any]]:
    """오늘 API 로 낸 사고팔기 주문 중 한도에 세는 것 — 합성(`mix`)은 제외하고 진행 중이거나 체결된 주문만 센다."""
    today = _now().strftime("%Y-%m-%d")
    return list(
        _orders().find(
            {
                "account_id": account_id,
                "strategy_id": {"$ne": "mix"},
                "created_at": {"$gte": today},
                "status": {"$in": [*ACTIVE_STATUSES, "filled"]},
            }
        )
    )


DAILY_TOTAL_ORDER_CAP_MULTIPLIER = 4


def _net_buy_amount(orders: list[dict[str, Any]]) -> int | float:
    return sum(record["price"] * record["quantity"] * (1 if record["side"] == "buy" else -1) for record in orders)


def _net_buy_count(orders: list[dict[str, Any]]) -> int:
    """주문들의 순매수 건수(매수 − 매도, 순매도면 음수)."""
    return sum(1 if record["side"] == "buy" else -1 for record in orders)


def _daily_total_order_cap(max_count: int | None) -> int | None:
    return max_count * DAILY_TOTAL_ORDER_CAP_MULTIPLIER if max_count else None


def _net_buy_krw(account_id: str, orders: list[dict[str, Any]]) -> int:
    """주문들의 순매수(매수 − 매도, 순매도면 음수)를 원화로 — 금액 한도에 세는 사용량. 0이면 환율을 읽지 않는다."""
    signed = _net_buy_amount(orders)
    if signed == 0:
        return 0
    return round(signed * krw_rate(account_country(account_id)))


def _orders_by_amount_bucket(orders: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {bucket: [] for bucket in _AMOUNT_LIMIT_KEYS}
    legacy_us = any("limit_bucket" not in order and order.get("country") == "us" for order in orders)
    # 기존 미장 기록은 표시 이름으로 티커를 저장했으므로 전략의 원본 종목명을 조회한다.
    strategies = load_settings()["strategies"] if legacy_us else {}
    for order in orders:
        bucket = order.get("limit_bucket")
        if bucket is None:
            label = order["strategy_label"]
            if order.get("country") == "us" and (strategy := strategies.get(order["strategy_id"])):
                label = strategy["name"]
            bucket = trade_limit_bucket(label)
        grouped[bucket].append(order)
    return grouped


def order_limit_usage(account_id: str) -> dict[str, Any]:
    """오늘 API 주문 한도와 사용량(화면 표시용) — 주문 직전 검사(`_require_order_allowed`)와 같은 계산이다.

    계좌 전체 건수와 방향별 금액은 각각 순매수(매수 − 매도) 기준이다.
    """
    doc = next(doc for doc in load_account_docs() if doc["account_id"] == account_id)
    used = _today_api_orders(account_id)
    max_count = doc.get("api_order_max_count")
    return {
        "enabled": bool(doc.get("api_order_enabled")),
        "max_count": max_count,
        "used_count": _net_buy_count(used),
        "total_count": len(used),
        "max_total_count": _daily_total_order_cap(max_count),
        "amounts": {
            bucket: {
                "max_amount": doc.get(_AMOUNT_LIMIT_KEYS[bucket]),
                "used_amount": _net_buy_krw(account_id, records),
            }
            for bucket, records in _orders_by_amount_bucket(used).items()
        },
    }


def _require_order_allowed(
    account_id: str,
    env: str,
    amount: int | float,
    net_count: int,
    total_count: int,
    *,
    bucket: str,
    amount_approval: dict[str, Any] | None = None,
) -> None:
    """운영 계좌의 주문 안전 장치 — 계좌의 API 주문 스위치와 하루 순매수 건수·금액 한도 및 총 주문 상한. 모의 계좌는 막지 않는다.

    ``net_count`` 는 이번 주문의 순매수 건수(매수 +1, 매도 -1, 매도 후 재매수 0),
    ``total_count`` 는 이번 주문의 총 API 건수(단건 1, 매도 후 재매수 2),
    ``amount`` 는 이번 주문의 순금액(종목 통화)이다 — 매수는 +, 매도는 −.
    매도는 순매수 한도를 쓰지 않고 오히려 되돌려 주되, 폭주 방지용 일일 총 건수 상한(설정의 4배)만 적용한다.
    """
    rate = _order_limit_rate(account_id, env, amount)
    _check_order_allowed(
        account_id, env, amount, net_count, rate, total_count, bucket=bucket, amount_approval=amount_approval
    )


def _order_limit_rate(account_id: str, env: str, amount: int | float) -> float | None:
    return krw_rate(account_country(account_id)) if env != ACCOUNT_ENV_MOCK and amount > 0 else None


def require_api_order_enabled(account_id: str, env: str) -> dict[str, Any] | None:
    """운영 계좌의 API 주문 허용 스위치(`api_order_enabled`)를 확인하고 계좌 설정을 반환한다."""
    if env == ACCOUNT_ENV_MOCK:
        return None
    doc = next(doc for doc in load_account_docs() if doc["account_id"] == account_id)
    if not doc.get("api_order_enabled"):
        raise BrokerApiError(
            f"'{doc['account_id']}' 계좌는 API 주문이 꺼져 있습니다 — 계좌 설정에서 주문 허용을 켜세요."
        )
    return doc


def _missing_amount_limit(account_id: str, bucket: str) -> BrokerApiError:
    return BrokerApiError(f"'{account_id}' 계좌의 하루 {AMOUNT_LIMIT_LABELS[bucket]} 한도가 설정돼 있지 않습니다.")


def _check_order_allowed(
    account_id: str,
    env: str,
    amount: int | float,
    net_count: int,
    rate: float | None,
    total_count: int,
    *,
    bucket: str,
    amount_approval: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """조회한 환율로 최신 계좌 설정·주문 기록을 검사한다. 외부 API는 호출하지 않는다."""
    doc = require_api_order_enabled(account_id, env)
    if doc is None:
        return None
    max_count = doc.get("api_order_max_count")
    if not max_count:
        raise BrokerApiError(f"'{account_id}' 계좌의 거래수 한도가 설정돼 있지 않습니다.")
    used = _today_api_orders(account_id)
    max_total_count = _daily_total_order_cap(max_count)
    if max_total_count is not None and len(used) + total_count > max_total_count:
        raise BrokerApiError(
            f"오늘 총 주문 건수 상한({max_total_count}건, 매수+매도)을 넘습니다 — 이미 {len(used)}건입니다."
        )
    used_net_count = _net_buy_count(used)
    if net_count > 0 and used_net_count + net_count > max_count:
        raise BrokerApiError(f"오늘 순매수 건수 한도({max_count}건)를 넘습니다 — 순매수 이미 {used_net_count}건입니다.")
    # 단독 매도는 금액 한도 없이 허용하고, 재매수가 포함된 주문은 해당 한도가 필요하다.
    max_amount = doc.get(_AMOUNT_LIMIT_KEYS[bucket])
    if (net_count > 0 or total_count == 2) and not max_amount:
        raise _missing_amount_limit(account_id, bucket)
    if amount <= 0:
        return None
    if rate is None:
        raise BrokerApiError("매수 한도 검사에 원화 환율이 필요합니다.")
    used_krw = round(_net_buy_amount(_orders_by_amount_bucket(used)[bucket]) * rate)
    amount_krw = round(amount * rate)
    excess = _amount_limit_excess(bucket, max_amount, used_krw, amount_krw)
    if excess and not amount_limit_approval_covers(excess, amount_approval):
        raise OrderAmountLimitError(excess)
    return excess


def _profit_metrics(strategy: dict[str, Any], row: dict[str, Any] | None, price: int | float) -> dict[str, Any]:
    """주문 호가 기준 종목 전체 수익률(평균단가 대비)과 회차 수익률(매수 체결가 대비)을 계산한다."""
    avg_price = strategy["status"].get("average_price")
    fill_price = (row.get("fill_price") or row.get("buy_price")) if row is not None and row.get("held", True) else None
    return {
        "average_price": avg_price,
        "stock_profit_pct": return_pct_from_avg_price(price, avg_price) if avg_price else None,
        "round_fill_price": fill_price,
        "round_profit_pct": return_pct_from_avg_price(price, fill_price) if fill_price else None,
    }


def resolve_order(
    account_id: str,
    pool: str,
    strategy_id: str,
    side: str,
    round_no: int | None,
    *,
    fresh: bool,
) -> dict[str, Any]:
    """주문 내용 — 가격은 **그 순간의 같은 쪽 1호가 지정가**(매수는 매수 1호가, 매도는 매도 1호가), 매수 수량은 회차 금액과 지정가로, 매도 수량은 해당 회차의 실제 잔여 주수로 정한다.

    스프레드를 내지 않는 지정가 중 가장 앞 가격이다. 사다리 지정가를 미리 걸지 않는다 — 주문하는 순간의 시장 호가로만 낸다.
    `round_no` 가 있으면(신호 주문) 그 회차가 지금도 주문 대상인지 확인하고, 비교용 `signal_price`(매도 목표·매수선,
    정해진 시각에 사는 1호는 None)를 함께 준다. `quote_label` 은 가격으로 쓴 호가의 이름이다.

    ``fresh`` 가 참이면 보유 회차를 증권사에서 새로 계산한다(수 초) — 실제 주문 직전 검증용이다. 거짓이면 배치가
    저장해 둔 것을 읽는다(1초 안팎) — 슬랙 모달은 3초 안에 열어야 해서 이쪽을 쓴다.

    운영 계좌는 전략의 운용 계좌로만 주문한다 — 다른 계좌의 체결로 회차를 세는 전략이라 엉뚱한 계좌에 사면
    회차가 어긋난다. 모의 계좌는 주문 경로 시험용이라 어느 전략 종목이든 받는다.
    """
    if side not in ("buy", "sell"):
        raise BrokerApiError(f"알 수 없는 주문 구분입니다: {side}")
    strategy = _order_strategy(account_id, pool, strategy_id, fresh=fresh)
    require_trade_side(strategy, side)
    require_order_session(strategy, now=_now())
    _require_no_manual_order(strategy, side)
    signal_price = None
    target_round = round_no
    if side == "sell" and target_round is None:
        target_round = strategy["status"]["held_count"]
        if not target_round:
            raise RoundNotOrderableError(f"{strategy['label']}에 매도할 보유 회차가 없습니다.", done=True)
    row = _require_round_state(strategy, side, target_round) if target_round is not None else None
    if round_no is not None:
        signal_price = row["sell_limit"] if side == "sell" else (None if row["close_entry"] else row["buy_limit"])
    if side == "buy":
        # 호가(증권사 API)와 환율 조회는 독립적이므로 병렬로 호출해 모달 대기 시간을 줄인다.
        with ThreadPoolExecutor(max_workers=2) as executor:
            quote_fut = executor.submit(resolve_order_quote, strategy, side)
            rate_fut = executor.submit(krw_rate, strategy["country"])
            venue, label, price, depth = quote_fut.result()
            rate = rate_fut.result()
        quantity = _buy_quantity(
            strategy,
            price,
            account_id,
            rate,
            round_no=target_round if target_round is not None else strategy["status"]["held_count"] + 1,
        )
    else:
        venue, label, price, depth = resolve_order_quote(strategy, side)
        quantity = row["quantity"]
    return {
        "strategy_label": strategy["label"],
        "limit_bucket": strategy["limit_bucket"],
        "ticker": strategy["ticker"],
        "quantity": quantity,
        "price": price,
        "signal_price": signal_price,
        "quote_label": label,
        "quote_depth": depth,
        "venue": venue,
        "country": strategy["country"],
        "instrument_kind": strategy["instrument_kind"],
        **_profit_metrics(strategy, row, price),
    }


def resolve_order_quote(strategy: dict[str, Any], side: str) -> tuple[str, str, int | float, dict | None]:
    """단건 주문은 공통 거래소 판정과 같은 쪽 1호가를 사용한다 — (거래소, 호가 이름, 가격, 단계 호가(확인창 표시용))."""
    venue = _order_venue(strategy, now=_now())
    quote = fetch_best_quote(strategy["account_id"], strategy["ticker"], venue)
    label, price = ("매수 1호가", quote["bid"]) if side == "buy" else ("매도 1호가", quote["ask"])
    _require_valid_quote(strategy, label, price)
    return venue, label, price, quote["depth"]


def _buy_quantity(strategy: dict[str, Any], price: int, account_id: str, rate: float, *, round_no: int) -> int:
    size = round_amount_manwon(strategy["config"]["round_size"], round_no)
    quantity = round_buy_quantity(size, price, rate)
    if quantity == 0:
        raise BrokerApiError(
            f"{strategy['label']}: {round_no}호 매수 금액 {size:,}만원으로 "
            f"{format_money(price, strategy['country'])}에 1주도 살 수 없습니다."
        )
    if account_id == strategy["account_id"] and quantity * price > strategy["cash"]:
        raise BrokerApiError(f"{strategy['label']}: 계좌 현금으로 {quantity:,}주를 살 수 없습니다.")
    return quantity


def require_trade_side(strategy: dict[str, Any], side: str) -> None:
    """이전 슬랙 버튼도 현재 활성화 설정에서 막힌 방향이면 접수하지 않는다."""
    if trade_side_mode(strategy["config"]["mode"], side) == TRADE_MODE_DISABLED:
        word = "매수" if side == "buy" else "매도"
        raise RoundNotOrderableError(f"{strategy['label']} 전략은 {word}가 정지 상태입니다.", done=False)


def require_order_session(instrument: dict[str, Any], *, now: datetime) -> None:
    """수동 주문 확인과 실행은 종목별 공통 거래 시간을 따른다."""
    if not is_instrument_trading_time(instrument["country"], instrument["instrument_kind"], now=now):
        raise BrokerApiError(trading_time_closed_message(instrument["country"], instrument["instrument_kind"], now=now))


def _order_venue(strategy: dict[str, Any], *, now: datetime) -> str:
    """지금 이 전략 종목에 주문을 낼 거래소(국장 KRX·NXT, 미장은 종목의 거래소 코드) — 거래 시간 밖이면 주문할 수 없어 막는다."""
    try:
        return order_venue(strategy["country"], strategy["instrument_kind"], strategy.get("exchange"), now=now)
    except ValueError as exc:
        raise BrokerApiError(f"{strategy['label']}: {exc}") from exc


def _require_valid_quote(strategy: dict[str, Any], label: str, price: int) -> None:
    if not is_valid_quote(price, kind=strategy["instrument_kind"], country=strategy["country"]):
        raise BrokerApiError(
            f"{strategy['ticker']} {label} {format_money(price, strategy['country'])}이 호가 단위와 맞지 않습니다."
        )


def _order_strategy(account_id: str, pool: str, strategy_id: str, *, fresh: bool) -> dict[str, Any]:
    """주문할 전략의 운용 현황 — 단건 전략만 조회해 불필요한 풀 전체 원장·시세 계산을 막는다."""
    strategy = load_strategy_view(strategy_id, fresh=fresh)
    if strategy is None or (isinstance(strategy, dict) and "error" not in strategy and strategy.get("pool") != pool):
        raise BrokerApiError(f"{pool} 종목풀에 '{strategy_id}' 전략이 없습니다.")
    if "error" in strategy:
        raise BrokerApiError(f"'{strategy_id}' 전략의 보유 회차를 확인할 수 없습니다: {strategy['error']}")
    if account_env(account_id) != ACCOUNT_ENV_MOCK and account_id != strategy["account_id"]:
        raise BrokerApiError(
            f"{strategy['label']} 전략의 운용 계좌는 '{strategy['account_id']}' 입니다 — 다른 운영 계좌로는 주문하지 않습니다."
        )
    return strategy


def resolve_swap(account_id: str, pool: str, strategy_id: str, round_no: int, *, fresh: bool) -> dict[str, Any]:
    """매도 후 재매수 주문 내용 — **같은 쪽 1호가**로 판다(매도 1호가)·산다(매수 1호가).

    그 회차를 팔면 다음 매수선(앞 회차 체결가 −간격%)이 매도가 이상이라 팔자마자 다시 사게 되는 경우에만 낸다
    (`rebuy_after_sell`). 매도는 회차의 남은 수량, 재매수는 회차 금액과 매수 1호가로 계산한다.
    """
    strategy = _order_strategy(account_id, pool, strategy_id, fresh=fresh)
    require_trade_side(strategy, "sell")
    require_trade_side(strategy, "buy")
    require_order_session(strategy, now=_now())
    _require_no_manual_order(strategy, "sell")
    _require_no_manual_order(strategy, "buy")
    row = _require_round_state(strategy, "sell", round_no)
    if not row["rebuy_after_sell"]:
        raise RoundNotOrderableError(f"{strategy['label']} {round_no}호는 매도 후 재매수 대상이 아닙니다.", done=False)
    venue = _order_venue(strategy, now=_now())
    # 호가(증권사 API)와 환율 조회는 독립적이므로 병렬로 호출한다.
    with ThreadPoolExecutor(max_workers=2) as executor:
        quote_fut = executor.submit(fetch_best_quote, strategy["account_id"], strategy["ticker"], venue)
        rate_fut = executor.submit(krw_rate, strategy["country"])
        quote = quote_fut.result()
        rate = rate_fut.result()
    _require_valid_quote(strategy, "매도 1호가", quote["ask"])
    _require_valid_quote(strategy, "매수 1호가", quote["bid"])
    return {
        "strategy_label": strategy["label"],
        "limit_bucket": strategy["limit_bucket"],
        "ticker": strategy["ticker"],
        "sell_quantity": row["quantity"],
        "buy_quantity": _buy_quantity(strategy, quote["bid"], account_id, rate, round_no=round_no),
        "sell_price": quote["ask"],
        "buy_price": quote["bid"],
        "quote_depth": quote["depth"],
        "signal_price": row["sell_limit"],
        "venue": venue,
        "country": strategy["country"],
        "instrument_kind": strategy["instrument_kind"],
        **_profit_metrics(strategy, row, quote["ask"]),
    }


def place_order(
    account_id: str,
    pool: str,
    strategy_id: str,
    side: str,
    round_no: int | None,
    slack: dict[str, str] | None,
    *,
    amount_approval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """전략 종목을 같은 쪽 1호가 지정가로 계좌에 주문하고 기록한다.

    `round_no` 는 신호 주문(신호 메시지의 회차 버튼)만 넘긴다 — 회차 보유 상태와 중복을 확인하고 기록에 남긴다.
    `slack`(채널·메시지 ts)은 슬랙 메시지로 낸 주문만 넘긴다 — 있으면 끝난 뒤 그 스레드로 알린다. 없으면(모달의
    직접 주문) 매도만 받는다: 매수는 슬랙의 사람 리뷰를 거치게 한다.
    """
    if slack is None and side != "sell":
        raise BrokerApiError("모달에서 직접 내는 주문은 매도만 됩니다 — 매수는 슬랙 주문 메시지로 내세요.")
    if side != "buy" or not slack or slack.get("auto"):
        amount_approval = None
    env = account_env(account_id)
    # 주문 직전이라 저장된 원장이 아니라 지금 증권사 기준으로 다시 계산한다.
    with order_precheck(account_id, strategy_id, side):
        order = resolve_order(account_id, pool, strategy_id, side, round_no, fresh=True)
        _require_no_duplicate(account_id, strategy_id, side)
        sign = 1 if side == "buy" else -1
        _require_order_allowed(
            account_id,
            env,
            sign * order["price"] * order["quantity"],
            sign,
            1,
            bucket=order["limit_bucket"],
            amount_approval=amount_approval,
        )
        base = _record_base(env, account_id, pool, strategy_id, round_no, order, slack)
    return {
        **submit_order_record(base, side, order["price"], amount_approval=amount_approval),
        "signal_price": order["signal_price"],
    }


def place_swap(account_id: str, pool: str, strategy_id: str, round_no: int, slack: dict[str, str]) -> dict[str, Any]:
    """매도 후 재매수 — 매도(매도 1호가)와 매수(매수 1호가) 지정가를 한 짝(`pair_id`)으로 낸다.

    매도가 접수되지 않으면 매수도 내지 않는다(오류). 매도는 접수됐는데 매수가 실패하면 매수 기록을 거부로 남기고
    `buy_error` 로 알린다 — 매도만 걸린 것은 보통의 매도 신호 주문과 같다.
    """
    from uuid import uuid4

    env = account_env(account_id)
    with order_precheck(account_id, strategy_id, "sell"):
        order = resolve_swap(account_id, pool, strategy_id, round_no, fresh=True)
        _require_no_duplicate(account_id, strategy_id, "sell")
        _require_no_duplicate(account_id, strategy_id, "buy")
        amount = order["buy_price"] * order["buy_quantity"] - order["sell_price"] * order["sell_quantity"]
        _require_order_allowed(account_id, env, amount, 0, 2, bucket=order["limit_bucket"])
        base = _record_base(
            env, account_id, pool, strategy_id, round_no, {**order, "quantity": order["sell_quantity"]}, slack
        )
    base["pair_id"] = uuid4().hex
    sell = submit_order_record(base, "sell", order["sell_price"])
    try:
        buy = submit_order_record({**base, "quantity": order["buy_quantity"]}, "buy", order["buy_price"])
    except BrokerApiError as exc:
        return {"sell": sell, "buy": None, "buy_error": str(exc), "signal_price": order["signal_price"]}
    return {"sell": sell, "buy": buy, "buy_error": None, "signal_price": order["signal_price"]}


def _require_current_signal(signal_ts: str, account_id: str, pool: str, strategy_id: str, round_no: int) -> None:
    """직전 갱신된 원장으로 신호 이후 체결을 확인해 이전 사이클의 주문을 막는다."""
    from utils.strategy_trade_notify import _entry_filled
    from utils.strategy_trade_threads import _messages, complete_signal_thread

    root = _messages().find_one({"thread_ts": signal_ts, "ts": signal_ts})
    if root is None or root.get("withdrawal_text") or root.get("signal_completed") or root.get("signal_expired"):
        raise RoundNotOrderableError("이미 종료되었거나 확인할 수 없는 신호입니다.", done=True)
    strategy = _order_strategy(account_id, pool, strategy_id, fresh=False)
    fills = {row["round"]: row["fill_price"] for row in strategy["rounds"] if row["held"]}
    if any(
        _entry_filled(entry, strategy["status"]["held_count"], fills, strategy["fill_events"])
        for entry in root.get("signal_entries", [])
        if entry["round"] == round_no
    ):
        if any(entry.get("origin") == "manual" for entry in root.get("signal_entries", [])):
            complete_signal_thread(signal_ts)
        raise RoundNotOrderableError("이 신호의 회차는 이미 체결됐습니다. 새 신호를 사용하세요.", done=True)


def _record_base(
    env: str,
    account_id: str,
    pool: str,
    strategy_id: str,
    round_no: int | None,
    order: dict[str, Any],
    slack: dict[str, str] | None,
) -> dict[str, Any]:
    """주문 기록의 공통 필드 — 구분·가격·상태는 `submit_order_record` 이 채운다."""
    from utils.strategy_trade_threads import signal_is_manual

    if slack is not None and round_no is not None:
        _require_current_signal(slack["thread_ts"], account_id, pool, strategy_id, round_no)
    origin = SOURCE_MANUAL_ORDER if slack and signal_is_manual(slack["thread_ts"]) else SOURCE_CONFIRMED
    return {
        "signal_origin": origin,
        "env": env,
        "account_id": account_id,
        "pool": pool,
        "strategy_id": strategy_id,
        "round": round_no,
        "strategy_label": order["strategy_label"],
        "limit_bucket": order["limit_bucket"],
        "ticker": order["ticker"],
        "quantity": order["quantity"],
        # 주문을 낸 거래소 — 취소·만료·마감 경고가 이 거래소 기준이다.
        "venue": order["venue"],
        "country": order["country"],
        "instrument_kind": order["instrument_kind"],
        "slack": slack,
    }


def submit_order_record(
    base: dict[str, Any], side: str, price: int | float, *, amount_approval: dict[str, Any] | None = None
) -> dict[str, Any]:
    """기록을 남기고 증권사에 지정가 주문을 보낸다 → 기록(직렬화). 실패는 기록에 남기고 그대로 올린다."""
    now = _now()
    instrument = {**base, "label": base["strategy_label"], "exchange": base["venue"]}
    if _order_venue(instrument, now=now) != base["venue"]:
        raise BrokerApiError("주문 거래소가 바뀌었습니다. 호가를 다시 확인하세요.")
    doc = {
        **base,
        "side": side,
        "price": price,
        "initial_price": price,
        "order_no": None,
        "filled_quantity": 0,
        "average_fill_price": 0.0,
        "status": "submitting",
        "message": "",
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
        "slack_notified": False,
    }
    orders = _orders()
    is_mix = base.get("strategy_id") == "mix" or base.get("mix_action_key") is not None
    if is_mix:
        require_api_order_enabled(base["account_id"], base["env"])
        inserted = orders.insert_one(doc)
    else:
        sign = 1 if side == "buy" else -1
        amount = price * base["quantity"] * sign
        rate = _order_limit_rate(base["account_id"], base["env"], amount)
        # 다른 종목의 주문도 이 기록을 한도 사용량으로 보게 만든 뒤 외부 API를 호출한다.
        with order_limit_lock(base["account_id"]):
            excess = _check_order_allowed(
                base["account_id"],
                base["env"],
                amount,
                sign,
                rate,
                1,
                bucket=base["limit_bucket"],
                amount_approval=amount_approval,
            )
            if excess and amount_approval is not None:
                approved_krw = min(amount_approval["amount_krw"], amount_approval["projected_krw"] - excess["used_krw"])
                # 정정도 최초 확인에서 허용된 주문 금액을 넘지 않도록 지정가 상한을 보관한다.
                assert rate is not None
                max_price = tick_within(
                    approved_krw / (rate * base["quantity"]),
                    buy=True,
                    kind=base["instrument_kind"],
                    country=base["country"],
                )
                doc["amount_limit_override"] = {
                    **excess,
                    "approved_krw": approved_krw,
                    "max_price": max(price, max_price),
                }
            inserted = orders.insert_one(doc)
    logger.info(
        "[BROKER-ORDER] stage=submission outcome=started account=%s ticker=%s side=%s record_id=%s",
        base["account_id"],
        base["ticker"],
        side,
        inserted.inserted_id,
    )
    try:
        placed = place_limit_order(base["account_id"], side, base["ticker"], base["quantity"], price, base["venue"])
    except OrderUncertainError as exc:
        logger.warning("[BROKER-ORDER] stage=submission outcome=uncertain record_id=%s", inserted.inserted_id)
        # 주문이 들어갔는지 모른다 — 실패로 단정하지 않고 남겨 둔다(`refresh` 가 대조·정리).
        orders.update_one(
            {"_id": inserted.inserted_id},
            {"$set": {"uncertain": True, "message": str(exc), "updated_at": _now().isoformat()}},
        )
        raise
    except BrokerApiError as exc:
        logger.warning(
            "[BROKER-ORDER] stage=submission outcome=rejected record_id=%s error=%s",
            inserted.inserted_id,
            type(exc).__name__,
        )
        orders.update_one(
            {"_id": inserted.inserted_id},
            {"$set": {"status": "rejected", "message": str(exc), "updated_at": _now().isoformat()}},
        )
        raise
    logger.info("[BROKER-ORDER] stage=submission outcome=accepted record_id=%s", inserted.inserted_id)
    accepted_at = _now().isoformat()
    orders.update_one(
        {"_id": inserted.inserted_id},
        {
            "$set": {
                "status": "pending",
                "order_no": placed["order_no"],
                "message": placed["message"],
                # 증권사 접수가 끝난 시각 — `updated_at` 은 체결 갱신이 덮어써서, 접수 알림이 늦을 때 원인 구간을 가르려고 따로 남긴다.
                "placed_at": accepted_at,
                "updated_at": accepted_at,
            }
        },
    )
    return serialize_order(orders.find_one({"_id": inserted.inserted_id}))


def pair_records(pair_id: str) -> list[dict[str, Any]]:
    """매도 후 재매수 한 짝의 주문 기록 — 매도·매수 순."""
    return sorted(_orders().find({"pair_id": pair_id}), key=lambda record: record["side"] != "sell")


def read_trade_history_orders(account_id: str, start: date, as_of: date) -> list[dict[str, Any]]:
    """회차 체결 이력과 대조할 ``start`` ~ ``as_of`` 의 전략 주문을 읽는다."""
    return list(
        _orders().find(
            {
                "account_id": account_id,
                "created_at": {
                    "$gte": start.isoformat(),
                    "$lt": (as_of + timedelta(days=1)).isoformat(),
                },
                "round": {"$ne": None},
                "order_no": {"$ne": None},
            },
            {
                "created_at": 1,
                "ticker": 1,
                "order_no": 1,
                "round": 1,
                "side": 1,
                "pair_id": 1,
                "filled_quantity": 1,
                "average_fill_price": 1,
                "signal_origin": 1,
                "country": 1,
            },
        )
    )


def _current_order_no(record: dict[str, Any]) -> str:
    """취소 요청을 보낼 주문번호 — 증권사 앱에서 정정했으면 정정으로 새로 생긴 번호다."""
    for row in list_order_states(record["account_id"], _order_date(record)):
        if row["order_no"] == record["order_no"]:
            return row["current_order_no"]
    raise BrokerApiError("증권사 주문내역에서 이 주문번호를 찾지 못했습니다.")


def _check_amount_override_price(record: dict[str, Any], price: int | float) -> None:
    if (override := record.get("amount_limit_override")) and price > override["max_price"]:
        raise BrokerApiError("확인한 한도 초과 금액을 넘는 가격으로는 주문을 정정할 수 없습니다.")


def preview_modify_record(order_id: str) -> dict[str, Any]:
    """대기중·부분체결 주문의 현재 상대 1호가 정정 내용을 미리 계산한다."""
    record = _orders().find_one({"_id": ObjectId(order_id)})
    if record is None:
        raise BrokerApiError("주문 기록을 찾을 수 없습니다.")
    if record["status"] not in ("pending", "partial") or not record.get("order_no"):
        raise BrokerApiError("대기중이거나 부분체결인 주문만 호가를 정정할 수 있습니다.")
    if record.get("pair_id") is not None:
        active_pair = [item for item in pair_records(record["pair_id"]) if item["status"] in ACTIVE_STATUSES]
        if len(active_pair) > 1:
            raise BrokerApiError(
                "매도·재매수 주문이 모두 미체결 상태라 상대 1호가로 정정할 수 없습니다(자전거래 방지)."
            )
    require_order_session({"country": record["country"], "instrument_kind": record["instrument_kind"]}, now=_now())
    quote = fetch_best_quote(record["account_id"], record["ticker"], record["venue"])
    label, target_price = ("매도 1호가", quote["ask"]) if record["side"] == "buy" else ("매수 1호가", quote["bid"])
    if not is_valid_quote(target_price, kind=record["instrument_kind"], country=record["country"]):
        raise BrokerApiError(
            f"{record['ticker']} {label} {format_money(target_price, record['country'])}이 호가 단위와 맞지 않습니다."
        )
    _check_amount_override_price(record, target_price)
    remaining = int(record["quantity"]) - int(record.get("filled_quantity") or 0)
    if remaining <= 0:
        raise BrokerApiError("정정할 미체결 수량이 없습니다.")
    return {
        "order": serialize_order(record),
        "current_price": record["price"],
        "target_price": target_price,
        "quote_label": label,
        "quote_depth": quote["depth"],
        "remaining_quantity": remaining,
    }


def modify_record(order_id: str) -> dict[str, Any]:
    """대기중·부분체결 주문을 현재 상대 1호가로 정정하고 상태를 다시 읽는다."""
    preview = preview_modify_record(order_id)
    record = _orders().find_one({"_id": ObjectId(order_id)})
    if record is None:
        raise BrokerApiError("주문 기록을 찾을 수 없습니다.")
    return _modify_remaining(record, preview["remaining_quantity"], preview["target_price"])


def _modify_remaining(record: dict[str, Any], quantity: int, price: int | float) -> dict[str, Any]:
    """미체결 잔량을 새 지정가로 정정하고 상태를 다시 읽는다."""
    _check_amount_override_price(record, price)
    orders = _orders()
    modified = broker_modify_order(
        record["account_id"], _current_order_no(record), record["ticker"], quantity, price, record["venue"]
    )
    orders.update_one(
        {"_id": record["_id"]},
        {"$set": {"price": price, "message": modified["message"], "updated_at": _now().isoformat()}},
    )
    refresh_account_orders(record["account_id"])
    return serialize_order(orders.find_one({"_id": record["_id"]}))


def auto_follow_orders() -> list[dict[str, Any]]:
    """같은 쪽 1호가를 따라 정정할 대상 — 증권사가 접수한 자동·화면 수동·합성 신호 주문 중 대기·부분체결 건."""
    return list(
        _orders().find(
            {
                "$or": [{"slack.auto": True}, {"signal_origin": SOURCE_MANUAL_ORDER}],
                "$nor": [{"round": None, "mix_action_key": None}],
                "slack": {"$ne": None},
                "status": {"$in": ["pending", "partial"]},
                "order_no": {"$ne": None},
            }
        )
    )


def _follow_limit(strategy: dict[str, Any], record: dict[str, Any]) -> float:
    """따라가기 한계 — 사고팔기 자동·수동은 최초 접수 가격 ± 설정 간격의 20%, 합성은 ±1.0%다."""
    initial = float(record["initial_price"] if record.get("initial_price") is not None else record["price"])
    if record.get("mix_action_key") is not None:
        distance = initial * (MIX_FOLLOW_LIMIT_PCT / 100.0)
    else:
        distance = initial * (float(strategy["config"]["trigger_pct"]) / 100.0) * WITHDRAWAL_GAP_FRACTION
    limit = round(initial + distance if record["side"] == "buy" else initial - distance, 6)
    override = record.get("amount_limit_override")
    return min(limit, override["max_price"]) if override else limit


def follow_record(order_id: Any) -> dict[str, Any] | None:
    """자동·화면 수동·합성 주문의 잔량을 같은 쪽 1호가로 따라 정정하고, 전량 미체결 상태로 한계를 넘으면 취소한다.

    시장 쪽으로 움직일 때만 정정하며(같은 가격 정정은 대기 순서만 잃는다), 부분 체결된 주문은 취소하지 않고
    한계 가격까지만 유지·정정한다.
    """
    orders = _orders()
    record = orders.find_one({"_id": order_id})
    if record is None or record["status"] not in ("pending", "partial"):
        return None
    if record.get("mix_action_key") is not None:
        strategy = {
            "country": record["country"],
            "instrument_kind": record["instrument_kind"],
            "ticker": record["ticker"],
            "label": record["strategy_label"],
        }
    else:
        strategy = _order_strategy(record["account_id"], record["pool"], record["strategy_id"], fresh=False)
    require_order_session(strategy, now=_now())
    buy = record["side"] == "buy"
    quote = fetch_best_quote(record["account_id"], record["ticker"], record["venue"])
    label, price = ("매수 1호가", quote["bid"]) if buy else ("매도 1호가", quote["ask"])
    _require_valid_quote(strategy, label, price)
    limit = _follow_limit(strategy, record)
    bound = tick_within(limit, buy=buy, kind=record["instrument_kind"], country=record["country"])
    exceeded = price > bound if buy else price < bound
    if exceeded and record["status"] == "pending" and int(record.get("filled_quantity") or 0) == 0:
        # 취소 직전 증권사 상태를 다시 읽어 그 사이 부분 체결된 주문은 취소하지 않는다.
        refresh_account_orders(record["account_id"])
        record = orders.find_one({"_id": order_id})
        if record is None or record["status"] not in ("pending", "partial"):
            return None
        if record["status"] == "pending" and int(record.get("filled_quantity") or 0) == 0:
            cancelled = cancel_order(record["account_id"], _current_order_no(record), record["ticker"], record["venue"])
            orders.update_one(
                {"_id": record["_id"]},
                {"$set": {"message": cancelled["message"], "updated_at": _now().isoformat()}},
            )
            refresh_account_orders(record["account_id"])
            updated = orders.find_one({"_id": record["_id"]})
            return None if updated is None else {**serialize_order(updated), "follow_action": "canceled"}
    price = min(price, bound) if buy else max(price, bound)
    if not (price > record["price"] if buy else price < record["price"]):
        return None
    remaining = int(record["quantity"]) - int(record.get("filled_quantity") or 0)
    return {**_modify_remaining(record, remaining, price), "follow_action": "modified"}


def partial_fill_cancel_message(order: dict[str, Any]) -> str | None:
    """일부 체결된 주문이면 취소 불가 안내 문구, 미체결이면 None."""
    filled = int(order.get("filled_quantity") or 0)
    if filled <= 0:
        return None
    quantity = int(order["quantity"])
    pct = (filled / quantity * 100.0) if quantity > 0 else 0.0
    return f"이미 체결된 수량이 {filled:,}주({pct:.1f}%) 있어 취소할 수 없습니다. 호가 정정을 이용하세요."


def cancel_record(order_id: str) -> dict[str, Any]:
    """대기중인 미체결 주문을 취소하고 상태를 다시 읽는다 — 일부 체결된 주문은 막는다."""
    orders = _orders()
    record = orders.find_one({"_id": ObjectId(order_id)})
    if record is None:
        raise BrokerApiError("주문 기록을 찾을 수 없습니다.")
    refresh_account_orders(record["account_id"])
    record = orders.find_one({"_id": ObjectId(order_id)})
    if record is None:
        raise BrokerApiError("주문 기록을 찾을 수 없습니다.")
    if record["status"] not in ("pending", "partial") or not record.get("order_no"):
        raise BrokerApiError("대기중인 주문만 취소할 수 있습니다.")
    if (msg := partial_fill_cancel_message(record)) is not None:
        raise BrokerApiError(msg)
    cancelled = cancel_order(record["account_id"], _current_order_no(record), record["ticker"], record["venue"])
    orders.update_one(
        {"_id": record["_id"]},
        {"$set": {"message": cancelled["message"], "updated_at": _now().isoformat()}},
    )
    refresh_account_orders(record["account_id"])
    return serialize_order(orders.find_one({"_id": record["_id"]}))


def _order_date(record: dict[str, Any]) -> str:
    """증권사 주문내역의 주문일자 — 그 시장의 현지 날짜다."""
    return broker_order_date(record["country"], datetime.fromisoformat(record["created_at"]))


def _broker_status(record: dict[str, Any], broker_status: str) -> str:
    """미국은 실제 주문 상태 조회를 따른다. 국내는 접수 세션·거래소 마감도 확인한다."""
    if record["country"] == "us":
        return broker_status
    country, now = record["country"], _now()
    venue_open = is_order_open(country, record["venue"], record["instrument_kind"], now=now)
    placed = session_trade_date(country, datetime.fromisoformat(record["created_at"]))
    if broker_status in ("pending", "partial") and (placed < session_trade_date(country, now) or not venue_open):
        return "expired"
    return broker_status


def refresh_account_orders(account_id: str) -> None:
    """진행 중인 기록의 상태를 증권사 체결 조회로 갱신한다 — 조회는 주문일자마다 한 번이다."""
    orders = _orders()
    active = list(orders.find({"account_id": account_id, "status": {"$in": list(ACTIVE_STATUSES)}}))
    if not active:
        return
    broker_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for order_day in sorted({_order_date(record) for record in active}):
        for row in list_order_states(account_id, order_day):
            broker_rows[(row["order_date"], row["order_no"])] = row

    now = _now()
    assigned_order_nos: set[str] | None = None
    for record in active:
        update: dict[str, Any] = {}
        if not record.get("order_no"):
            if assigned_order_nos is None:
                assigned_order_nos = {
                    str(r["order_no"])
                    for r in orders.find({"account_id": account_id, "order_no": {"$ne": None}}, {"order_no": 1})
                }
            order_day = _order_date(record)
            matched = next(
                (
                    row
                    for (day_key, ono), row in broker_rows.items()
                    if day_key == order_day
                    and ono not in assigned_order_nos
                    and row["ticker"] == record["ticker"]
                    and row["side"] == record["side"]
                    and int(row["quantity"]) == int(record["quantity"])
                    and abs(float(row["price"]) - float(record["price"])) < 1e-6
                ),
                None,
            )
            if matched is not None:
                assigned_order_nos.add(matched["order_no"])
                update = {
                    "order_no": matched["order_no"],
                    "status": _broker_status(record, matched["status"]),
                    "filled_quantity": matched["filled_quantity"],
                    "average_fill_price": matched["average_fill_price"],
                    "message": "",
                }
            else:
                age = (now - datetime.fromisoformat(record["created_at"])).total_seconds()
                if age > min(_SUBMIT_TIMEOUT_SECONDS, 15):
                    update = {
                        "status": "rejected",
                        "message": "증권사 주문내역에서 접수된 주문이 확인되지 않았습니다.",
                    }
        else:
            row = broker_rows.get((_order_date(record), record["order_no"]))
            if row is None:
                update = {"message": "증권사 주문내역에서 이 주문번호를 찾지 못했습니다."}
            else:
                update = {
                    "status": _broker_status(record, row["status"]),
                    "filled_quantity": row["filled_quantity"],
                    "average_fill_price": row["average_fill_price"],
                    "message": "",
                }
        if update:
            orders.update_one({"_id": record["_id"]}, {"$set": {**update, "updated_at": now.isoformat()}})


def serialize_order(record: dict[str, Any]) -> dict[str, Any]:
    created = datetime.fromisoformat(record["created_at"])
    same_day = created.date() == _now().date()
    return {
        "id": str(record["_id"]),
        "env": record["env"],
        "round": record["round"],
        "at": created.strftime("%H:%M:%S" if same_day else "%m-%d %H:%M"),
        "strategy_label": record["strategy_label"],
        "side": record["side"],
        "ticker": record["ticker"],
        "country": record["country"],
        "quantity": record["quantity"],
        "price": record["price"],
        "filled_quantity": record["filled_quantity"],
        "average_fill_price": record["average_fill_price"],
        # 전송 중에는 대기중으로 보인다 — 결과를 모르는 채 오래 남으면 refresh 가 거부로 정리한다.
        "status": "pending" if record["status"] == "submitting" else record["status"],
        "message": record.get("message") or "",
        # 매도 후 재매수 한 짝이면 그 짝의 id — 단독 주문은 None.
        "pair_id": record.get("pair_id"),
        # 주문을 낸 거래소(국장 KRX·NXT, 미장 거래소 코드) — 슬랙 주문 메시지 제목에 붙는다.
        "venue": record["venue"],
        "uncertain": bool(record.get("uncertain")),
    }


def refreshed_order(account_id: str, order_id: str) -> dict[str, Any]:
    """증권사 체결 조회로 이 계좌의 진행 중 기록을 갱신한 뒤 주문 한 건의 현재 상태를 돌려준다."""
    refresh_account_orders(account_id)
    record = _orders().find_one({"_id": ObjectId(order_id)})
    if record is None:
        raise BrokerApiError("주문 기록을 찾을 수 없습니다.")
    return serialize_order(record)


def refresh_slack_order_accounts() -> dict[str, Exception]:
    """계좌별로 조회 실패를 격리한다. 실패한 계좌는 기존 주문 상태로 다음 조회를 기다린다."""
    from services.meritz_api_service import MeritzTokenExpiredError

    accounts = _orders().distinct("account_id", {"slack": {"$ne": None}, "status": {"$in": list(ACTIVE_STATUSES)}})
    failures: dict[str, Exception] = {}
    for account_id in accounts:
        try:
            refresh_account_orders(account_id)
        except Exception as exc:
            failures[account_id] = exc
            if isinstance(exc, MeritzTokenExpiredError):
                logger.warning(
                    "[BROKER-ORDER] account=%s outcome=deferred reason=token_expired detail=%s", account_id, exc
                )
            else:
                logger.exception("[BROKER-ORDER] account=%s outcome=refresh_failed", account_id)
    return failures


def finished_slack_orders() -> list[dict[str, Any]]:
    """끝났는데 슬랙으로 아직 알리지 않은 슬랙 주문 — 증권사가 접수한 주문(주문번호 있음)만 대상이다.

    접수 전에 거부된 주문은 슬랙 처리부가 그 자리에서 알린다.
    """
    return list(
        _orders().find(
            {
                "slack": {"$ne": None},
                "slack_notified": False,
                "$or": [{"order_no": {"$ne": None}}, {"uncertain": True}],
                "status": {"$in": list(FINISHED_STATUSES)},
            }
        )
    )


def mark_slack_notified(order_id: Any) -> None:
    _orders().update_one({"_id": order_id}, {"$set": {"slack_notified": True}})


def _config():
    db = get_db_connection()
    if db is None:
        raise RuntimeError("MongoDB 연결에 실패했습니다.")
    return db[_CONFIG_COLLECTION]


#: 신호 스레드의 주문 메시지 상태 — 처리 중 · 접수됨(체결 대기) · 완료(체결 또는 이미 처리된 회차) · 실패(체결 없이 끝남) · 아직 손대지 않음.
MESSAGE_PENDING = "pending"
MESSAGE_PLACED = "placed"
MESSAGE_DONE = "done"
MESSAGE_PARTIAL = "partial"
MESSAGE_FAILED = "failed"
MESSAGE_OPEN = "open"


def register_signal_thread(channel: str, thread_ts: str, messages: list[dict[str, Any]]) -> None:
    """새 신호 메시지 스레드와 그 안의 주문 메시지(`{"ts", "request"}`)를 기록한다 — 반응·마감 정리가 이 기록을 쓴다.

    끝나지 않은 채 남은 기록은 슬랙 메시지 기록과 같은 보존 기간이 지나면 지운다(그 뒤로는 스레드를 찾을 수 없다).
    """
    today = _now().date()
    oldest = (today - timedelta(days=SIGNAL_RETENTION_DAYS)).isoformat()
    config = _config()
    config.update_one(
        {"_id": _SETTINGS_KEY},
        {"$pull": {"signal_threads": {"date": {"$lt": oldest}, "manual": {"$ne": True}}}},
        upsert=True,
    )
    from utils.strategy_trade_threads import signal_is_manual

    thread = {
        "channel": channel,
        "thread_ts": thread_ts,
        "messages": messages,
        "settled": [],
        "reaction": None,
        "date": today.isoformat(),
        "manual": signal_is_manual(thread_ts),
    }
    config.update_one({"_id": _SETTINGS_KEY}, {"$push": {"signal_threads": thread}}, upsert=True)


def signal_threads() -> list[dict[str, Any]]:
    doc = _config().find_one({"_id": _SETTINGS_KEY}, {"signal_threads": 1}) or {}
    return list(doc.get("signal_threads") or [])


def find_signal_thread(thread_ts: str) -> dict[str, Any] | None:
    return next((thread for thread in signal_threads() if thread["thread_ts"] == thread_ts), None)


def settle_signal_message(thread_ts: str, message_ts: str, outcome: str) -> None:
    """주문 없이 끝난 주문 메시지의 결과를 남긴다 — 이미 처리된 회차(완료) 또는 주문 불가·장 마감(실패)."""
    if outcome not in (MESSAGE_DONE, MESSAGE_FAILED):
        raise ValueError(f"알 수 없는 주문 메시지 결과입니다: {outcome}")
    _config().update_one(
        {"_id": _SETTINGS_KEY, "signal_threads.thread_ts": thread_ts},
        {"$push": {"signal_threads.$.settled": {"ts": message_ts, "outcome": outcome}}},
    )


def set_signal_thread_reaction(thread_ts: str, reaction: str | None) -> None:
    _config().update_one(
        {"_id": _SETTINGS_KEY, "signal_threads.thread_ts": thread_ts},
        {"$set": {"signal_threads.$.reaction": reaction}},
    )


def forget_signal_thread(thread_ts: str) -> None:
    """끝난 스레드는 더 추적할 일이 없어 목록에서 지운다."""
    _config().update_one({"_id": _SETTINGS_KEY}, {"$pull": {"signal_threads": {"thread_ts": thread_ts}}})


def _orders_outcome(orders: list[dict[str, Any]]) -> str:
    """한 주문 메시지의 마지막 주문(매도 후 재매수는 마지막 짝)의 결과 — 다시 주문하기로 낸 주문이 앞 주문을 대신한다."""
    latest = max(orders, key=lambda order: order["created_at"])
    pair_id = latest.get("pair_id")
    group = [order for order in orders if pair_id is not None and order.get("pair_id") == pair_id] or [latest]
    if any(order["status"] in ACTIVE_STATUSES for order in group):
        return (
            MESSAGE_PLACED
            if any(order.get("order_no") for order in group if order["status"] in ACTIVE_STATUSES)
            else MESSAGE_PENDING
        )
    if pair_id is not None:
        if {o["side"] for o in group if o["status"] == "filled"} == {"buy", "sell"}:
            return MESSAGE_DONE
        return MESSAGE_PARTIAL if any(int(o.get("filled_quantity") or 0) > 0 for o in group) else MESSAGE_FAILED
    if latest["status"] == "filled":
        return MESSAGE_DONE
    return MESSAGE_PARTIAL if int(latest.get("filled_quantity") or 0) > 0 else MESSAGE_FAILED


def signal_message_states(thread: dict[str, Any]) -> dict[str, str]:
    """스레드의 주문 메시지별 상태 — 주문이 있으면 주문 결과, 없으면 남긴 결과(`settled`), 둘 다 없으면 손대지 않음."""
    by_message: dict[str, list[dict[str, Any]]] = {}
    for order in _orders().find(
        {"slack.channel": thread["channel"], "slack.thread_ts": thread["thread_ts"]},
        {
            "slack.message_ts": 1,
            "status": 1,
            "side": 1,
            "pair_id": 1,
            "order_no": 1,
            "filled_quantity": 1,
            "created_at": 1,
        },
    ):
        by_message.setdefault(order["slack"]["message_ts"], []).append(order)
    settled = {item["ts"]: item["outcome"] for item in thread["settled"]}
    states = {}
    for message in thread["messages"]:
        ts = message["ts"]
        if ts in by_message:
            states[ts] = _orders_outcome(by_message[ts])
        else:
            states[ts] = settled.get(ts, MESSAGE_OPEN)
    return states


def reorderable_signal_messages(thread: dict[str, Any]) -> set[str]:
    """다시 주문하기 버튼이 남은 주문 메시지 — 마지막 주문이 하나도 체결되지 않고 취소된 단건 주문(`_finish` 와 같은 조건)."""
    latest: dict[str, dict[str, Any]] = {}
    for order in _orders().find(
        {"slack.channel": thread["channel"], "slack.thread_ts": thread["thread_ts"]},
        {"slack.message_ts": 1, "status": 1, "filled_quantity": 1, "pair_id": 1, "created_at": 1},
    ):
        ts = order["slack"]["message_ts"]
        if ts not in latest or order["created_at"] > latest[ts]["created_at"]:
            latest[ts] = order
    return {
        ts
        for ts, order in latest.items()
        if order.get("pair_id") is None and order["status"] == "canceled" and order["filled_quantity"] == 0
    }


def signal_thread_state(states: dict[str, str]) -> str | None:
    """신호 메시지 반응 하나 — 처리 중(⏳) · 접수됨(🎯) · 완료(✅) · 일부체결(🌗) · 실패(❌) · 없음(None) 중 하나만 정한다.

    처리 중인 주문이 있거나 일부만 끝났으면 처리 중, 접수돼 체결 대기 중이면 접수됨, 전부 완료면 완료,
    일부 체결이 섞여 끝났으면 일부체결, 손댄 것 없이 열려 있으면 없음, 열린 것 없이 끝났는데 완료가 아닌 메시지가 있으면 실패다.
    """
    values = set(states.values())
    if MESSAGE_PENDING in values:
        return MESSAGE_PENDING
    if MESSAGE_PLACED in values:
        return MESSAGE_PLACED
    if values == {MESSAGE_DONE}:
        return MESSAGE_DONE
    if MESSAGE_OPEN in values:
        return MESSAGE_PENDING if values - {MESSAGE_OPEN} else None
    if MESSAGE_PARTIAL in values:
        return MESSAGE_PARTIAL
    return MESSAGE_FAILED


def round_done(strategy: dict[str, Any], request: dict[str, Any]) -> bool:
    """주문 메시지가 노린 회차가 이미 처리됐는지 — 매수 N호는 보유 회차가 N 이상, 매도 N호는 N 미만.

    매도 후 재매수는 보유 회차 수로 끝났는지 알 수 없어 그 메시지의 주문 결과로만 판정한다(여기서는 처리되지 않은 것이다).
    """
    if request.get("rebuy"):
        return False
    held = int(strategy["status"]["held_count"])
    round_no = request["round"]
    if round_no is None:
        return request["side"] == "sell" and held == 0
    return held < round_no if request["side"] == "sell" else held >= round_no


def close_warning_slack_orders() -> list[dict[str, Any]]:
    """그 거래소 마감이 가까운데 아직 끝나지 않은 슬랙 주문 — 마감 경고를 아직 보내지 않은 것만(증권사가 접수한 주문만)."""
    now = _now()
    candidates = _orders().find(
        {
            "slack": {"$ne": None},
            "slack_close_warned": {"$ne": True},
            "order_no": {"$ne": None},
            "status": {"$in": list(ACTIVE_STATUSES)},
        }
    )
    return [
        record
        for record in candidates
        if closing_windows(record["country"], record["instrument_kind"], record["venue"], now=now) is not None
    ]


def close_warning_text(record: dict[str, Any]) -> str:
    """마감 경고 문구용 마감 시각과 거래소 — `15:30 KRX` · `20:00 ET`."""
    return close_text(record["country"], record["venue"], now=_now())


def mark_slack_close_warned(order_id: Any) -> None:
    _orders().update_one({"_id": order_id}, {"$set": {"slack_close_warned": True}})


def list_orders(account_id: str) -> list[dict[str, Any]]:
    """증권사 상태를 반영한 주문 기록 — 오늘 낸 주문과 아직 끝나지 않은 주문, 최신순."""
    account_env(account_id)
    refresh_account_orders(account_id)
    today = _now().strftime("%Y-%m-%d")
    cursor = (
        _orders()
        .find(
            {
                "account_id": account_id,
                "$or": [{"created_at": {"$gte": today}}, {"status": {"$in": list(ACTIVE_STATUSES)}}],
            }
        )
        .sort("created_at", -1)
    )
    return [serialize_order(record) for record in cursor]


def broker_orders_today(account_id: str) -> list[dict[str, Any]]:
    """증권사에 오늘 들어간 주문 전체 — 우리 기록과 대조하는 용도(우리가 안 보낸 주문도 보인다)."""
    return list_day_orders(account_id, _now().strftime("%Y%m%d"))


def _fill_source(record: dict[str, Any]) -> str:
    """우리 주문 기록의 체결 출처(`strategy_trade_ledger.SOURCE_*`) — 회차 없는 주문은 API 주문 모달, 자동 주문 표시가 있으면 자동."""
    if record["round"] is None:
        return SOURCE_API
    if (record.get("slack") or {}).get("auto") is True:
        return SOURCE_AUTO
    return record.get("signal_origin", SOURCE_CONFIRMED)


#: 원장이 우리 주문 기록에서 쓰는 필드 — 체결 출처(`_fill_source`)와 낸 시각(`created_at`).
_ORIGIN_FIELDS = {"round": 1, "created_at": 1, "signal_origin": 1, "slack.auto": 1}


def our_order_records(account_id: str, today_rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """우리가 증권사에 낸 주문의 (날짜 YYYYMMDD, 주문번호) → 기록(출처·낸 시각) — 회차 원장이 체결 출처와 주문 시각을 가릴 때 쓴다.

    증권사가 주문을 받은 뒤 우리 기록에 주문번호가 적히기 전(`submitting`)에 원장이 계산되면 우리 주문이 수동으로 잡힌다 —
    그 틈에는 오늘 증권사 주문(``today_rows``) 중 종목·구분·수량·가격이 같은 것을 그 기록의 주문으로 본다.
    """
    records = _orders().find(
        {"account_id": account_id, "order_no": {"$ne": None}},
        {"order_no": 1, "country": 1, **_ORIGIN_FIELDS},
    )
    ours = {(_order_date(record), str(int(record["order_no"]))): record for record in records}
    today = _now()
    today_key = broker_order_date(account_country(account_id), today)
    submitting = _orders().find(
        {
            "account_id": account_id,
            "order_no": None,
            "status": "submitting",
            "created_at": {"$gte": f"{today:%Y-%m-%d}"},
        },
        {"ticker": 1, "side": 1, "quantity": 1, "price": 1, **_ORIGIN_FIELDS},
    )
    for record in submitting:
        match = next(
            (
                row
                for row in today_rows
                if (today_key, row["order_no"]) not in ours
                and row["ticker"] == record["ticker"]
                and is_buy(row) == (record["side"] == "buy")
                and row["quantity"] == record["quantity"]
                and row["price"] == record["price"]
            ),
            None,
        )
        if match is not None:
            ours[(today_key, match["order_no"])] = record
    return ours
