"""합성 오늘의 액션을 기존 Slack 주문 흐름에 연결한다."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from services.broker_api_service import BrokerApiError, OrderUncertainError, fetch_broker_balance
from services.broker_trade_service import account_country, account_env, list_order_states, resolve_us_exchange
from utils.db_manager import get_db_connection
from utils.settings_loader import get_account_settings, get_slack_channel
from utils.strategy_mix_notify import format_action_message
from utils.strategy_mix_positions import mix_positions
from utils.strategy_trade_ledger import SOURCE_MANUAL_ORDER
from utils.strategy_trade_market import broker_order_date
from utils.strategy_trade_orders import (
    ACTIVE_STATUSES,
    RoundNotOrderableError,
    _now,
    _orders,
    _require_order_allowed,
    order_precheck,
    register_signal_thread,
    require_order_session,
    resolve_order_quote,
    submit_order_record,
)
from utils.strategy_trade_signal_lock import signal_lock
from utils.strategy_trade_threads import can_withdraw_signal, record_signal_thread, send_thread_message, withdraw_signal
from utils.ticker_resolver import resolve_ticker_meta

COLLECTION = "strategy_mix_order_signals"


class MixOrderChangedError(BrokerApiError):
    """Slack에서 확인한 주문 조건이 바뀌어 다시 확인해야 한다."""


def _signals():
    db = get_db_connection()
    if db is None:
        raise RuntimeError("MongoDB 연결에 실패했습니다.")
    return db[COLLECTION]


def _signal_id(account_id: str, ticker: str) -> dict[str, str]:
    return {"account_id": account_id, "ticker": ticker}


def _current_action(account_id: str, action_key: str) -> tuple[dict, dict, dict]:
    """화면의 오늘·내일 액션 중 ``action_key`` 지시 — 내일의 액션도 미리 발송할 수 있다."""
    positions = mix_positions(account_id)
    if positions["account_id"] != account_id:
        raise BrokerApiError("선택한 합성 계좌를 확인할 수 없습니다.")
    for group in positions["actions"]["groups"]:
        for item in group["items"]:
            if item["key"] == action_key and item["quantity"] > 0:
                return positions, group, item
    raise RoundNotOrderableError("이 종목은 더 이상 합성 액션의 주문 대상이 아닙니다.", done=False)


def can_order_account(account_id: str) -> bool:
    """메리츠·나무 API 가 연동된 운영 계좌인지 — 화면의 매수·매도 슬랙 발송 버튼 노출 여부."""
    try:
        return account_env(account_id) == "live"
    except BrokerApiError:
        return False


def _require_live_account(account_id: str) -> str:
    env = account_env(account_id)
    if env != "live":
        raise BrokerApiError("합성 주문은 운영 계좌에서만 사용할 수 있습니다.")
    _require_order_allowed(account_id, env, 0, 0, 1)
    return env


def _require_no_open_order(account_id: str, ticker: str, country: str) -> None:
    if _orders().find_one({"account_id": account_id, "ticker": ticker, "status": {"$in": list(ACTIVE_STATUSES)}}):
        raise BrokerApiError("이 종목에 이미 진행 중이거나 접수 확인이 필요한 API 주문이 있습니다.")
    broker_orders = list_order_states(account_id, broker_order_date(country, _now()))
    if any(row["ticker"] == ticker and row["status"] in ACTIVE_STATUSES for row in broker_orders):
        raise BrokerApiError("이 종목에 증권사 미체결 주문이 있습니다.")


def _checked_balance(positions: dict, ticker: str) -> dict:
    balance = fetch_broker_balance(positions["account_id"])
    broker_quantity = sum(row["quantity"] for row in balance["holdings"] if row["ticker"] == ticker)
    account_holding = positions["account"]["holdings"].get(ticker)
    if broker_quantity != (account_holding["quantity"] if account_holding else 0):
        raise BrokerApiError("증권사 보유와 합성 보유가 다릅니다. 잔고 동기화 뒤 다시 확인하세요.")
    return balance


def _account_held_quantity(account: dict[str, Any], ticker: str) -> float:
    holding = account.get("holdings", {}).get(ticker)
    return float(holding["quantity"]) if holding else 0.0


def _parse_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, str) and value:
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return None


def _used_order(record: dict) -> dict | None:
    if not record.get("thread_ts"):
        return None
    # 체결분이 있거나 당일 주문이 끝났다면 기존 버튼으로 다시 주문하지 않는다.
    return _orders().find_one(
        {
            "slack.thread_ts": record["thread_ts"],
            "$or": [{"filled_quantity": {"$gt": 0}}, {"status": {"$in": ["filled", "expired"]}}],
            "status": {"$nin": list(ACTIVE_STATUSES)},
        }
    )


def _used_signal(record: dict) -> bool:
    return _used_order(record) is not None


def _is_fill_pending_sync(record: dict, finished: dict, account: dict[str, Any], ticker: str) -> bool:
    """주문이 체결로 끝났지만 계좌 잔고(`portfolio_master`)에 아직 반영되지 않았는지 확인한다."""
    if int(finished.get("filled_quantity") or 0) <= 0:
        return False
    if "held_quantity" in record:
        return _account_held_quantity(account, ticker) == float(record["held_quantity"])
    # held_quantity 기록 이전 신호는 마지막 잔고 갱신 시각과 주문 완료 시각을 비교한다.
    order_dt = _parse_utc(finished.get("updated_at") or finished.get("created_at"))
    account_dt = _parse_utc(account.get("updated_at"))
    return order_dt is not None and (account_dt is None or account_dt < order_dt)


def close_mix_signal(request: dict, thread_ts: str) -> None:
    _signals().update_one(
        {"_id": _signal_id(request["account_id"], request["ticker"]), "thread_ts": thread_ts},
        {"$set": {"state": "closed"}},
    )


def clear_mix_signal_thread(account_id: str, ticker: str, thread_ts: str) -> None:
    """따라가기 한계 초과 등으로 회수된 합성 스레드의 발송 기록을 지워 새 주문을 허용한다."""
    _signals().delete_one({"_id": _signal_id(account_id, ticker), "thread_ts": thread_ts})


def _current_signal(request: dict, thread_ts: str) -> None:
    record = _signals().find_one({"_id": _signal_id(request["account_id"], request["ticker"])})
    if (
        not record
        or record.get("thread_ts") != thread_ts
        or record["action_key"] != request["mix_action_key"]
        or record["side"] != request["side"]
        or record["state"] != "sent"
        or _used_signal(record)
    ):
        raise RoundNotOrderableError("이미 종료되었거나 다른 신호로 대체된 주문입니다.", done=False)


def _signal_status(record: dict) -> dict[str, str | None]:
    thread_ts = record.get("thread_ts")
    return {
        "state": record["state"],
        "withdraw_key": thread_ts
        if record["state"] == "sent" and thread_ts and can_withdraw_signal(thread_ts, allow_unregistered=True)
        else None,
    }


def withdraw_mix_order_signal(account_id: str, ticker: str, thread_ts: str) -> None:
    """같은 종목의 새 발송과 경합해도 확인창이 가리키는 메시지만 회수한다."""
    with signal_lock(account_id, ticker):
        _withdraw_mix_order_signal(account_id, ticker, thread_ts)


def _withdraw_mix_order_signal(account_id: str, ticker: str, thread_ts: str) -> None:
    collection = _signals()
    query = {"_id": _signal_id(account_id, ticker), "thread_ts": thread_ts, "state": "sent"}
    record = collection.find_one(query)
    if record is None:
        raise BrokerApiError("이미 회수됐거나 다른 신호로 바뀌었습니다.")
    name = record.get("name")
    if not name:
        # 기존 발송본은 스레드의 주문 등록에서 종목명을 읽는다.
        from utils.strategy_trade_orders import find_signal_thread

        thread = find_signal_thread(thread_ts)
        name = next((item["request"]["label"] for item in thread["messages"]), ticker) if thread else ticker
    entry = {
        "strategy_id": "mix",
        "account_id": account_id,
        "ticker": ticker,
        "name": name,
        "round": None,
        "action": record["side"],
        "origin": "manual",
    }
    if not withdraw_signal(thread_ts, "manual", None, entry=entry):
        raise BrokerApiError("이 신호로 낸 주문이 있거나 이미 사용되어 회수할 수 없습니다.")
    collection.delete_one(query)


def mix_order_signals(account_id: str, groups: list[dict], account: dict[str, Any]) -> dict[str, dict[str, str | None]]:
    """화면(오늘·내일 액션)에 남아 있는 신호의 발송·체결 동기화 상태를 조회한다."""
    actions = {item["key"]: (item["side"], item["ticker"]) for group in groups for item in group["items"]}
    if not actions:
        return {}
    result = {}
    for record in _signals().find({"account_id": account_id, "action_key": {"$in": list(actions)}}):
        key = record["action_key"]
        side, ticker = actions[key]
        if record["side"] != side or record["state"] == "closed":
            continue
        finished = _used_order(record)
        if finished is None:
            result[key] = _signal_status(record)
        elif _is_fill_pending_sync(record, finished, account, ticker):
            result[key] = {"state": "filled_pending_sync", "withdraw_key": None}
    return result


def _mix_order_instrument(account_id: str, ticker: str, country: str) -> dict:
    meta = resolve_ticker_meta(f"{country.upper()}:{ticker}")
    instrument = {
        "account_id": account_id,
        "ticker": ticker,
        "country": country,
        "label": meta["name"],
        "instrument_kind": "etf" if meta["is_etf"] else "stock",
    }
    require_order_session(instrument, now=_now())
    return instrument


def send_mix_order_signal(account_id: str, action_key: str, side: str, quantity: int) -> dict:
    """웹에서 다시 확인한 합성 액션(오늘·내일) 한 건을 Slack 주문 스레드로 보낸다."""
    _, _, item = _current_action(account_id, action_key)
    with signal_lock(account_id, item["ticker"]):
        return _send_mix_order_signal(account_id, action_key, side, quantity)


def _send_mix_order_signal(account_id: str, action_key: str, side: str, quantity: int) -> dict:
    from utils.slack_mock_orders import _submit_order, send_order_request

    positions, group, item = _current_action(account_id, action_key)
    if item["side"] != side or item["quantity"] != quantity:
        raise BrokerApiError("합성 액션이 바뀌었습니다. 새로 불러온 뒤 확인하세요.")
    env = _require_live_account(account_id)
    ticker, country = item["ticker"], positions["country"]
    _mix_order_instrument(account_id, ticker, country)
    key = _signal_id(account_id, ticker)
    collection = _signals()
    current = collection.find_one({"_id": key})
    if (
        current
        and current["action_key"] == action_key
        and current["side"] == side
        and current["state"] != "closed"
        and not _used_signal(current)
    ):
        if current["state"] == "sent":
            return {"already_sent": True, "signal": _signal_status(current)}
        raise BrokerApiError("이 신호의 발송 결과를 확인해야 합니다. Slack을 확인하세요.")
    request = {
        "env": env,
        "round": None,
        "account_id": account_id,
        "pool": "mix",
        "strategy_id": "mix",
        "side": side,
        "label": next(row["name"] for row in positions["holdings"] if row["ticker"] == ticker),
        "ticker": ticker,
        "quantity": quantity,
        "rebuy": False,
        "mix_action_key": action_key,
    }
    # Slack 스레드를 열기 전에 거래 시간·미체결·잔고·1호가·예수금·한도를 먼저 검증한다.
    precheck_order = _prepare_mix_order(request, positions=positions, item=item)
    account_name = get_account_settings(account_id).get("name") or account_id
    collection.replace_one(
        {"_id": key},
        {
            "_id": key,
            "account_id": account_id,
            "action_key": action_key,
            "side": side,
            "state": "sending",
            "name": request["label"],
            "held_quantity": _account_held_quantity(positions["account"], ticker),
        },
        upsert=True,
    )
    thread_ts = send_thread_message(format_action_message(account_name, [{**group, "items": [item]}]))
    if not thread_ts:
        raise BrokerApiError("Slack 발송 결과를 확인할 수 없습니다. Slack을 확인하세요.")
    collection.update_one({"_id": key}, {"$set": {"thread_ts": thread_ts}})
    record_signal_thread(
        thread_ts,
        [
            {
                "strategy_id": "mix",
                "account_id": account_id,
                "ticker": ticker,
                "name": request["label"],
                "round": None,
                "action": side,
                "origin": "manual",
            }
        ],
    )
    channel = get_slack_channel()
    message = send_order_request(request, thread_ts)
    register_signal_thread(channel, thread_ts, [message])
    confirmation_id = f"web-{uuid4().hex}"
    collection.update_one(
        {"_id": key},
        {"$set": {"state": "sent", "confirmation_id": confirmation_id}},
    )
    placed = _submit_order(
        {
            "request": message["request"],
            "channel": channel,
            "message_ts": message["ts"],
            "thread_ts": thread_ts,
            "kind": "order",
            "confirmed": mix_order_terms(precheck_order),
            "confirmation_id": confirmation_id,
            "reraise": True,
        }
    )
    signal_status = (
        {"state": "filled_pending_sync", "withdraw_key": None}
        if placed and placed.get("status") == "filled"
        else _signal_status({"state": "sent", "thread_ts": thread_ts})
    )
    return {
        "already_sent": False,
        "signal": signal_status,
        "order": placed,
    }


def _prepare_mix_order(
    request: dict[str, Any],
    *,
    positions: dict[str, Any] | None = None,
    item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """합성의 최신 지시와 증권사 잔고·호가로 주문 예정 내역(종목·수량·1호가)을 계산하고 사전 검증한다."""
    account_id, side, ticker = request["account_id"], request["side"], request["ticker"]
    country = account_country(account_id)
    instrument = _mix_order_instrument(account_id, ticker, country)
    if positions is None or item is None:
        positions, _, item = _current_action(account_id, request["mix_action_key"])
    if item["side"] != side or item["ticker"] != ticker:
        raise RoundNotOrderableError("합성 액션 방향이 달라졌습니다.", done=False)
    env = _require_live_account(account_id)

    def _quote_step() -> tuple[str, str, int | float, dict | None]:
        inst = {
            **instrument,
            "exchange": resolve_us_exchange(account_id, ticker) if country == "us" else None,
        }
        return resolve_order_quote(inst, side)

    # 미체결·잔고·호가 조회는 서로 독립적이므로 병렬로 호출해 대기 시간을 줄인다.
    with ThreadPoolExecutor(max_workers=3) as executor:
        open_order_fut = executor.submit(_require_no_open_order, account_id, ticker, country)
        balance_fut = executor.submit(_checked_balance, positions, ticker)
        quote_fut = executor.submit(_quote_step)
        open_order_fut.result()
        balance = balance_fut.result()
        venue, quote_label, price, depth = quote_fut.result()
    quantity = item["quantity"]
    amount = price * quantity
    if side == "buy" and amount > balance["cash"]:
        raise BrokerApiError("증권사 조회 예수금으로 이 매수 수량을 주문할 수 없습니다.")
    sign = 1 if side == "buy" else -1
    _require_order_allowed(account_id, env, sign * amount, sign, 1)
    return {
        "env": env,
        "account_id": account_id,
        "pool": "mix",
        "strategy_id": "mix",
        "round": None,
        "mix_action_key": request["mix_action_key"],
        "ticker": ticker,
        "instrument_kind": instrument["instrument_kind"],
        "strategy_label": instrument["label"],
        "country": country,
        "quantity": quantity,
        "price": price,
        "venue": venue,
        "quote_label": quote_label,
        "quote_depth": depth,
        "signal_price": None,
    }


def resolve_mix_order(request: dict[str, Any], thread_ts: str) -> dict:
    """합성의 최신 지시와 증권사 잔고·호가로 확인창에 표시할 주문을 계산한다."""
    _current_signal(request, thread_ts)
    return _prepare_mix_order(request)


def save_mix_confirmation(request: dict, thread_ts: str, confirmation_id: str) -> None:
    """마지막으로 열린 확인창 한 건을 기록한다."""
    _signals().update_one(
        {"_id": _signal_id(request["account_id"], request["ticker"]), "thread_ts": thread_ts, "state": "sent"},
        {"$set": {"confirmation_id": confirmation_id}},
    )


def mix_submission_open(request: dict, thread_ts: str, confirmation_id: str) -> bool:
    """소비한 확인창 제출은 기존 주문 메시지 상태를 건드리기 전에 거른다."""
    record = _signals().find_one(
        {
            "_id": _signal_id(request["account_id"], request["ticker"]),
            "thread_ts": thread_ts,
            "state": "sent",
            "confirmation_id": confirmation_id,
        }
    )
    return bool(
        record
        and not _used_signal(record)
        and not _orders().find_one(
            {
                "slack.thread_ts": thread_ts,
                "status": {"$in": list(ACTIVE_STATUSES)},
            }
        )
    )


_MAX_PRICE_DRIFT_PCT = 0.5


def mix_order_terms(order: dict) -> dict:
    return {key: order[key] for key in ("quantity", "price", "venue")}


def _terms_within_tolerance(confirmed: dict, current: dict) -> bool:
    if confirmed.get("venue") != current.get("venue") or confirmed.get("quantity") != current.get("quantity"):
        return False
    base = float(confirmed.get("price") or 0)
    if base <= 0:
        return False
    drift_pct = abs(float(current["price"]) - base) / base * 100.0
    return drift_pct <= _MAX_PRICE_DRIFT_PCT


def place_mix_order(request: dict, slack: dict, confirmed: dict, confirmation_id: str) -> dict:
    with order_precheck(request["account_id"], request["strategy_id"], request["side"]):
        order = resolve_mix_order(request, slack["thread_ts"])
    if not _terms_within_tolerance(confirmed, mix_order_terms(order)):
        raise MixOrderChangedError("수량 또는 호가가 바뀌었습니다. 주문 버튼을 다시 눌러 확인하세요.")
    claimed = _signals().update_one(
        {
            "_id": _signal_id(request["account_id"], request["ticker"]),
            "thread_ts": slack["thread_ts"],
            "state": "sent",
            "confirmation_id": confirmation_id,
        },
        {"$unset": {"confirmation_id": ""}},
    )
    if not claimed.matched_count:
        raise MixOrderChangedError("이미 사용했거나 이전에 연 확인창입니다. 주문 버튼을 다시 눌러 확인하세요.")
    base = {key: value for key, value in order.items() if key not in ("price", "signal_price", "quote_label")}
    try:
        placed = submit_order_record(
            {**base, "signal_origin": SOURCE_MANUAL_ORDER, "slack": slack}, request["side"], order["price"]
        )
    except BrokerApiError:
        raise
    except Exception as exc:
        raise OrderUncertainError("합성 주문의 접수 여부를 확인하지 못했습니다.") from exc
    return {**placed, "signal_price": order["signal_price"]}


def get_mix_signal_action_state(account_id: str, ticker: str, action_key: str) -> dict[str, Any]:
    """웹 통합 모달용 합성 슬랙 신호의 현재 상태(주문 전·미체결·처리 완료)를 조회한다."""
    from utils.slack_mock_orders import describe_slack_thread_action

    record = _signals().find_one({"_id": _signal_id(account_id, ticker)})
    if not record or record.get("action_key") != action_key:
        return {
            "phase": "completed",
            "status_label": "회수됨",
            "reason": "이미 회수되었거나 종료된 신호입니다.",
            "withdraw_key": None,
        }
    if record["state"] != "sent":
        label = "종료됨" if record["state"] == "closed" else "발송 확인 중"
        reason = "이미 종료된 신호입니다." if record["state"] == "closed" else "슬랙 발송 결과를 확인해야 합니다."
        return {"phase": "completed", "status_label": label, "reason": reason, "withdraw_key": None}
    thread_ts = record.get("thread_ts")
    if not thread_ts:
        return {
            "phase": "completed",
            "status_label": "신호 정보 없음",
            "reason": "슬랙 스레드 정보를 찾을 수 없습니다.",
            "withdraw_key": None,
        }
    state, request, order = describe_slack_thread_action(
        account_id, thread_ts, ticker=ticker, allow_unregistered_withdraw=True
    )
    if state["phase"] == "ready_to_order" and order is not None and request is not None:
        confirmation_id = f"web-{uuid4().hex}"
        save_mix_confirmation(request, thread_ts, confirmation_id)
        state["confirmation_id"] = confirmation_id
        state["confirmed"] = mix_order_terms(order)
    return state


def execute_mix_web_order(
    account_id: str,
    ticker: str,
    action_key: str,
    thread_ts: str,
    confirmation_id: str,
    confirmed: dict[str, Any],
) -> dict[str, Any]:
    """웹 통합 모달에서 합성 주문을 실행하고 슬랙 메시지도 함께 갱신한다."""
    from utils.slack_mock_orders import execute_slack_thread_action

    def _check(thread: dict[str, Any], message: dict[str, Any]) -> None:
        record = _signals().find_one({"_id": _signal_id(account_id, ticker), "thread_ts": thread_ts, "state": "sent"})
        if not record or record.get("action_key") != action_key:
            raise BrokerApiError("이미 회수되었거나 다른 신호로 변경되었습니다. 상태를 새로고침하세요.")
        if not mix_submission_open(message["request"], thread_ts, confirmation_id):
            raise BrokerApiError(
                "이미 슬랙 등에서 주문이 진행되었거나 확인창이 만료되었습니다. 새로고침 후 다시 확인하세요."
            )

    execute_slack_thread_action(
        "order",
        account_id,
        thread_ts,
        ticker=ticker,
        confirmed=confirmed,
        confirmation_id=confirmation_id,
        before_order=_check,
    )
    return get_mix_signal_action_state(account_id, ticker, action_key)


def execute_mix_web_modify(account_id: str, ticker: str, action_key: str, order_id: str) -> dict[str, Any]:
    """웹 통합 모달에서 미체결 주문 호가를 정정하고 슬랙 메시지도 함께 갱신한다."""
    from utils.slack_mock_orders import execute_slack_thread_action

    execute_slack_thread_action("modify", account_id, "", order_id=order_id, ticker=ticker)
    return get_mix_signal_action_state(account_id, ticker, action_key)


def execute_mix_web_cancel(account_id: str, ticker: str, action_key: str, order_id: str) -> dict[str, Any]:
    """웹 통합 모달에서 미체결 주문을 취소하고 슬랙 메시지도 함께 갱신한다."""
    from utils.slack_mock_orders import execute_slack_thread_action

    execute_slack_thread_action("cancel", account_id, "", order_id=order_id, ticker=ticker)
    return get_mix_signal_action_state(account_id, ticker, action_key)
