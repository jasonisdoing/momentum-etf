"""전략 사고팔기 설정과 증권사 체결 원장을 연결해 운용 현황을 만든다."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from config import METRIC_WINDOW_MONTHS
from core.strategy.trade import rules as ladder
from services.broker_trade_service import resolve_us_exchange
from utils.logger import get_app_logger
from utils.portfolio_io import return_pct_from_avg_price
from utils.strategy_trade_config import (
    DEFAULT_ROUND_SIZE,
    EDITABLE_CONFIG_KEYS,
    JUDGE_WINDOWS,
    PCT_MAX,
    PCT_MIN,
    ROUNDS_MAX,
    ROUNDS_MIN,
    TRADE_COUNTRIES,
    TRADE_CURRENCIES,
    TRADE_MODE_DISABLED,
    TRADE_MODE_OPTIONS,
    round_amount_manwon,
    round_buy_quantity,
    trade_allowed_sides,
    trade_mode_label,
    validate_strategy_trade_config,
)
from utils.strategy_trade_ledger import (
    LOOKBACK_DAYS,
    REALIZED_RECORDED_SINCE,
    SIGNAL_SOURCES,
    Ledger,
    LedgerError,
    Trade,
    TradeLayout,
    forget_ledgers,
    history_start,
    read_cached_trade_days,
    read_ledgers,
    recent_trades,
    refresh_ledgers,
    trade_layout,
)
from utils.strategy_trade_market import krw_rate, session_trade_date
from utils.strategy_trade_signal_lock import settings_signal_lock, signal_lock

KST = ZoneInfo("Asia/Seoul")
_CONFIG_COLLECTION = "system_config"
_SETTINGS_KEY = "strategy_trade_settings"

logger = get_app_logger()


def _settings_collection():
    from utils.db_manager import get_db_connection

    db = get_db_connection()
    if db is None:
        raise RuntimeError("DB 연결에 실패해 전략 사고팔기 설정을 읽을 수 없습니다.")
    return db[_CONFIG_COLLECTION]


def _load_settings_document() -> dict[str, Any]:
    return _settings_collection().find_one({"_id": _SETTINGS_KEY}) or {}


def load_settings() -> dict[str, Any]:
    """계좌별 슬랙 설정과 전략별 가격 출처·파라미터를 반환한다.

    계좌 설정에서 사고팔기를 끈 계좌의 설정·전략은 빼고 준다 — 화면·알림·주문·원장 배치가 모두 이 함수를 거친다.
    """
    doc = _load_settings_document()
    enabled = {item["account_id"] for item in _trade_account_docs()}
    stored = doc.get("strategies")
    if not isinstance(stored, dict):
        raise RuntimeError(
            f"저장된 전략 사고팔기 설정이 없습니다 "
            f"({_CONFIG_COLLECTION}.{_SETTINGS_KEY}.strategies 를 먼저 저장하세요)."
        )

    accounts: dict[str, dict[str, Any]] = {}
    for account_id, entry in (doc.get("accounts") or {}).items():
        if account_id not in enabled:
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("slack_enabled"), bool):
            raise RuntimeError(f"'{account_id}' 계좌의 사고팔기 설정이 올바르지 않습니다 — 화면에서 다시 저장하세요.")
        accounts[str(account_id)] = {
            "slack_enabled": entry["slack_enabled"],
            "groups": entry.get("groups", []),
        }

    strategies: dict[str, dict[str, Any]] = {}
    for sid, entry in stored.items():
        if not isinstance(entry, dict):
            raise RuntimeError(f"'{sid}' 전략 설정이 올바르지 않습니다 — 화면에서 다시 저장하세요.")
        pool = str(entry.get("pool") or "").strip()
        ticker = str(entry.get("ticker") or "").strip()
        name = str(entry.get("name") or "").strip()
        account_id = str(entry.get("account_id") or "").strip()
        if account_id and account_id not in enabled:
            continue
        if not pool or not ticker or not name or not account_id:
            raise RuntimeError(f"'{sid}' 전략의 종목풀·운용 계좌·종목이 없습니다 — 화면에서 골라 저장하세요.")
        try:
            strategies[sid] = {
                "pool": pool,
                # 운용 계좌 — 그 계좌의 체결로 회차를 세고 그 계좌로 주문한다.
                "account_id": account_id,
                "ticker": ticker,
                "name": name,
                # 미국 종목의 시세·주문 거래소 코드(OQ·NY·AX) — 국장 전략은 없다.
                "exchange": entry.get("exchange"),
                "sort_order": entry.get("sort_order"),
                **validate_strategy_trade_config(
                    {**{key: entry.get(key) for key in EDITABLE_CONFIG_KEYS}, "auto_order": entry.get("auto_order")}
                ),
            }
        except ValueError as error:
            raise ValueError(f"'{sid}' 전략 설정이 올바르지 않습니다: {error}") from error

    return {"accounts": accounts, "strategies": strategies}


def _eligible_pool_kinds(countries: tuple[str, ...]) -> dict[str, ladder.InstrumentKind]:
    """``countries`` 의 활성 개별주·ETF 풀과 호가 계산에 사용할 종목 유형."""
    from utils.settings_loader import _load_pool_configs
    from utils.strategy_trade_config import is_eligible_pool

    return {
        str(config["ticker_type"]): "stock" if str(config["pool_kind"]).strip().lower() == "stock" else "etf"
        for config in _load_pool_configs()
        if is_eligible_pool(config, countries)
    }


def _pool_countries(countries: tuple[str, ...]) -> dict[str, ladder.Country]:
    """활성 개별주·ETF 풀의 국가 — 전략의 국가(호가 단위·통화·시간표)는 가격 출처 풀이 정한다."""
    from utils.settings_loader import _load_pool_configs
    from utils.strategy_trade_config import is_eligible_pool

    return {
        str(config["ticker_type"]): str(config["country_code"]).strip().lower()
        for config in _load_pool_configs()
        if is_eligible_pool(config, countries)
    }


def trade_display_name(ticker: str, name: str, country: str) -> str:
    """사고팔기 화면·슬랙·주문 기록에 쓰는 종목 표시 이름 — 한국은 종목명, 미국은 티커."""
    if country == "us":
        return ticker
    if country == "kor":
        return name
    raise ValueError(f"사고팔기 표시 이름을 정할 수 없는 국가입니다: {country}")


def _pool_tickers(pool: str, kind: ladder.InstrumentKind, country: ladder.Country) -> dict[str, str]:
    from utils.stock_list_io import get_etfs

    tickers: dict[str, str] = {}
    for item in get_etfs(pool):
        if kind == "stock":
            if item.get("is_etf") is not False:
                continue
            # 한국 개별주만 KOSPI·KOSDAQ 로 제한하고, 미국은 거래소를 저장 시 판정한다.
            if country == "kor" and str(item.get("market") or "").strip().upper() not in {"KOSPI", "KOSDAQ"}:
                continue
        if kind == "etf" and item.get("is_etf") is False:
            continue
        ticker = str(item.get("ticker") or "").strip().upper()
        name = str(item.get("name") or "").strip()
        if ticker and name:
            tickers[ticker] = name
    return tickers


def _ticker_options(pools: dict[str, ladder.InstrumentKind], country: ladder.Country) -> dict[str, dict[str, Any]]:
    """종목을 티커로 합치되, 풀마다 종목 유형이 충돌하면 등록 대상에서 뺀다."""
    options: dict[str, dict[str, Any]] = {}
    conflicts: set[str] = set()
    for pool, kind in sorted(pools.items()):
        for ticker, name in _pool_tickers(pool, kind, country).items():
            option = options.setdefault(ticker, {"ticker": ticker, "name": name, "pools": [], "kind": kind})
            if option["kind"] != kind:
                conflicts.add(ticker)
            option["pools"].append(pool)
    return {ticker: option for ticker, option in options.items() if ticker not in conflicts}


def _validated_target(
    account_id: str,
    config: dict[str, Any],
    current: dict[str, Any] | None,
    options: dict[str, dict[str, Any]],
    country: str,
) -> dict[str, Any]:
    ticker = str(config.get("ticker") or "").strip().upper()
    reselect = config.get("reselect_source", False)
    if not isinstance(reselect, bool):
        raise ValueError("reselect_source는 참·거짓이어야 합니다.")
    if current is not None and ticker == current["ticker"] and not reselect:
        pool, name = current["pool"], current["name"]
    else:
        option = options.get(ticker)
        if option is None:
            raise ValueError(f"이 계좌 국가에서 사고팔기에 등록할 수 있는 개별주·ETF가 아닙니다: {ticker}")
        candidates = option["pools"]
        # 기존 출처가 여전히 유효하면 같은 종목의 기준가를 바꾸지 않는다.
        pool = (
            current["pool"]
            if current and ticker == current["ticker"] and current["pool"] in candidates
            else candidates[0]
        )
        name = option["name"]
    target = {
        "pool": pool,
        "account_id": account_id,
        "ticker": ticker,
        "name": name,
        **validate_strategy_trade_config(config),
    }
    if country == "us":
        # 거래소는 종목을 고를 때 메리츠 시세로 한 번 판정해 저장한다(같은 종목이면 저장된 값을 쓴다).
        same = current is not None and ticker == current["ticker"] and current.get("exchange")
        target["exchange"] = current["exchange"] if same else resolve_us_exchange(account_id, ticker)
    return target


def _require_rounds_cover_held(account_id: str, kept: dict[str, dict[str, Any]]) -> None:
    """총 회차 수를 줄일 때만 보유 회차를 확인한다. 원장이 불명확하면 축소를 막는다."""
    if not kept:
        return
    ledgers = read_ledgers(account_id, sorted({entry["ticker"] for entry in kept.values()}))
    for entry in kept.values():
        ledger = ledgers[entry["ticker"]]
        if isinstance(ledger, LedgerError):
            raise ValueError(f"{entry['name']}: 보유 회차를 확인할 수 없어 저장하지 않습니다 — {ledger}")
        held = len(ledger.lots)
        if entry["rounds"] < held:
            raise ValueError(f"{entry['name']}: 회차 수는 보유 회차({held}) 이상이어야 합니다.")


def _sent_log_unset(sent_log: dict[str, Any], strategy_id: str) -> dict[str, str]:
    """그 전략의 알림 중복 방지 기록을 지우는 $unset 항목."""
    return {
        f"sent_log.{key}": ""
        for key, entry in sent_log.items()
        if str(key).startswith(f"{strategy_id}:") and entry.get("origin") != "manual"
    }


def _normalize_trade_groups(groups: Any) -> list[dict[str, str | None]]:
    if not isinstance(groups, list):
        raise ValueError("그룹 목록 형식이 올바르지 않습니다.")
    result: list[dict[str, str | None]] = []
    seen: set[str] = set()
    for row in groups:
        if not isinstance(row, dict):
            raise ValueError("그룹 행의 형식이 올바르지 않습니다.")
        group_id, name, anchor = row.get("id"), row.get("name"), row.get("before_ticker")
        if not isinstance(group_id, str) or not group_id.strip() or group_id.strip() in seen:
            raise ValueError("그룹 식별자가 비어 있거나 중복됐습니다.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("그룹 이름을 입력하세요.")
        if anchor is not None and (not isinstance(anchor, str) or not anchor.strip()):
            raise ValueError("그룹 위치의 종목코드가 올바르지 않습니다.")
        seen.add(group_id.strip())
        result.append(
            {"id": group_id.strip(), "name": name.strip(), "before_ticker": anchor.strip().upper() if anchor else None}
        )
    return result


def save_account_trade(account_id: str, slack_enabled: Any, strategies: Any, groups: Any = None) -> None:
    """계좌의 슬랙 설정과 전략 목록을 검증한 뒤 한 번에 저장한다."""
    from contextlib import ExitStack

    with settings_signal_lock(account_id):
        current = load_settings()["strategies"]
        tickers = {entry["ticker"] for entry in current.values() if entry["account_id"] == account_id}
        if isinstance(strategies, list):
            tickers.update(
                row["ticker"].strip().upper()
                for row in strategies
                if isinstance(row, dict) and isinstance(row.get("ticker"), str) and row["ticker"].strip()
            )
        with ExitStack() as stack:
            for ticker in sorted(tickers):
                stack.enter_context(signal_lock(account_id, ticker))
            _save_account_trade(account_id, slack_enabled, strategies, groups)


def _save_account_trade(account_id: str, slack_enabled: Any, strategies: Any, groups: Any) -> None:
    from uuid import uuid4

    account = next((item for item in _trade_account_docs() if item["account_id"] == account_id), None)
    if account is None:
        raise ValueError(f"'{account_id}' 는 사고팔기를 켠 계좌가 아닙니다(계좌 설정에서 사고팔기를 켜세요).")
    country = str(account["country_code"]).strip().lower()
    if not isinstance(slack_enabled, bool):
        raise ValueError("slack_enabled 는 참·거짓이어야 합니다.")
    if not isinstance(strategies, list):
        raise ValueError("strategies 형식이 올바르지 않습니다.")
    options = _ticker_options(_eligible_pool_kinds((country,)), country)
    current = {sid: entry for sid, entry in load_settings()["strategies"].items() if entry["account_id"] == account_id}
    taken: set[str] = set()
    seen_ids: set[str] = set()
    planned: dict[str, dict[str, Any]] = {}
    for sort_order, row in enumerate(strategies):
        if not isinstance(row, dict):
            raise ValueError("전략 행의 형식이 올바르지 않습니다.")
        sid = str(row.get("strategy_id") or "").strip()
        if sid and (sid not in current or sid in seen_ids):
            raise ValueError(f"이 계좌의 전략이 아니거나 중복된 전략입니다: {sid}")
        if sid:
            seen_ids.add(sid)
        previous = current.get(sid)
        target = _validated_target(account_id, row, previous, options, country)
        if target["ticker"] in taken:
            raise ValueError(f"{target['name']}({target['ticker']}) 전략이 이 계좌에 이미 있습니다.")
        taken.add(target["ticker"])
        # 종목이 바뀌면 이전 주문 버튼이 새 종목을 가리키지 않도록 별도 전략으로 저장한다.
        target_id = sid if previous and previous["ticker"] == target["ticker"] else f"s{uuid4().hex[:8]}"
        planned[target_id] = {**target, "sort_order": sort_order}
    reductions = {
        sid: target for sid, target in planned.items() if sid in current and target["rounds"] < current[sid]["rounds"]
    }
    _require_rounds_cover_held(account_id, reductions)

    collection = _settings_collection()
    stored = collection.find_one({"_id": _SETTINGS_KEY}, {"sent_log": 1, "accounts": 1}) or {}
    sent_log = stored.get("sent_log") or {}
    account_settings: dict[str, Any] = {"slack_enabled": slack_enabled}
    if groups is None:
        groups = ((stored.get("accounts") or {}).get(account_id) or {}).get("groups", [])
    account_settings["groups"] = _normalize_trade_groups(groups)
    # 공유 DB에서 구버전 배치가 읽는 동안만 기존 계좌 형식을 유지한다.
    if any("pools" in account for account in (stored.get("accounts") or {}).values()):
        account_settings["pools"] = sorted({entry["pool"] for entry in planned.values()})
    unset: dict[str, str] = {}
    for sid, entry in current.items():
        if sid not in planned:
            unset.update({f"strategies.{sid}": "", **_sent_log_unset(sent_log, sid)})
        elif planned[sid]["pool"] != entry["pool"]:
            # 이전 가격 출처의 알림 중복 방지 기록은 새 출처에 적용하지 않는다.
            unset.update(_sent_log_unset(sent_log, sid))
    update: dict[str, Any] = {
        "$set": {
            "updated_at": datetime.now().isoformat(),
            f"accounts.{account_id}": account_settings,
            **{f"strategies.{sid}": target for sid, target in planned.items()},
        }
    }
    if unset:
        update["$unset"] = unset
    stopped_ids = {
        sid
        for strategies_by_id in (current, planned)
        for sid, entry in strategies_by_id.items()
        if entry.get("mode") == TRADE_MODE_DISABLED
    }
    if stopped_ids:
        from utils.strategy_trade_notify import clear_strategy_order_failures

        clear_strategy_order_failures(stopped_ids)
    collection.update_one({"_id": _SETTINGS_KEY}, update, upsert=True)
    notes = {
        sid: note for sid, entry in current.items() if sid in planned and (note := _change_note(entry, planned[sid]))
    }
    _withdraw_changed_signals(collection, sent_log, notes)


def _change_note(previous: dict[str, Any], target: dict[str, Any]) -> str | None:
    """신호 판정·활성화가 달라졌으면 변경 내용 문구, 아니면 None."""
    parts = []
    if previous["trigger_pct"] != target["trigger_pct"]:
        parts.append(f"간격 {previous['trigger_pct']:g}% → {target['trigger_pct']:g}%")
    if previous["round_size"] != target["round_size"]:
        parts.append(f"회차 금액 {previous['round_size']:,}만원 → {target['round_size']:,}만원")
    if previous["mode"] != target["mode"]:
        parts.append(f"활성화 {trade_mode_label(previous['mode'])} → {trade_mode_label(target['mode'])}")
    return " · ".join(parts) or None


def _withdraw_changed_signals(collection: Any, sent_log: dict[str, Any], notes: dict[str, str]) -> None:
    """설정이 바뀐 전략의 미사용 신호(주문이 걸리지 않은 것)를 회수하고 발송 기록을 지워 새 설정으로 다시 판정·발송되게 한다.

    이미 주문이 걸린 신호 스레드와 체결된 회차는 그대로 둔다. 회수 한 줄의 상세에 무엇이 바뀌었는지 남긴다.
    """
    from utils.strategy_trade_threads import withdraw_signal

    unset: dict[str, str] = {}
    for sid, change in notes.items():
        withdrawn: set[str] = set()
        for root in {e["signal_ts"] for key, e in sent_log.items() if key.startswith(f"{sid}:") and e.get("signal_ts")}:
            try:
                if withdraw_signal(root, "settings_changed", change):
                    withdrawn.add(root)
            except ValueError:
                logger.exception("설정 변경 신호 회수 실패: %s", root)
        unset.update(
            {
                f"sent_log.{key}": ""
                for key, e in sent_log.items()
                if key.startswith(f"{sid}:") and e.get("signal_ts") in withdrawn
            }
        )
    if unset:
        collection.update_one({"_id": _SETTINGS_KEY}, {"$unset": unset})


def load_trade_account_state(account_id: str, country: ladder.Country) -> dict[str, Any]:
    """계좌 보유 종목의 현재가와 현금 (전 전략 공용, 1회 조회).

    현재가는 ``load_real_holdings_table`` 이 실시간 시세로 채운 값이다. 수량·평균단가는 쓰지 않는다 —
    보유는 증권사 체결 이력(회차 원장)이 정한다. 현금은 잔고 동기화가 저장한 값(자산 화면과 같은 값)이다 —
    ``cash`` 는 매수에 쓰는 계좌 통화(국장 원화·미장 달러) 예수금이다.
    """
    from utils.broker_balance_sync import stored_cash_map
    from utils.portfolio_io import load_portfolio_master, load_real_holdings_table

    master = load_portfolio_master(account_id)
    if master is None:
        raise ValueError(f"'{account_id}' 계좌의 잔고가 저장돼 있지 않습니다 — 잔고 동기화를 먼저 돌리세요.")
    currency = TRADE_CURRENCIES[country]
    cash = stored_cash_map(master, [currency])[currency]
    frame = load_real_holdings_table(account_id)
    closes: dict[str, float] = {}
    if frame is not None and not frame.empty:
        missing = {"티커", "현재가"} - set(frame.columns)
        if missing:
            raise RuntimeError(f"보유 테이블에 필요한 컬럼이 없습니다: {', '.join(sorted(missing))}")
        for _, row in frame.iterrows():
            ticker = str(row["티커"]).strip()
            if ticker:
                closes[ticker] = float(row["현재가"] or 0)
    return {
        "closes": closes,
        "cash": cash,
    }


def load_unheld_closes(tickers: list[str], pool: str, country: ladder.Country) -> dict[str, float]:
    """미보유 종목의 현재가 — 실시간 시세 우선, 실패분은 가격 캐시 폴백.

    1호 진입 판정에는 아직 안 산 종목의 현재가가 필요하다(없으면 매수 신호가
    영원히 안 뜬다). 실시간(pools-rank 와 같은 소스)을 1순위로 쓰고, 캐시 폴백은
    전략 종목이 든 풀(``pool``)을 본다.
    """
    closes: dict[str, float] = {}
    if not tickers:
        return closes

    try:
        from services.price_service import get_realtime_snapshot

        snapshot = get_realtime_snapshot(country, tickers)
        for ticker in tickers:
            value = (snapshot.get(ticker) or {}).get("nowVal")
            if isinstance(value, (int, float)) and float(value) > 0:
                closes[ticker] = float(value)
    except Exception:
        pass  # 실시간 실패는 캐시 폴백으로 이어진다 — 아래에서 남은 티커만 채운다.

    remaining = [t for t in tickers if t not in closes]
    if remaining:
        import pandas as pd

        from utils.cache_utils import load_cached_frames_bulk_from_ticker_types

        frames = load_cached_frames_bulk_from_ticker_types([pool], remaining)
        for ticker in remaining:
            frame = frames.get(ticker)
            if frame is None or frame.empty or "Close" not in frame.columns:
                continue
            series = pd.to_numeric(frame["Close"], errors="coerce").dropna()
            if not series.empty:
                closes[ticker] = float(series.iloc[-1])
    return closes


# 회차 표의 저점 기준선 기간(개월).
RECENT_PRICE_MONTHS = 12


def _cached_closes(pool: str, ticker: str, name: str) -> Any:
    """종목의 확정 종가 시계열(가격 캐시) — 두 개 미만이면 에러."""
    import pandas as pd

    from utils.cache_utils import load_cached_frames_bulk_from_ticker_types

    frame = load_cached_frames_bulk_from_ticker_types([pool], [ticker]).get(ticker)
    if frame is None or frame.empty or "Close" not in frame.columns:
        raise RuntimeError(f"{name}({ticker}) 가격 캐시를 불러올 수 없습니다.")
    close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    if len(close) < 2:
        raise RuntimeError(f"{name}({ticker}) 종가 데이터가 부족합니다.")
    return close


def _history_calendar(
    view: dict[str, Any], as_of: date, trade_days: set[str]
) -> tuple[list[str], dict[str, float | None]]:
    """요약 거래일과 날짜별 일간 등락률(%) — 요약은 첫 체결일(최대 30일 전)부터의 모든 거래일, 등락률은 상세의 이전 체결일까지 계산한다.

    그 시장의 오늘은 현재가 등락률(`index.change_pct`), 지난 날은 확정 종가(직전 종가가 없으면 None)로 계산한다.
    """
    from utils.market_session import market_today, trading_day_today

    today = market_today(view["country"]).isoformat()
    close = _cached_closes(view["pool"], view["ticker"], view["label"])
    closes = {stamp.strftime("%Y-%m-%d"): float(value) for stamp, value in close.items()}
    ordered = sorted(closes)

    # 요약은 첫 체결일부터 — 30일보다 오래됐거나 체결이 없으면 30일 창 전체를 보여 준다.
    window_start = (as_of - timedelta(days=LOOKBACK_DAYS)).isoformat()
    if trade_days:
        window_start = max(window_start, min(trade_days))
    window_end = as_of.isoformat()
    summary_set = {day for day in ordered if window_start <= day <= window_end}
    today_trading = trading_day_today(view["country"])
    if today_trading is not None and window_start <= (today_iso := today_trading.isoformat()) <= window_end:
        summary_set.add(today_iso)
    # 종가 캐시에 없는 당일/오버나이트 체결일도 요약 창 안이면 요약 열에 포함한다.
    summary_set.update(day for day in trade_days if window_start <= day <= window_end)
    summary_days = sorted(summary_set)

    change_pcts: dict[str, float | None] = {}
    for day in summary_set | trade_days:
        if day == today:
            change_pcts[day] = view["index"]["change_pct"]
        elif day in closes and (position := ordered.index(day)) > 0:
            change_pcts[day] = round((closes[day] / closes[ordered[position - 1]] - 1.0) * 100.0, 2)
        else:
            change_pcts[day] = None
    return summary_days, change_pcts


def _load_ticker_status(
    pool: str,
    ticker: str,
    name: str,
    trigger_pct: float,
    live_close: float | None,
    *,
    kind: ladder.InstrumentKind,
    country: ladder.Country,
) -> dict[str, Any]:
    """판정 기준 시세 — 이 전략 종목 자신의 현재가·전일 종가·최근 고점과 저점.

    (이전에는 코스피/코스닥 지수를 썼지만, 이제 판정·표시 모두 자기 종목 가격이다)
    """
    import pandas as pd

    close = _cached_closes(pool, ticker, name)

    # 1호 진입 판정의 기준은 **직전 거래일 종가**다. 현재가에 -간격% 를 걸면 값이
    # 내릴 때마다 기준선도 같이 내려가 영영 닿지 않는다(움직이는 과녁).
    today = pd.Timestamp.now().normalize()
    prev_close = float(close.iloc[-2]) if close.index[-1].normalize() >= today else float(close.iloc[-1])
    if prev_close <= 0:
        raise RuntimeError(f"{name}({ticker}) 의 직전 거래일 종가가 올바르지 않습니다: {prev_close}")

    current = float(live_close) if live_close else float(close.iloc[-1])
    change_pct = (current / prev_close - 1.0) * 100.0

    # 확정 종가의 같은 기간에서 고점·저점을 구하고 현재가가 범위를 벗어나면 오늘 날짜를 쓴다.
    recent = close[close.index >= close.index[-1] - pd.DateOffset(months=RECENT_PRICE_MONTHS)]
    low_value, low_date = float(recent.min()), recent.idxmin()
    high_value, high_date = float(recent.max()), recent.idxmax()
    if current < low_value:
        low_value, low_date = current, today
    if current > high_value:
        high_value, high_date = current, today

    return {
        "name": name,
        "as_of": close.index[-1].strftime("%Y-%m-%d"),
        "close": ladder.round_price(current, country),
        "prev_close": ladder.round_price(prev_close, country),
        "change_pct": round(change_pct, 2),
        "recent_low": ladder.round_price(low_value, country),
        "recent_low_date": low_date.strftime("%Y-%m-%d"),
        "recent_low_label": f"{RECENT_PRICE_MONTHS}개월 저점",
        "recent_high": ladder.round_price(high_value, country),
        "recent_high_date": high_date.strftime("%Y-%m-%d"),
        "recent_high_label": f"{RECENT_PRICE_MONTHS}개월 고점",
    }


def _current_window(country: ladder.Country, now_local: datetime) -> int | None:
    """지금 들어 있는 판정 구간 번호(0 아침·1 마감 전) — 거래일이 아니거나 구간 밖이면 None."""
    from utils.market_session import _is_trading_day

    if not _is_trading_day(country, now_local.date()):
        return None
    return next(
        (idx for idx, (start, end) in enumerate(JUDGE_WINDOWS[country]) if start <= now_local.time() < end), None
    )


def _window_used(country: ladder.Country, window: int, ledger: Ledger, zone: Any) -> bool:
    """그 구간을 이미 썼는지 — 아침은 그날 주문(증권사 앱 주문 포함)이 하나라도 있으면, 마감 전은 아침 구간이 끝난 뒤
    주문이 있으면 쓴 것이다(하루 신호 최대 2번)."""
    order_times = ledger.order_times
    if window == 0:
        return bool(order_times)
    morning_end = datetime.combine(ledger.as_of, JUDGE_WINDOWS[country][0][1], tzinfo=zone)
    return any(datetime.fromisoformat(at) >= morning_end for at in order_times)


def _next_judge_at(country: ladder.Country, ledger: Ledger, now_local: datetime) -> datetime:
    """다음에 쓸 수 있는 판정 구간의 시작 시각(KST, 진행 중이면 그 구간) — 이미 쓴 구간은 건너뛴다."""
    from utils.market_session import _is_trading_day, _next_trading_day

    today_local = now_local.date()
    windows = JUDGE_WINDOWS[country]
    if _is_trading_day(country, today_local):
        for idx, (start, end) in enumerate(windows):
            if now_local.time() < end and not _window_used(country, idx, ledger, now_local.tzinfo):
                return datetime.combine(today_local, start, tzinfo=now_local.tzinfo).astimezone(KST)
    day = _next_trading_day(country, today_local)
    return datetime.combine(day, windows[0][0], tzinfo=now_local.tzinfo).astimezone(KST)


def _judge_open(
    kind: ladder.InstrumentKind, country: ladder.Country, ledger: Ledger, *, now: datetime
) -> tuple[bool, datetime | None]:
    """지금 이 종목에 신호를 낼 수 있는지(판정 구간 안·거래 중·그 구간 미사용)와 다음에 쓸 수 있는 판정 시각(KST).

    원장이 오늘 세션 것이 아니면 오늘 주문을 몰라 판정하지 않고 다음 판정 시각도 None 이다.
    """
    from utils.market_session import is_instrument_trading_time

    if ledger.as_of != session_trade_date(country, now):
        return False, None
    now_local = _market_now(country, now)
    window = _current_window(country, now_local)
    allowed = (
        window is not None
        and is_instrument_trading_time(country, kind, now=now_local)
        and not _window_used(country, window, ledger, now_local.tzinfo)
    )
    return allowed, _next_judge_at(country, ledger, now_local)


def _market_now(country: ladder.Country, now: datetime | None) -> datetime:
    """그 시장 현지 시각의 지금."""
    from config import MARKET_SCHEDULES

    zone = ZoneInfo(MARKET_SCHEDULES[country]["timezone"])
    return (now or datetime.now(zone)).astimezone(zone)


def _paired_trade_rounds(trades: list[Trade], orders: list[dict[str, Any]]) -> dict[int, int]:
    """같은 날 매도·재매수가 모두 확인된 주문 쌍의 체결 인덱스를 회차에 연결한다."""
    from utils.strategy_trade_orders import _order_date

    by_order = {}
    by_fill = defaultdict(list)
    for order in orders:
        day = datetime.strptime(_order_date(order), "%Y%m%d").date().isoformat()
        buy = order["side"] == "buy"
        by_order[(day, str(int(order["order_no"])), buy)] = order
        by_fill[(day, buy, order.get("filled_quantity"), order.get("average_fill_price"))].append(order)

    fill_counts = Counter((trade.day, trade.buy, trade.shares, trade.price) for trade in trades)
    paired = defaultdict(list)
    for index, trade in enumerate(trades):
        if trade.order_no is not None:
            order = by_order.get((trade.day, str(int(trade.order_no)), trade.buy))
        else:
            # 기존 원장에는 주문번호가 없다. 양쪽 기록에서 유일한 슬랙 체결만 연결한다.
            signature = (trade.day, trade.buy, trade.shares, trade.price)
            matches = by_fill.get(signature, [])
            order = (
                matches[0] if trade.source in SIGNAL_SOURCES and fill_counts[signature] == len(matches) == 1 else None
            )
        if order is not None and (pair_id := order.get("pair_id")):
            paired[(trade.day, pair_id, order["round"])].append(index)

    return {
        index: round_no
        for (_, _, round_no), indices in paired.items()
        if len(indices) == 2 and {trades[index].buy for index in indices} == {True, False}
        for index in indices
    }


def _trade_cycles(history: list[Trade], quantity_now: int) -> tuple[int | None, list[str]]:
    """체결 목록의 사이클 — (마지막 사이클의 1호 매수 위치, 보유가 모두 빈 날짜들).

    사이클은 보유 0에서 산 1호부터 보유가 다시 0이 될 때까지다. 마지막 사이클이 체결 목록 이전부터 이어졌으면
    1호 매수가 목록에 없어 None 이다.
    """
    quantity = quantity_now - sum(trade.shares if trade.buy else -trade.shares for trade in history)
    start: int | None = 0 if quantity == 0 else None
    ended: list[str] = []
    for index, trade in enumerate(history):
        if trade.buy and quantity == 0:
            start = index
        quantity += trade.shares if trade.buy else -trade.shares
        if not trade.buy and quantity == 0:
            ended.append(trade.day)
    return start, sorted(set(ended))


def _attach_trade_history(
    view: dict[str, Any], ledger: Ledger, cached_days: dict[date, list[dict[str, Any]]], orders: list[dict[str, Any]]
) -> None:
    """체결을 사다리 위치별·날짜별로 붙인다.

    보여 주는 범위: 최근 체결 전부(`recent_trades` — 달력 `LOOKBACK_DAYS`일)이고, 그 안에서 보유가 모두 빈
    날짜(``cycle_end_days``)에 경계선을 긋는다. ``trades_by_position`` = {위치: {날짜: [뱃지, …]}}(`_trade_badges`).
    위치 기준(`position_prices`)은 지금 1호 체결가, 보유가 없으면 마지막 사이클의 1호 체결가다. 지난 사이클의 체결은
    회차가 아니라 체결가에 가장 가까운 칸에 놓인다(1호보다 비싸면 0 이하 위치). 현재 사이클은 원장으로 확인한
    회차에 배치하고, 여러 회차를 판 체결은 대상 회차별로 나눈다. 기준이 될 1호 체결이 없으면 비운다.
    """
    trades: dict[int, dict[str, list[dict[str, Any]]]] = {}
    view["trades_by_position"] = trades
    view["summary_days"] = []
    view["trade_day_change_pcts"] = {}
    view["cycle_end_days"] = []
    view["position_prices"] = {}
    first = next((row for row in view["rounds"] if row["round"] == 1 and row["held"]), None)
    from utils.strategy_trade_orders import _fill_source, _order_date

    sources = {(_order_date(order), str(int(order["order_no"]))): _fill_source(order) for order in orders}
    history = recent_trades(ledger, view["ticker"], cached_days, sources)
    cycle_start, cycle_end_days = _trade_cycles(history, ledger.quantity)
    if first is not None:
        base_price = first["fill_price"]
    elif history and cycle_start is not None:
        # 보유가 없다 — 마지막 사이클의 1호 체결가를 기준으로 쓴다.
        base_price = history[cycle_start].price
    else:
        # 기준이 될 1호 체결이 없다 — 요약도 보유(없음) 기준으로만 낸다.
        view["history_summary"] = _history_summary(view, ledger, [], [])
        view["summary_days"], view["trade_day_change_pcts"] = _history_calendar(view, ledger.as_of, set())
        return
    # 지금 사이클 시작 — 보유가 없으면 없고(목록 끝), 목록 이전부터 이어졌으면 목록 처음이다.
    if first is None:
        current_start = len(history)
    else:
        current_start = cycle_start if cycle_start is not None else 0
    view["cycle_end_days"] = cycle_end_days
    trigger_pct = float(view["config"]["trigger_pct"])
    # 회차 쌍 연결은 지금 사이클에만 쓴다 — 지난 사이클의 회차 번호는 지금 회차 위치와 다르다.
    paired_rounds = {
        current_start + index: round_no
        for index, round_no in _paired_trade_rounds(history[current_start:], orders).items()
    }
    round_positions = {row["round"]: row["position"] for row in view["rounds"]}
    opening = ledger.quantity - sum(trade.shares if trade.buy else -trade.shares for trade in history)
    layout = trade_layout(history, opening)
    sold_lots = layout.sold_lots
    buy_positions = _history_buy_positions(view, ledger, layout, cycle_start)
    # 짝 번호 — 매수에 체결 순서대로 1부터. 그 매수를 판 매도가 같은 번호를 쓴다.
    pair_numbers = {
        index: number
        for number, index in enumerate((index for index, trade in enumerate(history) if trade.buy), start=1)
    }
    day_seq: dict[str, int] = defaultdict(int)
    for index, trade in enumerate(history):
        position = round_positions.get(paired_rounds.get(index))
        if position is None:
            position = ladder.ladder_position(trade.price, base_price, trigger_pct)
        for target, badge in _positioned_trade_badges(
            index, trade, position, buy_positions, sold_lots[index], pair_numbers
        ):
            seq = day_seq[trade.day]
            day_seq[trade.day] = seq + 1
            trades.setdefault(target, {}).setdefault(trade.day, []).append({**badge, "seq": seq})
    view["history_summary"] = _history_summary(view, ledger, history, sold_lots)
    trade_days = {day for by_day in trades.values() for day in by_day}
    view["summary_days"], view["trade_day_change_pcts"] = _history_calendar(view, ledger.as_of, trade_days)
    # 위치 가격 — 회차·매매가 있는 위치 범위 전체(빈 칸 포함). 1호 체결가 × (1 − 간격%)^(k−1) 를 호가로 맞춘 값.
    positions = [row["position"] for row in view["rounds"]] + list(trades)
    view["position_prices"] = {
        position: ladder.round_to_tick(
            base_price * ladder.down_ratio(trigger_pct) ** (position - 1),
            kind=view["instrument_kind"],
            country=view["country"],
        )
        for position in range(min(positions), max(positions) + 1)
    }


def _history_buy_positions(
    view: dict[str, Any], ledger: Ledger, layout: TradeLayout, cycle_start: int | None
) -> dict[int, int]:
    """현재 사이클의 실제 회차와 표시 위치를 연결한다."""
    round_positions = {row["round"]: row["position"] for row in view["rounds"]}
    current = (
        {index: number for index, number in layout.buy_rounds.items() if index >= cycle_start}
        if cycle_start is not None and any(row["held"] for row in view["rounds"])
        else {}
    )
    # 오래된 기초 보유의 회차 수는 추정하지 않고, 남은 로트가 원장과 일치할 때 현재 회차에 연결한다.
    known = [(index, lot) for index, lot in layout.held_buys if index is not None]
    regular = list(ledger.lots)
    if known and [lot for _, lot in known] == regular[-len(known) :]:
        current.update({index: number for number, (index, _) in enumerate(known, start=len(regular) - len(known) + 1)})
    return {index: round_positions[number] for index, number in current.items() if number in round_positions}


def _positioned_trade_badges(
    index: int,
    trade: Trade,
    position: int,
    buy_positions: dict[int, int],
    sold_lots: list[tuple[int | None, int]],
    pair_numbers: dict[int, int],
) -> list[tuple[int, dict[str, Any]]]:
    """매수는 해당 회차, 매도는 실제 차감한 매수의 회차에 표시한다."""
    if trade.buy:
        return [
            (buy_positions.get(index, position), badge)
            for badge in _trade_badges(trade, pair_numbers.get(index), sold_lots, pair_numbers)
        ]
    targets: dict[int, list[tuple[int | None, int]]] = defaultdict(list)
    for origin, shares in sold_lots:
        target = buy_positions.get(origin, position)
        targets[target].append((origin, shares))
    badges = []
    for target, taken in targets.items():
        part = replace(trade, shares=sum(shares for _, shares in taken))
        badges.extend((target, badge) for badge in _trade_badges(part, None, taken, pair_numbers))
    return badges


def _history_summary(
    view: dict[str, Any],
    ledger: Ledger,
    history: list[Trade],
    sold_lots: list[list[tuple[int | None, int]]],
) -> dict[str, Any]:
    """회차 표 범위(최근 체결 전부)의 손익 요약(종목 통화) — 평가 금액·실현손익·평가손익·합계.

    실현손익은 범위 안에서 사고판 몫만 — 매도를 짝 매수(`trade_layout`) 체결가와 비교한다. 범위 이전에 산 몫은 넣지
    않는다. 평가는 지금 보유 로트 전체다.
    """
    close = float(view["index"]["close"])
    realized = sum(
        shares * (sell.price - history[origin].price)
        for sell, taken in zip(history, sold_lots, strict=True)
        for origin, shares in taken
        if origin is not None
    )
    unrealized = sum(lot.shares * (close - lot.price) for lot in ledger.lots)
    return {
        "market_value": ledger.quantity * close,
        "realized": realized,
        "unrealized": unrealized,
        "total": realized + unrealized,
    }


def _trade_badges(
    trade: Trade,
    number: int | None,
    sold_lots: list[tuple[int | None, int]],
    pair_numbers: dict[int, int],
) -> list[dict[str, Any]]:
    """체결 한 건의 회차 표 뱃지 — 방향(`side`)·짝 번호(`pairs`). 범위 이전에 산 매수를 판 몫은 번호가 없다.

    매수는 자기 번호, 매도는 차감한 매수의 번호다.
    """
    side = "buy" if trade.buy else "sell"
    if not trade.shares:
        return []
    if trade.buy:
        pairs = [number] if number is not None else []
    else:
        pairs = list(dict.fromkeys(pair_numbers[origin] for origin, _ in sold_lots if origin is not None))
    return [
        {
            "side": side,
            "pairs": pairs,
            "source": trade.source,
            "price": trade.price,
            "shares": trade.shares,
        }
    ]


def _realized_summary(ledger: Ledger, *, market_date: str) -> dict[str, Any]:
    """원장이 가진 체결에서 실현손익(종목 통화)과 당일(시장 거래 세션 날짜 기준) 매수·매도 건수를 모은다.

    실현손익은 기록을 시작한 날(`REALIZED_RECORDED_SINCE`) 이후 보관 기간 안의 매도만 더한다. 그 뒤인데도 팔린 로트의
    체결가를 몰라 값이 없는 매도는 합계에 넣지 않고 건수(`realized_unknown_sells`)로 알린다.
    """
    sells = [trade for trade in ledger.trades if not trade.buy and trade.day >= REALIZED_RECORDED_SINCE]
    today_trades = [trade for trade in ledger.trades if trade.day == market_date]
    return {
        "realized_today": sum(
            t.realized
            for t in today_trades
            if not t.buy and t.day >= REALIZED_RECORDED_SINCE and t.realized is not None
        ),
        "realized_recent": sum(t.realized for t in sells if t.realized is not None),
        "realized_unknown_sells": sum(1 for t in sells if t.realized is None),
        "today_trades": [
            {"side": "buy" if t.buy else "sell", "price": t.price, "shares": t.shares} for t in today_trades
        ],
        "today_buy_count": sum(1 for t in today_trades if t.buy),
        "today_sell_count": sum(1 for t in today_trades if not t.buy),
        "recent_buy_count": sum(1 for t in ledger.trades if t.buy),
        "recent_sell_count": sum(1 for t in ledger.trades if not t.buy),
        "today_buy_amount": sum(t.shares * t.price for t in today_trades if t.buy),
        "today_sell_amount": sum(t.shares * t.price for t in today_trades if not t.buy),
        # 오늘 판 로트의 매입 원가 — 체결가를 모르는 로트를 판 매도는 빠지고 그 건수를 따로 센다.
        "today_sold_cost": sum(
            t.shares * t.price - t.realized for t in today_trades if not t.buy and t.realized is not None
        ),
        "today_unknown_sells": sum(1 for t in today_trades if not t.buy and t.realized is None),
    }


def _build_strategy_view(
    strategy_id: str,
    strategy_settings: dict[str, Any],
    account_closes: dict[str, float],
    ledger: Ledger,
    cash: float,
    *,
    kind: ladder.InstrumentKind,
    country: ladder.Country,
) -> dict[str, Any]:
    """전략 하나의 운용 현황(회차 표·상태)을 회차 원장에서 만든다."""
    pool = str(strategy_settings["pool"])
    ticker = str(strategy_settings["ticker"])
    name = trade_display_name(ticker, str(strategy_settings["name"]), country)
    trigger_pct = float(strategy_settings["trigger_pct"])
    round_size = int(strategy_settings["round_size"])
    rate = krw_rate(country)
    max_rounds = int(strategy_settings["rounds"])
    mode = str(strategy_settings["mode"])
    allowed_sides = trade_allowed_sides(mode)
    buy_allowed = "buy" in allowed_sides
    sell_allowed = "sell" in allowed_sides
    exchange = strategy_settings["exchange"]
    if country == "us" and not exchange:
        raise ValueError("이 종목의 거래소가 저장돼 있지 않습니다 — 전략을 다시 저장하세요.")

    quantity = ledger.quantity
    regular_lots = list(ledger.lots)
    live_close = account_closes.get(ticker) or load_unheld_closes([ticker], pool, country).get(ticker)
    index_status = _load_ticker_status(pool, ticker, name, trigger_pct, live_close, kind=kind, country=country)
    close = float(index_status["close"])
    # 정정을 합친 원주문별 매수 로트가 한 회차다. 설정 회차 수를 넘긴 수동 체결도 모두 표시한다.
    held_rounds = len(regular_lots)
    last_fill = regular_lots[-1].price if regular_lots else None
    # 신호는 판정 구간(아침·마감 전)에서만, 구간마다 한 번 낸다 — 매수·매도·1호 모두 같다.
    signal_open, judge_at = _judge_open(kind, country, ledger, now=datetime.now(KST))
    close_entry = buy_allowed and held_rounds == 0 and signal_open

    # 팔 수 있는 회차는 맨 뒤(가장 깊은) 보유 회차 하나뿐이고, 신호는 한 번에 하나라
    # 그 매도가 닿아 있으면 매수는 매도가 체결될 때까지 미룬다.
    sell_pending = bool(
        sell_allowed
        and held_rounds
        and close > 0
        and close >= ladder.sell_limit(regular_lots[-1].price, trigger_pct, kind=kind, country=country)
    )

    # 사다리 위치(표시용) — 보유 회차는 1호 체결가 기준 칸, 그 뒤 회차는 마지막 보유 칸부터 한 칸씩.
    held_positions = ladder.ladder_positions([lot.price for lot in regular_lots], trigger_pct)
    rows: list[dict[str, Any]] = []
    for round_no in range(1, max(held_rounds, max_rounds) + 1):
        held = round_no <= held_rounds
        position = (
            held_positions[round_no - 1]
            if held
            else (held_positions[-1] if held_positions else 0) + round_no - held_rounds
        )
        is_next = round_no == held_rounds + 1
        if held:
            fill = regular_lots[round_no - 1]
            sell_limit = ladder.sell_limit(fill.price, trigger_pct, kind=kind, country=country)
            next_buy_after_sell = (
                ladder.projected_buy_limit(regular_lots[round_no - 2].price, 1, trigger_pct, kind=kind, country=country)
                if round_no >= 2
                else None
            )
            # 이 회차를 팔면 다음 매수선은 앞 회차 체결가 −간격%다. 그게 매도가 이상이면 팔자마자 다시 사게 된다 —
            # 신호를 '매도 후 재매수' 한 짝으로 낸다. 단, 현재가가 이미 다음 매수선을 넘은 갭상승이면 일반 매도만 한다.
            rebuy_after_sell = bool(
                buy_allowed
                and sell_allowed
                and round_no == held_rounds
                and next_buy_after_sell is not None
                and next_buy_after_sell >= sell_limit
                and (close <= 0 or close <= next_buy_after_sell)
                and 0
                < (rebuy_quantity := round_buy_quantity(round_amount_manwon(round_size, round_no), sell_limit, rate))
                and rebuy_quantity * sell_limit <= cash
            )
            rows.append(
                {
                    "round": round_no,
                    "fixed_round": round_no,
                    "position": position,
                    "ticker": ticker,
                    "name": name,
                    "held": True,
                    "quantity": fill.shares,
                    # 실제 체결가·산 날짜·출처(슬랙/수동).
                    "fill_price": ladder.round_price(fill.price, country),
                    "bought_on": fill.day,
                    "source": fill.source,
                    "close": ladder.round_price(close, country) if close > 0 else None,
                    "profit_pct": round((close / fill.price - 1.0) * 100.0, 2) if close > 0 else None,
                    "buy_limit": None,
                    "buy_index": ladder.round_price(
                        fill.price, country
                    ),  # 이미 산 회차 — 체결가가 그 회차의 기준선이다
                    "sell_limit": sell_limit,
                    "sell_index": sell_limit,
                    # 팔 수 있는 건 마지막 보유 회차뿐이다(앞 회차는 체결가가 더 높아 먼저 닿지도 않는다).
                    "sell_reached": bool(round_no == held_rounds and sell_pending and signal_open),
                    "rebuy_after_sell": rebuy_after_sell,
                    "buy_reached": False,
                    "buy_cash_blocked": False,
                    "close_entry": False,
                    "cash_short": False,
                    "budget_short": False,
                    "is_next": False,
                }
            )
            continue
        # 미보유 회차 — 마지막 보유 체결가에서 내려간 자리(다음 회차 이후는 예상값). 지정가로 바로 쓸 수 있게
        # 호가 단위로 반올림한다. 보유가 없으면 기준(1호 체결가)이 없어 가격도 없다 — 1호는 정해진 시각에 산다.
        buy_limit = (
            ladder.projected_buy_limit(last_fill, round_no - held_rounds, trigger_pct, kind=kind, country=country)
            if last_fill is not None
            else None
        )
        # 1호(보유 없음)는 가격 기준 없이 정해진 구간에서 현재가로 산다 — 전일 종가와 비교하지 않는다.
        market_entry = is_next and close_entry
        # 보유가 없으면 현재가로 산다고 보고 수량을 낸다. 보유가 있으면 신호에 도달했을 때 실제 시세로,
        # 대기 중에는 목표 지정가로 예상한다.
        if buy_limit is None:
            buy_price = close
        else:
            buy_price = min(close, buy_limit) if is_next and 0 < close <= buy_limit else buy_limit
        buy_quantity = round_buy_quantity(round_amount_manwon(round_size, round_no), buy_price, rate)
        budget_short = buy_allowed and is_next and buy_quantity == 0
        cash_short = buy_allowed and is_next and buy_quantity * buy_price > cash
        # 매수 신호 조건(현금 제외) — 현금만 모자라 신호가 막힌 회차를 코어 사고팔기가 보충 대상으로 본다.
        buy_line_reached = bool(
            buy_allowed
            and signal_open
            and is_next
            and not sell_pending
            and not budget_short
            and close > 0
            and (close_entry if last_fill is None else close <= buy_limit)
        )
        rows.append(
            {
                "round": round_no,
                "fixed_round": round_no,
                "position": position,
                "ticker": ticker,
                "name": name,
                "held": False,
                "quantity": buy_quantity,
                # 이 회차를 사는 데 드는 금액(종목 통화) — 현금 부족 판정과 같은 값.
                "buy_amount": buy_quantity * buy_price,
                "fill_price": None,
                "bought_on": None,
                "source": None,
                "close": ladder.round_price(close, country) if close > 0 else None,
                "profit_pct": None,
                "buy_limit": buy_limit,
                "buy_index": buy_limit,
                "sell_limit": None,
                "sell_index": None,
                "sell_reached": False,
                "rebuy_after_sell": False,
                "buy_reached": buy_line_reached and not cash_short,
                "buy_cash_blocked": buy_line_reached and cash_short,
                # 정해진 구간에 사는 1호 — 지정가 대신 현재가로 산다.
                "close_entry": bool(market_entry and not cash_short and not budget_short),
                # 다음 회차를 살 현금이 없다 — 한도 소진, 이 회차는 사지 않는다.
                "cash_short": cash_short,
                "budget_short": budget_short,
                "is_next": is_next,
            }
        )

    for row in rows:
        row["manual_orders"] = [
            order
            for order in ledger.manual_orders
            if (order["side"] == "buy" and row["is_next"]) or (order["side"] == "sell" and row["round"] == held_rounds)
        ]

    # 다음 회차 매수까지 남은 하락률(%) — 도달했으면 0 이상(+). 회차 소진이거나 1호(가격 기준 없이 정해진 구간에
    # 산다)면 None.
    next_buy_drop_pct = None
    next_row = next((r for r in rows if r["is_next"]), None)
    if (
        buy_allowed
        and next_row is not None
        and last_fill is not None
        and next_row["buy_limit"] is not None
        and close > 0
    ):
        next_buy_drop_pct = round((next_row["buy_limit"] / close - 1.0) * 100.0, 2)

    # 가장 가까운 매도 = 마지막(가장 싼) 회차 — 체결가가 가장 낮아 목표도 가장 먼저 닿는다.
    next_sell_round = None
    next_sell_rise_pct = None
    held_rows = [r for r in rows if r["held"] and r["sell_limit"] is not None and close > 0]
    if sell_allowed and held_rows:
        deepest = held_rows[-1]
        next_sell_round = deepest["round"]
        next_sell_rise_pct = round((deepest["sell_limit"] / close - 1.0) * 100.0, 2)

    return {
        "strategy_id": strategy_id,
        "label": name,
        "pool": pool,
        "instrument_kind": kind,
        "country": country,
        "exchange": exchange,
        "ticker": ticker,
        "config": {
            "trigger_pct": trigger_pct,
            "round_size": round_size,
            "rounds": max_rounds,
            "index_name": name,
            "mode": mode,
            "allowed_sides": allowed_sides,
        },
        "index": index_status,
        "cash": cash,
        "status": {
            "held_count": held_rounds,
            # 회차 수 0(대기) 전략은 1호도 사지 않는다.
            "waiting_first_entry": buy_allowed and held_rounds == 0 and max_rounds > 0,
            # 다음에 쓸 수 있는 판정 시각(한국시간, 진행 중이면 그 구간·이미 쓴 구간은 건너뜀)과 지금 신호를 낼 수
            # 있는지. 원장이 오늘 것이 아니면 시각을 모른다(None).
            "judge_time": f"{judge_at:%H:%M}" if judge_at is not None else None,
            "judge_at": judge_at.isoformat() if judge_at is not None else None,
            "judge_open": signal_open,
            "next_round": (held_rounds + 1) if buy_allowed and held_rounds < max_rounds else None,
            "next_ticker": ticker if buy_allowed and held_rounds < max_rounds else None,
            "next_name": name if buy_allowed and held_rounds < max_rounds else None,
            "last_buy_price": ladder.round_price(last_fill, country) if last_fill is not None else None,
            "next_buy_drop_pct": next_buy_drop_pct,
            "next_sell_round": next_sell_round,
            "next_sell_rise_pct": next_sell_rise_pct,
            # 매도가 먼저 닿아 있어 다음 회차 매수는 그 매도가 체결될 때까지 미룬다(신호는 한 번에 하나).
            "sell_pending": sell_pending,
            "held_quantity": quantity,
            # 증권사 계좌 평균단가(이동평균)와 현재가 대비 수익률 — 회차 체결가 기준 손익과 다를 수 있어 참고로 보여 준다.
            "average_price": ledger.average_price if quantity > 0 else None,
            "average_profit_pct": return_pct_from_avg_price(close, ledger.average_price) if quantity > 0 else None,
            **_realized_summary(ledger, market_date=session_trade_date(country, datetime.now(KST)).isoformat()),
            # 다음 회차를 살 현금이 없어 매수를 멈췄는지(한도 소진).
            "cash_short": bool(buy_allowed and next_row is not None and next_row["cash_short"]),
            # 보유 회차의 매입원가 합(종목 통화) — 코어 사고팔기의 실현 기준 초과분 계산에 쓴다.
            "held_cost": sum(lot.shares * lot.price for lot in regular_lots),
            # 판정 구간에 매수선에 닿았는데 현금만 모자라 신호를 못 낸 회차 — 코어 사고팔기 현금 보충 대상.
            "cash_blocked_buy": (
                {"round": next_row["round"], "quantity": next_row["quantity"], "amount": next_row["buy_amount"]}
                if next_row is not None and next_row["buy_cash_blocked"]
                else None
            ),
            # 다음 회차 한 번을 사는 데 드는 금액(종목 통화) — 매수가 막혔거나 회차가 다 찼으면 0.
            "next_buy_amount": (next_row["buy_amount"] if buy_allowed and next_row is not None else 0.0),
            "budget_short": bool(buy_allowed and next_row is not None and next_row["budget_short"]),
        },
        # 증권사에 걸린 우리 기록에 없는(수동) 미체결 주문 — 슬랙 주문을 막는 근거다.
        "manual_orders": list(ledger.manual_orders),
        # 이 현황의 체결 이력을 계산한 시각 — 화면이 기준 시점을 보여 준다.
        "ledger_at": ledger.computed_at,
        # 회차 번호가 재사용돼도 신호 이후의 정규 체결을 식별한다.
        "fill_events": [
            {
                "cursor": [trade.day, int(trade.order_no)],
                "buy": trade.buy,
                "quantity": trade.shares,
            }
            for trade in ledger.trades
            if trade.order_no is not None
        ],
        "rounds": rows,
    }


def _tickers_by_account(strategies: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """전략 종목을 운용 계좌(계좌 ID)별로 모은다 — 증권사 조회는 계좌당 한 벌이다."""
    grouped: dict[str, set[str]] = {}
    for entry in strategies.values():
        grouped.setdefault(entry["account_id"], set()).add(entry["ticker"])
    return {account_id: sorted(tickers) for account_id, tickers in grouped.items()}


def refresh_all_ledgers() -> dict[str, str]:
    """모든 전략의 회차 원장을 증권사에서 새로 계산해 저장한다 — 사고팔기 알림 배치가 돈다.

    실패한 것은 (``계좌ID:티커`` → 이유)다. 계좌 하나의 연동 오류가 다른 계좌를 막지 않는다.
    """
    from services.broker_api_service import BrokerApiError

    started_at = datetime.now(KST).isoformat()
    strategies = load_settings()["strategies"]
    failed: dict[str, str] = {}
    for account_id, tickers in _tickers_by_account(strategies).items():
        try:
            ledgers = refresh_ledgers(account_id, tickers)
        except BrokerApiError as error:
            failed.update({f"{account_id}:{ticker}": str(error) for ticker in tickers})
            continue
        for ticker, ledger in ledgers.items():
            if isinstance(ledger, LedgerError):
                failed[f"{account_id}:{ticker}"] = str(ledger)
        forget_ledgers(account_id, tickers, before=started_at)
    return failed


def _failed_view(
    strategy_id: str, entry: dict[str, Any], error: LedgerError | str, country: str | None
) -> dict[str, Any]:
    """운용 현황을 만들 수 없는 전략 — 회차 표 없이 이유만 담는다(다른 전략은 그대로 본다).

    가격 출처 풀이 사라져 국가를 모르면(`country` 가 None) 저장된 종목명을 그대로 보인다.
    """
    name = str(entry["name"])
    label = name if country is None else trade_display_name(str(entry["ticker"]), name, country)
    return {
        "strategy_id": strategy_id,
        "label": label,
        "pool": str(entry["pool"]),
        "ticker": str(entry["ticker"]),
        "config": {
            "trigger_pct": entry["trigger_pct"],
            "round_size": entry["round_size"],
            "rounds": entry["rounds"],
            "index_name": label,
            "mode": entry["mode"],
            "allowed_sides": trade_allowed_sides(entry["mode"]),
        },
        "error": str(error),
        "rounds": [],
    }


def _account_ledgers(
    tickers_by_account: dict[str, list[str]], *, fresh: bool
) -> dict[str, dict[str, Ledger | LedgerError] | str]:
    """계좌별 회차 원장 — 증권사 연동이 없거나 조회에 실패한 계좌는 원장 대신 이유(문자열)다(그 계좌 전략만 실패로 본다).

    저장본 읽기(``fresh`` 거짓)는 증권사를 부르지 않지만, 연동이 없는 계좌는 같은 이유로 실패로 보여 준다.
    """
    from services.broker_api_service import BrokerApiError
    from services.broker_trade_service import require_trade_account
    from services.meritz_api_service import MeritzTokenExpiredError

    load = refresh_ledgers if fresh else read_ledgers
    ledgers: dict[str, dict[str, Ledger | LedgerError] | str] = {}
    for account_id, tickers in tickers_by_account.items():
        try:
            require_trade_account(account_id)
            ledgers[account_id] = load(account_id, tickers)
        except BrokerApiError as error:
            if fresh and isinstance(error, MeritzTokenExpiredError):
                raise
            ledgers[account_id] = str(error)
    return ledgers


def _build_views(
    strategies: dict[str, dict[str, Any]], *, fresh: bool, include_trade_history: bool
) -> list[dict[str, Any]]:
    """전략들의 운용 현황 — 전략마다 고른 운용 계좌의 회차 원장으로 만든다.

    ``fresh`` 가 참이면 원장을 증권사에서 새로 계산해 저장하고(느리다), 아니면 배치가 저장해 둔 것을 읽는다.

    증권사 연동이 없거나 회차 원장을 못 만든 전략은 `error` 만 담은 항목으로 돌려준다(`_failed_view`)
    — 한 전략의 문제가 다른 전략을 막지 않는다.
    """
    tickers_by_account = _tickers_by_account(strategies)
    ledgers = _account_ledgers(tickers_by_account, fresh=fresh)
    pool_countries = _pool_countries(TRADE_COUNTRIES)
    account_countries = {
        entry["account_id"]: pool_countries[entry["pool"]]
        for entry in strategies.values()
        if entry["pool"] in pool_countries
    }
    states = {
        account_id: load_trade_account_state(account_id, account_countries[account_id])
        for account_id, account_ledgers in ledgers.items()
        if not isinstance(account_ledgers, str) and account_id in account_countries
    }
    from utils.account_settings_store import load_account_docs
    from utils.strategy_trade_orders import read_trade_history_orders

    account_docs = {doc["account_id"]: doc for doc in load_account_docs()}
    active_pools = _eligible_pool_kinds(TRADE_COUNTRIES) if strategies else {}
    source_tickers = {
        pool: _pool_tickers(pool, active_pools[pool], pool_countries[pool])
        for pool in {entry["pool"] for entry in strategies.values()} & active_pools.keys()
    }
    views: list[dict[str, Any]] = []
    cached_days_by_account: dict[tuple[str, date], dict[date, list[dict[str, Any]]]] = {}
    history_orders_by_account: dict[tuple[str, date], list[dict[str, Any]]] = {}
    for sid, entry in strategies.items():
        account_id = entry["account_id"]
        account = account_docs[account_id]
        account_ledgers = ledgers[account_id]
        country = pool_countries.get(entry["pool"])
        if entry["ticker"] not in source_tickers.get(entry["pool"], {}):
            view = _failed_view(
                sid, entry, f"가격 출처 '{entry['pool']}'에 종목이 없습니다. 종목을 다시 선택하세요.", country
            )
        elif isinstance(account_ledgers, str):
            view = _failed_view(sid, entry, account_ledgers, country)
        elif isinstance(ledger := account_ledgers[entry["ticker"]], LedgerError):
            view = _failed_view(sid, entry, ledger, country)
        else:
            state = states[account_id]
            try:
                view = _build_strategy_view(
                    sid,
                    entry,
                    state["closes"],
                    ledger,
                    state["cash"],
                    kind=active_pools[entry["pool"]],
                    country=pool_countries[entry["pool"]],
                )
                if include_trade_history:
                    cache_key = (account_id, ledger.as_of)
                    if cache_key not in cached_days_by_account:
                        # 계좌의 종목들 중 가장 이른 이력 시작일부터 한 번에 읽는다.
                        start = min(
                            history_start(item)
                            for item in account_ledgers.values()
                            if isinstance(item, Ledger) and item.as_of == ledger.as_of
                        )
                        cached_days_by_account[cache_key] = read_cached_trade_days(account_id, start, ledger.as_of)
                        history_orders_by_account[cache_key] = read_trade_history_orders(
                            account_id, start, ledger.as_of
                        )
                    orders = [
                        order for order in history_orders_by_account[cache_key] if order["ticker"] == view["ticker"]
                    ]
                    _attach_trade_history(view, ledger, cached_days_by_account[cache_key], orders)
            except (RuntimeError, ValueError) as error:
                view = _failed_view(sid, entry, str(error), country)
        # 운용 계좌 — 화면 카드 머리·슬랙 문구·주문 계좌가 이것을 쓴다.
        views.append({**view, "account_id": account_id, "account_name": str(account.get("name") or account_id)})
    return views


def load_views_where(keep: Callable[[dict[str, Any]], bool], *, fresh: bool) -> dict[str, Any]:
    """``keep(전략 설정)`` 이 참인 전략들의 운용 현황 — 알림·주문용. ``fresh`` 는 `_build_views` 와 같다.

    회차 원장을 못 만든 전략은 `strategies` 에서 빼고 `errors`(전략 id → 이유)에 담는다 — 그 전략만 건너뛴다.
    """
    views = _build_views(
        {
            sid: entry
            for sid, entry in load_settings()["strategies"].items()
            if entry["mode"] != TRADE_MODE_DISABLED and keep(entry)
        },
        fresh=fresh,
        include_trade_history=False,
    )
    return {
        "strategies": [view for view in views if "error" not in view],
        "errors": {view["strategy_id"]: view["error"] for view in views if "error" in view},
    }


def withdrawal_level(strategy: dict[str, Any], side: str, round_no: int | None) -> float | None:
    """회차의 신호 회수 기준가 — 매수는 앞 보유 회차, 매도는 그 보유 회차의 체결가가 기준이다.

    기준 체결가가 없으면(앞 회차가 없는 1호 매수, 이미 정리된 회차) None.
    """
    if round_no is None:
        return None
    gap_pct = strategy["config"]["trigger_pct"]
    base_round = round_no - 1 if side == "buy" else round_no
    row = next((r for r in strategy["rounds"] if r["round"] == base_round and r["held"]), None)
    return None if row is None else ladder.withdrawal_price(row["fill_price"], gap_pct, buy=side == "buy")


def load_strategy_view(strategy_id: str, *, fresh: bool) -> dict[str, Any] | None:
    """단일 전략(``strategy_id``)의 운용 현황만 계산한다 — 확인창·단건 주문 시 다른 종목 조회를 건너뛴다."""
    entry = load_settings()["strategies"].get(strategy_id)
    if entry is None:
        return None
    if entry["mode"] == TRADE_MODE_DISABLED:
        return {"error": f"{entry['name']}({entry['ticker']}) 전략이 정지 상태입니다."}
    view = _build_views({strategy_id: entry}, fresh=fresh, include_trade_history=False)[0]
    if "error" in view:
        return {"error": view["error"]}
    return view


def _ordered_strategies(strategies: dict[str, dict[str, Any]], account_id: str) -> list[tuple[str, dict[str, Any]]]:
    """그 계좌의 사고팔기 전략을 화면 순서대로 — 순서를 저장한 적 없는 전략끼리는 문서 순서를 유지한다."""
    mine = [(sid, entry) for sid, entry in strategies.items() if entry["account_id"] == account_id]
    return sorted(mine, key=lambda item: (item[1]["sort_order"] is None, item[1]["sort_order"]))


def trade_tickers(account_id: str) -> list[str]:
    """그 계좌에 사고팔기 전략으로 등록된 종목(사고팔기 화면 순서) — 합성은 이 종목을 사고팔지 않는다."""
    return [entry["ticker"] for _, entry in _ordered_strategies(load_settings()["strategies"], account_id)]


def strategy_entry(strategy_id: str) -> dict[str, Any]:
    """저장된 전략 설정 하나 — 없으면 에러."""
    entry = load_settings()["strategies"].get(strategy_id)
    if entry is None:
        raise ValueError(f"'{strategy_id}' 사고팔기 전략이 없습니다.")
    return entry


def _trade_account_docs() -> list[dict[str, Any]]:
    """계좌 설정에서 사고팔기를 켠 운영 계좌 — 켤 때 증권사 API 연동·국가(`TRADE_COUNTRIES`)를 검증한다."""
    from utils.account_settings_store import load_live_account_docs

    return [doc for doc in load_live_account_docs() if doc.get("trade_enabled")]


def _strategy_metrics(
    entries: dict[str, dict[str, Any]], country: str, live_prices: dict[str, float] | None = None
) -> dict[str, dict[str, Any]]:
    """같은 국가 전략들의 고점·MDD·평균 일간 변동폭을 전략별로 계산한다.

    확정 봉(`bar_anchor` 까지, 진행 중인 세션 제외)의 최근 `METRIC_WINDOW_MONTHS`(12개월) MDD 를 종목풀 순위(`single_stock_backtest_stats`)와
    동일한 방식으로 계산한다. 기준 기간보다 짧으면 `mdd_partial` 로 표시하며, 종가가 2개 미만이면 비운다(None).
    """
    from core.strategy.momentum.signals import latest_average_daily_move_pct
    from core.strategy.scoring import drawdown_from_high_pct
    from utils.cache_utils import load_cached_close_series_bulk_with_fallback
    from utils.data_loader import get_latest_trading_day
    from utils.effective_prices import bar_anchor
    from utils.perf_metrics import single_stock_backtest_stats
    from utils.rankings import slice_close_series_to_date

    sids_by_pool: dict[str, list[str]] = defaultdict(list)
    for sid, entry in entries.items():
        sids_by_pool[entry["pool"]].append(sid)
    latest_day = get_latest_trading_day(country).normalize()
    last_bar = bar_anchor(country)
    metrics: dict[str, dict[str, Any]] = {}
    for pool, sids in sids_by_pool.items():
        closes = load_cached_close_series_bulk_with_fallback(pool, sorted({entries[sid]["ticker"] for sid in sids}))
        for sid in sids:
            entry = entries[sid]
            ticker = entry["ticker"]
            close = slice_close_series_to_date(closes.get(ticker), latest_day)
            confirmed = close.loc[:last_bar].dropna() if close is not None else None
            live_price = live_prices.get(ticker) if live_prices else None
            high_drawdown_pct = (
                drawdown_from_high_pct(confirmed, live_price, window_months=METRIC_WINDOW_MONTHS)
                if confirmed is not None and not confirmed.empty
                else None
            )
            if confirmed is not None and len(confirmed) >= 2:
                stats = single_stock_backtest_stats(confirmed, METRIC_WINDOW_MONTHS)
                mdd_pct = float(stats["mdd"])
                mdd_partial = bool(stats["is_partial"])
            else:
                mdd_pct = None
                mdd_partial = False
            metrics[sid] = {
                "mdd_pct": mdd_pct,
                "high_drawdown_pct": round(high_drawdown_pct, 2) if high_drawdown_pct is not None else None,
                "average_daily_move_pct": latest_average_daily_move_pct(confirmed),
                "mdd_partial": mdd_partial,
            }
    return metrics


def _config_quotes(mine: dict[str, dict[str, Any]], country: str | None) -> dict[str, dict[str, Any]]:
    """편집 표의 현재가·일간 등락률과 고점·MDD·평균 일간 변동폭을 구성한다."""
    if country is None or not mine:
        return {}
    from services.price_service import get_realtime_snapshot

    snapshot = get_realtime_snapshot(country, sorted({entry["ticker"] for entry in mine.values()}))
    live_prices = {
        ticker: float(quote["nowVal"])
        for ticker, quote in snapshot.items()
        if isinstance(quote, dict) and isinstance(quote.get("nowVal"), (int, float)) and float(quote["nowVal"]) > 0
    }
    metrics = _strategy_metrics(mine, country, live_prices=live_prices)
    quotes = {}
    for sid, metric in metrics.items():
        ticker = mine[sid]["ticker"]
        quote = snapshot.get(ticker)
        quotes[ticker] = {
            "price": quote.get("nowVal") if isinstance(quote, dict) else None,
            "change_pct": quote.get("changeRate") if isinstance(quote, dict) else None,
            **metric,
        }
    return quotes


def _view_krw_rate(country: str | None) -> float | None:
    """편집 표의 회차수량 컬럼용 종목 통화→원 환율 — 못 받으면 None 으로 두어 컬럼을 빈 값으로 보인다."""
    if country is None:
        return None
    try:
        return krw_rate(country)
    except Exception:
        logger.warning("사고팔기 환율 조회 실패 — 회차수량을 표시하지 않습니다", exc_info=True)
        return None


def account_trade_views(account_id: str) -> list[dict[str, Any]]:
    """한 계좌의 사고팔기 전략 전부(꺼진 전략 포함)의 운용 현황 — 계좌 단위 현금 계산용.

    꺼진 전략도 보유는 계좌에 남아 있으므로 뺀다면 사고팔기 몫이 줄어든다. 회차 원장을 못 만든 전략은
    `error` 만 담긴 항목으로 온다 — 호출부가 계산을 멈출지 정한다.
    """
    return _build_views(
        {sid: entry for sid, entry in load_settings()["strategies"].items() if entry["account_id"] == account_id},
        fresh=False,
        include_trade_history=False,
    )


def load_strategy_trade_view(account_id: str | None) -> dict[str, Any]:
    """화면용 — 사고팔기 계좌 목록과, 고른 계좌의 슬랙 스위치·전략 설정·운용 현황.

    ``account_id`` 가 None 이면 첫 계좌를 보여준다. 운영할 수 있는 계좌가 없으면 ``account_id`` 는 None 이다.
    """
    docs = _trade_account_docs()
    if account_id is not None and account_id not in {doc["account_id"] for doc in docs}:
        raise ValueError(f"'{account_id}' 는 사고팔기를 켠 계좌가 아닙니다(계좌 설정에서 사고팔기를 켜세요).")
    selected = account_id if account_id is not None else (docs[0]["account_id"] if docs else None)
    country = next((str(doc["country_code"]).strip().lower() for doc in docs if doc["account_id"] == selected), None)
    settings = load_settings()
    # 아직 한 번도 저장하지 않은 계좌는 슬랙 스위치가 꺼진 상태로 보인다(저장하면 생긴다).
    account = settings["accounts"].get(selected or "", {"slack_enabled": False})
    configs = _ordered_strategies(settings["strategies"], selected or "")
    mine = dict(configs)
    from utils.pool_strategy_use import pool_options

    pools = _eligible_pool_kinds((country,)) if selected is not None and country is not None else {}
    options = _ticker_options(pools, country) if country is not None else {}
    quotes = _config_quotes(mine, country)
    from utils.stock_memo_store import get_stock_memos

    return {
        "account_options": [
            {
                "account_id": item["account_id"],
                "name": item.get("name"),
                "icon": item.get("icon"),
                "order": item.get("order"),
                "country_code": str(item["country_code"]).strip().lower(),
            }
            for item in docs
        ],
        "account_id": selected,
        "country_code": country,
        "market_date": session_trade_date(country, datetime.now(KST)).isoformat() if country is not None else None,
        "slack_enabled": account["slack_enabled"],
        "groups": _normalize_trade_groups(account.get("groups", [])),
        "pool_options": pool_options(list(pools)),
        "ticker_options": [options[ticker] for ticker in sorted(options)],
        "default_round_size": DEFAULT_ROUND_SIZE,
        "mode_options": list(TRADE_MODE_OPTIONS),
        "pct_min": PCT_MIN,
        "pct_max": PCT_MAX,
        "rounds_min": ROUNDS_MIN,
        "rounds_max": ROUNDS_MAX,
        "krw_rate": _view_krw_rate(country),
        # 편집 표의 행 — 저장된 전략 설정 그대로.
        "configs": [
            {
                "strategy_id": sid,
                "pool": entry["pool"],
                "ticker": entry["ticker"],
                "name": entry["name"],
                "trigger_pct": entry["trigger_pct"],
                "round_size": entry["round_size"],
                "rounds": entry["rounds"],
                "mode": entry["mode"],
                "price": quotes.get(entry["ticker"], {}).get("price"),
                "change_pct": quotes.get(entry["ticker"], {}).get("change_pct"),
                "mdd_pct": quotes.get(entry["ticker"], {}).get("mdd_pct"),
                "high_drawdown_pct": quotes.get(entry["ticker"], {}).get("high_drawdown_pct"),
                "average_daily_move_pct": quotes.get(entry["ticker"], {}).get("average_daily_move_pct"),
                "mdd_partial": quotes.get(entry["ticker"], {}).get("mdd_partial"),
            }
            for sid, entry in configs
        ],
        "strategies": _build_views(mine, fresh=False, include_trade_history=True),
        # 종목 메모(티커 → 메모) — 저장된 전략과 새로 고를 수 있는 종목 모두. 메모가 없는 종목은 빠진다.
        "memos": get_stock_memos([*options, *(entry["ticker"] for entry in mine.values())]),
    }
