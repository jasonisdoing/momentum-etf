"""사고팔기 회차 원장 — 증권사 체결을 재생해 보유 회차별 실제 체결가·산 날짜·출처를 구한다.

계좌 평균단가에서 1호가를 거꾸로 계산하지 않는다. 사다리의 1호가는 1호를 실제로 산 체결가이고,
그 값은 증권사 일별 주문 조회의 체결을 처음부터 재생해 얻는다. 슬랙 신호 주문이든 증권사 직접 거래의 수동 주문이든
같은 조회에 나오므로 구분 없이 반영하고, 출처만 우리 주문 기록과 대조해 붙인다.

- 보유 수량은 증권사 잔고(실시간)가 정한다. 재생의 출발점은 둘 중 하나다.
  1. **기준점**(`strategy_trade_ledger_anchors`) — 마지막으로 확정한 전 거래일 마감 기준 회차(로트). 그 다음 날부터의
     체결만 더한다. 한 번 확정한 회차는 산 지 오래돼도 체결가가 이어진다. 재생 결과가 잔고와 다르면 기준점을 버리고 2로 간다.
  2. **최근 `LOOKBACK_DAYS` 일** — 그 전의 보유(`잔고 − 기간 순매수`)를 체결가를 모르는 기초분으로 맨 아래에 두고 재생한다.
     기초분이 남으면 이전 날짜의 연속된 저장 캐시를 거슬러 보유가 0이던 시점부터 복구한다. 캐시가 끊기면 오류다.
  재생 결과가 잔고와 다르면 평균단가로 대신하지 않고 `LedgerError` 로 알린다.
- 재생은 주식 단위다. 모든 매수는 체결가 내림차순(비싼 것=1호, 가장 싼 것=마지막 회차)으로 두고,
  매도는 항상 가장 싼 보유 로트(맨 뒤)부터 뺀다. 회차는 원주문(정정 포함) 단위 매수 로트 하나다.
- 지난 날짜의 조회 결과는 바뀌지 않아 DB(`strategy_trade_day_fills`)에 한 번만 받아 둔다. 오늘은 매번 조회한다.
- 계산은 증권사를 여러 번 불러 느리다(약 8초). 사고팔기 알림 배치가 `refresh_ledgers` 로 계산해 DB(`strategy_trade_ledgers`)에
  저장하고, 화면은 `read_ledgers` 로 저장된 값만 읽는다. 주문 직전 확인만 그 순간 다시 계산한다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from math import isfinite
from typing import Any
from zoneinfo import ZoneInfo

from pymongo.errors import DuplicateKeyError

from services.broker_api_service import BrokerApiError
from services.broker_trade_service import account_country, fetch_order_balance, list_day_orders, list_order_states
from utils.db_manager import get_db_connection
from utils.strategy_trade_market import session_trade_date

KST = ZoneInfo("Asia/Seoul")
COLLECTION = "strategy_trade_day_fills"
SNAPSHOT_COLLECTION = "strategy_trade_ledgers"
ANCHOR_COLLECTION = "strategy_trade_ledger_anchors"
#: 우리 기록에 없는(증권사 앱) 주문을 배치가 처음 본 시각 — 증권사 주문 목록에 주문 시각이 없어 대신 쓴다.
SEEN_COLLECTION = "strategy_trade_order_seen"
#: 처음 본 시각 보관 기간(초) — 판정은 그날 주문만 본다.
_SEEN_RETENTION_SECONDS = 7 * 24 * 60 * 60
#: 기준점이 없을 때 우선 조회하는 기간(달력일). 이전 보유 복구에는 저장된 체결 캐시만 쓴다.
LOOKBACK_DAYS = 30
#: 매도 체결에 실현손익(`Trade.realized`)을 기록하기 시작한 날(YYYY-MM-DD) — 이 날 이전 체결은 값이 없어 집계하지 않는다.
REALIZED_RECORDED_SINCE = "2026-11-12"
#: 기간 전 보유(체결가 모름)를 담는 로트의 출처 — 재생 뒤 남아 있으면 확정할 수 없다.
_SOURCE_UNKNOWN = "unknown"

# 체결 출처 — 화면 표시는 AUTO(auto)·CONFIRMED(confirmed)·MANUAL(manual_order·api)·HTS(hts).
SOURCE_AUTO = "auto"  # 「자동」 켠 전략이 신호와 함께 바로 낸 주문
SOURCE_CONFIRMED = "confirmed"  # 자동 신호를 사람이 승인해 실행한 주문
SOURCE_MANUAL_ORDER = "manual_order"  # 화면에서 사용자가 확인한 뒤 바로 실행한 수동 주문
SOURCE_API = "api"  # 회차 없이 앱의 API 주문 모달로 낸 주문
SOURCE_HTS = "hts"  # 앱 주문 기록이 없는 체결(증권사 직접 주문)
#: 신호 스레드로 낸 주문의 출처 — 회차 매도로 본다.
SIGNAL_SOURCES = (SOURCE_AUTO, SOURCE_CONFIRMED, SOURCE_MANUAL_ORDER)

#: 캐시·재생에 필요한 체결 행의 필드.
_FILL_FIELDS = ("order_no", "ticker", "side_label", "filled_quantity", "average_fill_price")


class LedgerError(ValueError):
    """체결 이력으로 보유 회차를 맞출 수 없다 — 평균단가로 짐작해 대신하지 않고 이유를 알린다."""


@dataclass(frozen=True)
class Trade:
    """체결 한 건(주문 단위) — 같은 주문의 평균 체결가·체결 수량."""

    day: str
    buy: bool
    shares: int
    price: float
    source: str
    order_no: str | None
    #: 매도 체결의 실현손익(종목 통화, 수수료·세금 제외) — 팔린 로트의 체결가와 비교한다. 매수이거나
    #: 체결가를 모르는 기초분을 판 경우, 이 필드가 생기기 전에 저장된 체결은 None(모름)이다.
    realized: float | None = None


@dataclass(frozen=True)
class Lot:
    shares: int
    price: float
    day: str
    source: str


@dataclass(frozen=True)
class Ledger:
    quantity: int
    lots: tuple[Lot, ...]
    #: 재생한 체결(시간순) — 기준점 또는 최근 기간부터다.
    trades: tuple[Trade, ...]
    #: 증권사의 활성 주문 중 활성 API 기록으로 관리되지 않는 주문 — 출처·구분·가격·남은 수량.
    manual_orders: tuple[dict[str, Any], ...]
    #: 이 원장을 계산한 시각(KST ISO) — 화면이 어느 시점 기준인지 보여 준다.
    computed_at: str
    #: 계좌 국가(kor·us)와 그 시장의 계산일(YYYY-MM-DD) — 체결 조회의 날짜가 시장 현지 날짜라서 따로 둔다.
    country: str
    market_date: str
    #: 증권사 계좌의 평균단가(이동평균) — 회차별 체결가와 달리 보유 전체의 평균이라 화면이 참고로 나란히 보여 준다.
    average_price: float
    #: 오늘(`market_date` 세션) 이 종목에 낸 주문의 시각(KST ISO, 증권사 앱 주문 포함·거부 제외) — 판정 구간을 이미
    #: 썼는지 가린다(`strategy_trade_config.JUDGE_WINDOWS`).
    order_times: tuple[str, ...]

    @property
    def as_of(self) -> date:
        return date.fromisoformat(self.market_date)


def _skips_weekend(country: str, day: date) -> bool:
    """주말에 주문이 없는 시장인지 — 국장만 주말 조회를 건너뛴다(미장은 일요일 저녁 데이장이 있어 날짜로 거르지 않는다)."""
    return country == "kor" and day.weekday() >= 5


def is_buy(row: dict[str, Any]) -> bool:
    if "매수" in row["side_label"]:
        return True
    if "매도" in row["side_label"]:
        return False
    raise BrokerApiError(f"알 수 없는 주문 구분입니다: {row['side_label']}")


def _signed(row: dict[str, Any]) -> int:
    return row["filled_quantity"] if is_buy(row) else -row["filled_quantity"]


def _cache():
    db = get_db_connection()
    if db is None:
        raise RuntimeError("MongoDB 연결에 실패했습니다.")
    return db[COLLECTION]


def _filled(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{field: row[field] for field in _FILL_FIELDS} for row in rows if row["filled_quantity"] > 0]


def _past_fills(account_id: str, day: date) -> list[dict[str, Any]]:
    """지난 날짜의 체결 행 — 한 번 받으면 DB 에 두고 다시 부르지 않는다(주말은 주문이 없다)."""
    if _skips_weekend(account_country(account_id), day):
        return []
    key = f"{account_id}:{day:%Y%m%d}"
    cache = _cache()
    stored = cache.find_one({"_id": key})
    if stored is not None:
        return stored["rows"]
    rows = _filled(list_day_orders(account_id, f"{day:%Y%m%d}"))
    cache.replace_one({"_id": key}, {"_id": key, "account_id": account_id, "rows": rows}, upsert=True)
    return rows


def _day_trades(rows: list[dict[str, Any]], ticker: str, day: date, sources: dict[tuple[str, str], str]) -> list[Trade]:
    """그날 그 종목의 체결 — 주문번호 순(같은 날 안의 순서)."""
    trades: list[tuple[int, Trade]] = []
    for row in rows:
        if row["ticker"] != ticker:
            continue
        source = sources.get((f"{day:%Y%m%d}", row["order_no"])) or SOURCE_HTS
        trade = Trade(
            day.isoformat(),
            is_buy(row),
            row["filled_quantity"],
            row["average_fill_price"],
            source,
            row["order_no"],
        )
        trades.append((int(row["order_no"]), trade))
    return [trade for _, trade in sorted(trades, key=lambda item: item[0])]


def history_start(ledger: Ledger) -> date:
    """화면 이력의 시작일 — 최근 `LOOKBACK_DAYS` 일, 지금 보유 중 가장 먼저 산 날(지금 사이클 1호)이 더 이르면 그날부터."""
    window = ledger.as_of - timedelta(days=LOOKBACK_DAYS)
    return min([window, *(date.fromisoformat(lot.day) for lot in ledger.lots)])


def read_cached_trade_days(account_id: str, start: date, as_of: date) -> dict[date, list[dict[str, Any]]]:
    """화면 이력에 쓸 일별 체결 캐시를 ``start`` 부터 ``as_of`` 전날까지 읽는다."""
    prefix = f"{account_id}:"
    days = _cache().find({"_id": {"$gte": f"{prefix}{start:%Y%m%d}", "$lt": f"{prefix}{as_of:%Y%m%d}"}})
    return {date.fromisoformat(doc["_id"].removeprefix(prefix)): doc["rows"] for doc in days}


def recent_trades(
    ledger: Ledger,
    ticker: str,
    cached_days: dict[date, list[dict[str, Any]]],
    sources: dict[tuple[str, str], str],
) -> list[Trade]:
    """`history_start` 부터의 체결(오래된 순) — 원장 체결 앞에 일별 캐시의 과거 체결을 이어 붙인다.

    사이클(보유가 비는 시점)로 자르지 않는다. 캐시가 비거나 창 이전 보유를 넘어서는 체결이 나오면 그 이전으로 넘어가지 않는다.
    """
    start = history_start(ledger)
    start_iso = start.isoformat()
    trades = tuple(trade for trade in ledger.trades if trade.day >= start_iso)
    day = (date.fromisoformat(trades[0].day) if trades else ledger.as_of) - timedelta(days=1)
    opening = ledger.quantity - sum(trade.shares if trade.buy else -trade.shares for trade in trades)
    past: list[Trade] = []
    while day >= start:
        if not _skips_weekend(ledger.country, day):
            rows = cached_days.get(day)
            if rows is None:
                break
            day_trades = _day_trades(rows, ticker, day, sources)
            reversed_trades = list(reversed(day_trades))
            for trade in reversed_trades:
                opening += -trade.shares if trade.buy else trade.shares
                if opening < 0:
                    break
                past.append(trade)
            if opening < 0:
                break
        day -= timedelta(days=1)
    return [*reversed(past), *trades]


@dataclass
class TradeLayout:
    """원장 재생으로 확인한 매도 대상·매수 회차·현재 남은 매수 로트."""

    sold_lots: list[list[tuple[int | None, int]]]
    buy_rounds: dict[int, int]
    held_buys: list[tuple[int | None, Lot]]


def _insert_index(lots: list[Lot], price: float) -> int:
    """체결가 내림차순 위치 — 기초분(`_SOURCE_UNKNOWN`)은 맨 앞에 두고, 같은 가격은 나중 체결을 뒤에 둔다."""
    for idx, lot in enumerate(lots):
        if lot.source != _SOURCE_UNKNOWN and price > lot.price:
            return idx
    return len(lots)


def _lot_from_doc(raw: dict[str, Any]) -> Lot:
    return Lot(shares=int(raw["shares"]), price=float(raw["price"]), day=str(raw["day"]), source=str(raw["source"]))


def _trade_from_doc(raw: dict[str, Any]) -> Trade:
    return Trade(
        day=str(raw["day"]),
        buy=bool(raw["buy"]),
        shares=int(raw["shares"]),
        price=float(raw["price"]),
        source=str(raw["source"]),
        order_no=raw.get("order_no"),
        realized=raw.get("realized"),
    )


def _replay(
    lots: list[Lot],
    trades: list[Trade],
    recorded: list[Trade] | None = None,
    layout: TradeLayout | None = None,
) -> list[Lot]:
    """실제 체결을 순서대로 반영한다 — 보유 로트는 가격 내림차순이며 매도는 가장 싼 로트부터 차감한다.

    ``layout`` 을 주면 체결 연결과 회차를 같은 재생 과정에서 수집한다. 초기 보유의 회차 수는 추정하지 않는다.
    """
    lots = list(lots)
    # 로트마다 그 로트를 만든 매수 체결의 순번 — 처음 받은 로트는 None. `lots` 와 같은 순서로 움직인다.
    origins: list[int | None] = [None] * len(lots)
    for index, trade in enumerate(trades):
        taken: list[tuple[int | None, int]] = []
        if trade.buy:
            pos = _insert_index(lots, trade.price)
            lots.insert(pos, Lot(trade.shares, trade.price, trade.day, trade.source))
            origins.insert(pos, index)
            if layout is not None:
                layout.buy_rounds[index] = sum(lot.source != _SOURCE_UNKNOWN for lot in lots[: pos + 1])
        remaining = 0 if trade.buy else trade.shares
        realized: float | None = None if trade.buy else 0.0
        while remaining > 0:
            if not lots:
                raise LedgerError(f"{trade.day} 매도가 대상 보유 수량을 넘습니다 — 체결 이력을 확인하세요.")
            top = lots[-1]
            origin = origins[-1]
            take = min(remaining, top.shares)
            if top.source == _SOURCE_UNKNOWN:
                realized = None
            elif realized is not None:
                realized += take * (trade.price - top.price)
            taken.append((origin, take))
            if take == top.shares:
                lots.pop()
                origins.pop()
            else:
                lots[-1] = replace(top, shares=top.shares - take)
            remaining -= take
        if recorded is not None:
            recorded.append(replace(trade, realized=realized))
        if layout is not None:
            layout.sold_lots.append(taken)
    if layout is not None:
        layout.held_buys = list(zip(origins, lots, strict=True))
    return lots


def trade_layout(trades: list[Trade], opening: int) -> TradeLayout:
    """체결 연결·회차·남은 매수를 원장과 같은 재생으로 확인한다.

    ``opening`` 은 목록 처음 체결 직전 보유 수량이다. 이 기초분이 있으면 매수 회차는 완전한 사이클부터만 사용한다.
    """
    layout = TradeLayout([], {}, [])
    _replay([Lot(opening, 0.0, "", _SOURCE_UNKNOWN)] if opening else [], trades, None, layout)
    return layout


def _anchor_lots(rows: list[dict[str, Any]]) -> list[Lot]:
    """기준점·저장본 로트를 기초분 우선 + 체결가 내림차순으로 정렬한다."""
    lots: list[Lot] = []
    for row in rows:
        lot = _lot_from_doc(row)
        if lot.source == _SOURCE_UNKNOWN:
            unknown_end = sum(1 for item in lots if item.source == _SOURCE_UNKNOWN)
            lots.insert(unknown_end, lot)
        else:
            lots.insert(_insert_index(lots, lot.price), lot)
    return lots


def _require_held(lots: list[Lot], quantity: int) -> None:
    held = sum(lot.shares for lot in lots)
    if held != quantity:
        raise LedgerError(f"체결 이력의 보유 {held:,}주가 증권사 잔고 {quantity:,}주와 다릅니다.")


class _History:
    """한 계좌의 날짜별 체결 — 지난 날짜는 캐시(`_past_fills`), 오늘은 이번 조회 결과."""

    def __init__(self, account_id: str, today: date, today_fills: list[dict[str, Any]], sources: dict) -> None:
        self.account_id, self.today, self.today_fills, self.sources = account_id, today, today_fills, sources

    def trades(self, ticker: str, start: date) -> tuple[list[Trade], list[Trade]]:
        """``start`` 부터 어제까지의 체결과 오늘 체결 — 시간순."""
        past: list[Trade] = []
        day = start
        while day < self.today:
            past.extend(_day_trades(_past_fills(self.account_id, day), ticker, day, self.sources))
            day += timedelta(days=1)
        return past, _day_trades(self.today_fills, ticker, self.today, self.sources)


def _from_anchor(
    anchor: dict[str, Any], history: _History, ticker: str, quantity: int
) -> tuple[list[Trade], list[Lot]]:
    """기준점(전 거래일 마감 로트)에서 이어 재생한다 → (체결, 어제 마감 로트). 잔고와 다르면 LedgerError."""
    past, today = history.trades(ticker, date.fromisoformat(anchor["as_of"]) + timedelta(days=1))
    recorded: list[Trade] = []
    closing = _replay(_anchor_lots(anchor["lots"]), past, recorded)
    _require_held(_replay(closing, today), quantity)
    return recorded + today, closing


def _from_window(history: _History, ticker: str, quantity: int) -> tuple[list[Trade], list[Lot]]:
    """최근 기간을 재생한다 — 기간 전 보유는 체결가를 모르는 기초분으로 맨 아래에 둔다.

    → (체결, 어제 마감 로트). 기초분이 남으면 이전 저장 캐시로 보유 시작점을 복구한다.
    """
    past, today = history.trades(ticker, history.today - timedelta(days=LOOKBACK_DAYS))
    base = quantity - sum(trade.shares if trade.buy else -trade.shares for trade in past + today)
    if base < 0:
        raise LedgerError(
            f"최근 {LOOKBACK_DAYS}일 순매수가 증권사 잔고 {quantity:,}주보다 많습니다 — 체결 이력이 맞지 않습니다."
        )
    recorded: list[Trade] = []
    try:
        closing = _replay([Lot(base, 0.0, "", _SOURCE_UNKNOWN)] if base else [], past, recorded)
        lots = _replay(closing, today)
    except LedgerError:
        # 기초 보유가 있는데 매도가 겹친 경우도 실제 매수 기록부터 복구한다.
        if base > 0:
            return _from_cached_history(history, ticker, quantity, past, today, base)
        raise
    _require_held(lots, quantity)
    unknown = sum(lot.shares for lot in lots if lot.source == _SOURCE_UNKNOWN)
    if unknown:
        return _from_cached_history(history, ticker, quantity, past, today, base)
    return recorded + today, closing


def _from_cached_history(
    history: _History, ticker: str, quantity: int, past: list[Trade], today: list[Trade], opening: int
) -> tuple[list[Trade], list[Lot]]:
    """저장 캐시만 연속으로 거슬러 잔고가 0인 출발점을 찾는다. 누락 일자를 건너뛰지 않는다."""
    country = account_country(history.account_id)
    day = history.today - timedelta(days=LOOKBACK_DAYS + 1)
    while True:
        if _skips_weekend(country, day):
            day -= timedelta(days=1)
            continue
        key = f"{history.account_id}:{day:%Y%m%d}"
        cached = _cache().find_one({"_id": key})
        if cached is None:
            start = day + timedelta(days=1)
            raise LedgerError(
                f"보유 회차를 복구할 체결 이력이 부족합니다 — 검증 기간 {start}~{history.today}, "
                f"시작 전 보유 {opening:,}주, 누락된 체결 일자 {day}. 과거 체결 이력을 확인해주세요."
            )
        earlier = _day_trades(cached["rows"], ticker, day, history.sources)
        for index in range(len(earlier) - 1, -1, -1):
            trade = earlier[index]
            opening += -trade.shares if trade.buy else trade.shares
            if opening < 0:
                raise LedgerError(f"{day} 체결 이력의 수량이 증권사 잔고 {quantity:,}주와 맞지 않습니다.")
            if opening == 0:
                known = [*earlier[index:], *past]
                return _replay_known_history(known, today, quantity)
        past = [*earlier, *past]
        day -= timedelta(days=1)


def _replay_known_history(past: list[Trade], today: list[Trade], quantity: int) -> tuple[list[Trade], list[Lot]]:
    """빈 보유부터 재생한 결과가 현재 잔고와 일치할 때만 기준점 후보를 반환한다."""
    recorded: list[Trade] = []
    closing = _replay([], past, recorded)
    lots = _replay(closing, today)
    _require_held(lots, quantity)
    if any(not isfinite(lot.price) or lot.price <= 0 for lot in [*closing, *lots]):
        raise LedgerError("남은 보유의 매수 체결가가 유효하지 않아 회차 원장을 복구하지 못했습니다.")
    return recorded + today, closing


def _manual_orders(
    today_rows: list[dict[str, Any]],
    tickers: list[str],
    sources: dict[tuple[str, str], str],
    account_id: str,
) -> dict[str, list[dict[str, Any]]]:
    from utils.strategy_trade_orders import ACTIVE_STATUSES, _order_date, _orders

    external = [row for row in today_rows if row["ticker"] in tickers and row["status"] in ("pending", "partial")]
    if not external:
        return {ticker: [] for ticker in tickers}
    active_api = {
        (_order_date(record), record["order_no"])
        for record in _orders().find(
            {"account_id": account_id, "status": {"$in": list(ACTIVE_STATUSES)}, "order_no": {"$ne": None}}
        )
    }
    orders: dict[str, list[dict[str, Any]]] = {ticker: [] for ticker in tickers}
    for row in external:
        key = (row["order_date"], row["order_no"])
        if key in sources and key in active_api:
            continue
        orders[row["ticker"]].append(
            {
                "side": "buy" if is_buy(row) else "sell",
                "price": row["price"],
                "quantity": row["unfilled_quantity"],
                "source": SOURCE_API if key in sources else SOURCE_HTS,
            }
        )
    return orders


#: 잔고·체결 조회 사이에 체결이 끼어들면 다시 읽는 최대 횟수.
_SNAPSHOT_ATTEMPTS = 3


def _balance(account_id: str) -> dict[str, tuple[int, float]]:
    """종목별 (보유 수량, 증권사 평균단가)."""
    holdings = fetch_order_balance(account_id)["holdings"]
    return {row["ticker"]: (int(row["quantity"]), float(row["average_buy_price"])) for row in holdings}


def _consistent_snapshot(account_id: str, today: date) -> tuple[dict[str, tuple[int, float]], list[dict[str, Any]]]:
    """같은 시점의 잔고와 오늘 주문 목록 — 잔고 → 주문 목록 → 잔고 순으로 읽어 앞뒤 잔고가 같을 때만 쓴다.

    두 조회 사이에 체결이 끼어들면(주문 직후 배치 등) 잔고와 체결이 어긋나 회차를 잘못 센다. 앞뒤 잔고가 다르면
    그 사이에 체결이 있었던 것이므로 다시 읽는다. 끝내 안정되지 않으면 계산하지 않고 오류로 알린다.
    """
    before = _balance(account_id)
    for _ in range(_SNAPSHOT_ATTEMPTS):
        rows = (
            []
            if _skips_weekend(account_country(account_id), today)
            else list_order_states(account_id, f"{today:%Y%m%d}")
        )
        after = _balance(account_id)
        if after == before:
            return after, rows
        before = after
    raise BrokerApiError(f"'{account_id}' 잔고가 조회 중에 계속 바뀌어(체결 진행 중) 회차 원장을 계산하지 못했습니다.")


def compute_ledgers(
    account_id: str, tickers: list[str], *, computed_at: str
) -> dict[str, tuple[Ledger | LedgerError, dict | None]]:
    """계좌의 종목들(`tickers`)마다 회차 원장과 새 기준점(전 거래일 마감 로트, 못 정하면 None)을 만든다.

    체결 조회는 날짜당 한 번이라 종목 수와 무관하다. 체결 이력이 잔고와 맞지 않아 만들 수 없는 종목은 원장 대신
    `LedgerError` 를 값으로 돌려준다(다른 종목은 그대로 쓴다).
    """
    from utils.strategy_trade_orders import _fill_source, our_order_records

    country = account_country(account_id)
    today = session_trade_date(country, datetime.now(KST))
    balance, today_rows = _consistent_snapshot(account_id, today)
    current_day_rows = [row for row in today_rows if row["order_date"] == f"{today:%Y%m%d}"]
    ours = our_order_records(account_id, current_day_rows)
    sources = {key: _fill_source(record) for key, record in ours.items()}
    order_times = _order_times(
        account_id,
        current_day_rows,
        {key: record["created_at"] for key, record in ours.items()},
        seen_at=computed_at,
    )
    history = _History(account_id, today, _filled(current_day_rows), sources)
    manual = _manual_orders(today_rows, tickers, sources, account_id)
    anchors = {doc["ticker"]: doc for doc in _anchors().find({"account_id": account_id, "ticker": {"$in": tickers}})}
    stored = {doc["ticker"]: doc for doc in _snapshots().find({"account_id": account_id, "ticker": {"$in": tickers}})}
    cutoff = (today - timedelta(days=LOOKBACK_DAYS)).isoformat()
    results: dict[str, tuple[Ledger | LedgerError, dict | None]] = {}
    for ticker in tickers:
        quantity, average_price = balance.get(ticker, (0, 0.0))
        try:
            try:
                if ticker not in anchors:
                    raise LedgerError("기준점 없음")
                trades, closing = _from_anchor(anchors[ticker], history, ticker, quantity)
            except LedgerError:
                # 기준점이 없거나 잔고와 맞지 않으면(기준점 이후 이력 누락 등) 처음부터 다시 맞춘다.
                trades, closing = _from_window(history, ticker, quantity)
        except LedgerError as exc:
            results[ticker] = (exc, None)
            continue
        today_iso = today.isoformat()
        replay_start = trades[0].day if trades else today_iso
        prior = [trade for trade in stored.get(ticker, {}).get("trades", []) if cutoff <= trade["day"] < replay_start]
        recorded = [_trade_from_doc(trade) for trade in prior]
        recorded.extend(trade for trade in trades if trade.day < today_iso)
        lots = _replay(closing, [trade for trade in trades if trade.day == today_iso], recorded)
        ledger = Ledger(
            quantity,
            tuple(lots),
            tuple(recorded),
            tuple(manual[ticker]),
            computed_at,
            country,
            today.isoformat(),
            average_price,
            tuple(order_times.get(ticker, [])),
        )
        # 어제 마감 로트에 체결가를 모르는 기초분이 남아 있으면 기준점으로 쓰지 않는다(오늘 팔려 확정된 경우).
        anchor = None
        if all(lot.source != _SOURCE_UNKNOWN for lot in closing):
            anchor = {"as_of": f"{today - timedelta(days=1):%Y-%m-%d}", "lots": [lot.__dict__ for lot in closing]}
        results[ticker] = (ledger, anchor)
    return results


def _seen():
    db = get_db_connection()
    if db is None:
        raise RuntimeError("MongoDB 연결에 실패했습니다.")
    collection = db[SEEN_COLLECTION]
    collection.create_index("seen_at", expireAfterSeconds=_SEEN_RETENTION_SECONDS)
    return collection


def _order_times(
    account_id: str, rows: list[dict[str, Any]], placed: dict[tuple[str, str], str], *, seen_at: str
) -> dict[str, list[str]]:
    """종목별 오늘 주문의 시각(KST ISO) — 우리 주문은 기록한 시각, 증권사 앱 주문은 배치가 처음 본 시각이다.

    거부된 주문은 거래가 아니라 뺀다. 처음 본 시각은 배치 주기(1분)만큼 늦을 수 있는데, 늦으면 마감 전 구간을
    쓴 것으로 볼 뿐 신호가 늘지는 않는다.
    """
    orders = [row for row in rows if row["status"] != "rejected"]
    external = {
        f"{account_id}:{row['order_date']}:{row['order_no']}": row
        for row in orders
        if (row["order_date"], row["order_no"]) not in placed
    }
    seen_times: dict[str, str] = {}
    if external:
        collection = _seen()
        stamp = datetime.fromisoformat(seen_at)
        for key in external:
            collection.update_one(
                {"_id": key},
                {"$setOnInsert": {"account_id": account_id, "first_seen_at": seen_at, "seen_at": stamp}},
                upsert=True,
            )
        seen_times = {doc["_id"]: doc["first_seen_at"] for doc in collection.find({"_id": {"$in": list(external)}})}
    times: dict[str, list[str]] = {}
    for row in orders:
        key = (row["order_date"], row["order_no"])
        at = placed[key] if key in placed else seen_times[f"{account_id}:{row['order_date']}:{row['order_no']}"]
        times.setdefault(row["ticker"], []).append(at)
    return {ticker: sorted(values) for ticker, values in times.items()}


def _anchors():
    db = get_db_connection()
    if db is None:
        raise RuntimeError("MongoDB 연결에 실패했습니다.")
    return db[ANCHOR_COLLECTION]


def _snapshots():
    db = get_db_connection()
    if db is None:
        raise RuntimeError("MongoDB 연결에 실패했습니다.")
    return db[SNAPSHOT_COLLECTION]


def _to_doc(account_id: str, ticker: str, ledger: Ledger | LedgerError) -> dict[str, Any]:
    base = {"_id": f"{account_id}:{ticker}", "account_id": account_id, "ticker": ticker}
    if isinstance(ledger, LedgerError):
        return {**base, "error": str(ledger)}
    return {
        **base,
        "error": None,
        "quantity": ledger.quantity,
        "lots": [lot.__dict__ for lot in ledger.lots],
        "trades": [trade.__dict__ for trade in ledger.trades],
        "manual_orders": list(ledger.manual_orders),
        "computed_at": ledger.computed_at,
        "country": ledger.country,
        "market_date": ledger.market_date,
        "average_price": ledger.average_price,
        "order_times": list(ledger.order_times),
    }


def _from_doc(doc: dict[str, Any]) -> Ledger | LedgerError:
    if doc["error"] is not None:
        return LedgerError(doc["error"])
    return Ledger(
        quantity=doc["quantity"],
        lots=tuple(_anchor_lots(doc["lots"])),
        trades=tuple(_trade_from_doc(trade) for trade in doc["trades"]),
        manual_orders=tuple(doc["manual_orders"]),
        computed_at=doc["computed_at"],
        country=doc["country"],
        market_date=doc["market_date"],
        average_price=doc["average_price"],
        order_times=tuple(doc["order_times"]),
    )


def _not_newer_than(computed_at: str) -> dict[str, Any]:
    # 이전 저장 형식의 기준점과 오류 문서에는 계산 시각이 없다.
    return {"$or": [{"computed_at": {"$lte": computed_at}}, {"computed_at": {"$exists": False}}]}


def _replace_ledger_document(collection: Any, document: dict[str, Any]) -> None:
    """느린 조회가 나중에 끝나도 더 최근에 시작한 조회의 저장본을 덮지 않는다."""
    query = {"_id": document["_id"], **_not_newer_than(document["computed_at"])}
    try:
        collection.replace_one(query, document, upsert=True)
    except DuplicateKeyError:
        # 같은 키가 먼저 생겼으면 시각 조건으로 다시 판정한다.
        collection.replace_one(query, document)


def refresh_ledgers(account_id: str, tickers: list[str]) -> dict[str, Ledger | LedgerError]:
    """원장을 새로 계산해 저장하고, 확정한 종목은 기준점(전 거래일 마감 로트)도 갱신한다."""
    computed_at = datetime.now(KST).isoformat()
    results = compute_ledgers(account_id, tickers, computed_at=computed_at)
    snapshots, anchors = _snapshots(), _anchors()
    for ticker, (ledger, anchor) in results.items():
        doc = {**_to_doc(account_id, ticker, ledger), "computed_at": computed_at}
        _replace_ledger_document(snapshots, doc)
        if anchor is not None:
            _replace_ledger_document(
                anchors,
                {"_id": doc["_id"], "account_id": account_id, "ticker": ticker, "computed_at": computed_at, **anchor},
            )
    return {ticker: ledger for ticker, (ledger, _) in results.items()}


def forget_ledgers(account_id: str, keep: list[str], *, before: str) -> None:
    """전략 목록을 읽은 뒤 갱신된 원장·기준점은 그대로 둔다."""
    query = {"account_id": account_id, "ticker": {"$nin": keep}, **_not_newer_than(before)}
    _snapshots().delete_many(query)
    _anchors().delete_many(query)


def read_ledgers(account_id: str, tickers: list[str]) -> dict[str, Ledger | LedgerError]:
    """배치가 저장해 둔 원장을 읽는다 — 아직 계산된 적이 없는 종목은 `LedgerError` 로 알린다."""
    stored = {doc["ticker"]: doc for doc in _snapshots().find({"account_id": account_id, "ticker": {"$in": tickers}})}
    return {
        ticker: _from_doc(stored[ticker])
        if ticker in stored
        else LedgerError("아직 계산되지 않았습니다 — 사고팔기 알림 배치가 한 번 돈 뒤에 표시됩니다.")
        for ticker in tickers
    }
