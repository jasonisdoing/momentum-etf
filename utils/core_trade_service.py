"""코어 사고팔기 화면 데이터 — 계좌의 코어(포트폴리오 전략) 보유와 사고팔기 현황으로 오늘의 코어 액션을 낸다.

판정은 `core/strategy/core_trade.py` 가 단일 소스다. 사고팔기 종목·회차는 사고팔기 설정을 그대로 쓰고,
코어 설정(종목풀·예비 현금·코어 최소 비중)은 계좌 설정에 저장한다.
"""

from __future__ import annotations

from typing import Any

from core.strategy.core_trade import ACTION_REPLENISH, CoreHolding, CoreTradeInputs, CoreTradePlan, plan_core_trade

_SETTING_KEYS = ("core_trade_pool", "core_trade_reserve_cash", "core_trade_floor_pct")


def _core_account_docs() -> list[dict[str, Any]]:
    """계좌 설정에서 코어 사고팔기를 켠 운영 계좌(순서대로)."""
    from utils.account_settings_store import load_live_account_docs

    return [doc for doc in load_live_account_docs() if doc.get("core_trade_enabled")]


def _settings(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "pool": doc.get("core_trade_pool"),
        "reserve_cash": doc.get("core_trade_reserve_cash"),
        "floor_pct": doc.get("core_trade_floor_pct"),
    }


def _core_weights(pool: str) -> dict[str, float]:
    """코어 = 그 풀의 포트폴리오 전략 종목·비중. 코어는 현금 몫 없이 종목으로만 채운다."""
    from utils.mix_sleeve import PORTFOLIO, settings_map

    settings = settings_map(PORTFOLIO).get(pool)
    if not settings or not settings.get("weights"):
        raise ValueError(
            f"'{pool}' 종목풀에 저장된 포트폴리오 전략이 없습니다 — 포트폴리오 전략 화면에서 먼저 저장하세요."
        )
    if float(settings["cash_weight_pct"]) != 0:
        raise ValueError(f"'{pool}' 포트폴리오 전략의 현금 비중이 0%가 아닙니다 — 코어는 종목으로만 채웁니다.")
    return {str(row["ticker"]): float(row["weight_pct"]) for row in settings["weights"]}


def _held_quantities(account_id: str, tickers: list[str]) -> dict[str, int]:
    """계좌 잔고(portfolio_master)의 코어 종목 수량 — 정수 주가 아니면 판정할 수 없다."""
    from utils.portfolio_io import load_portfolio_master

    master = load_portfolio_master(account_id)
    if master is None:
        raise ValueError(f"'{account_id}' 계좌의 잔고가 저장돼 있지 않습니다 — 잔고 동기화를 먼저 돌리세요.")
    quantities = {ticker: 0 for ticker in tickers}
    for row in master.get("holdings") or []:
        ticker = str(row.get("ticker") or "").strip().upper()
        if ticker not in quantities:
            continue
        quantity = float(row["quantity"])
        if not quantity.is_integer():
            raise ValueError(f"코어 종목 {ticker} 의 보유 수량이 정수가 아닙니다: {quantity}")
        quantities[ticker] += int(quantity)
    return quantities


def _trade_totals(account_id: str) -> dict[str, Any]:
    """계좌 사고팔기 전략 전부의 보유 평가액과 현금이 모자라 못 산 회차."""
    from utils.strategy_trade_service import account_trade_views

    views = account_trade_views(account_id)
    failed = [f"{view['ticker']}: {view['error']}" for view in views if "error" in view]
    if failed:
        raise ValueError(
            "사고팔기 회차를 확인할 수 없는 종목이 있어 코어 액션을 계산하지 않습니다 — " + " / ".join(failed)
        )
    return {
        "value": sum(view["status"]["held_quantity"] * float(view["index"]["close"]) for view in views),
        # 매수선에 닿았는데 현금이 모자라 못 산 회차 — 코어 매도와 짝으로 보여 준다.
        "blocked_buys": [
            {
                "ticker": view["ticker"],
                "name": view["label"],
                "round": view["status"]["cash_blocked_buy"]["round"],
                "quantity": view["status"]["cash_blocked_buy"]["quantity"],
                "price": float(view["status"]["cash_blocked_buy"]["price"]),
                "held_quantity": view["status"]["held_quantity"],
                "amount": float(view["status"]["cash_blocked_buy"]["amount"]),
            }
            for view in views
            if view["status"]["cash_blocked_buy"] is not None
        ],
        "tickers": [view["ticker"] for view in views],
    }


def load_core_trade_view(account_id: str | None) -> dict[str, Any]:
    """코어 사고팔기 계좌 목록과, 고른 계좌(없으면 첫 계좌)의 코어 설정·요약·코어 표·오늘의 코어 액션.

    코어 설정을 아직 저장하지 않은 계좌는 요약 없이 설정만 돌려준다. 켠 계좌가 없으면 ``account_id`` 는 None 이다.
    """
    docs = _core_account_docs()
    if account_id is not None and account_id not in {doc["account_id"] for doc in docs}:
        raise ValueError(f"'{account_id}' 는 코어 사고팔기를 켠 계좌가 아닙니다(계좌 설정에서 켜세요).")
    selected = account_id if account_id is not None else (docs[0]["account_id"] if docs else None)
    view: dict[str, Any] = {
        "account_options": [
            {
                "account_id": doc["account_id"],
                "name": doc.get("name"),
                "icon": doc.get("icon"),
                "order": doc.get("order"),
                "country_code": str(doc["country_code"]).strip().lower(),
            }
            for doc in docs
        ],
        "account_id": selected,
        "settings": None,
        "summary": None,
        "core": [],
        "action_groups": [],
    }
    if selected is None:
        return view
    doc = next(item for item in docs if item["account_id"] == selected)
    view["settings"] = _settings(doc)
    if any(value is None for value in view["settings"].values()):
        # 코어 설정 셋이 다 저장되기 전에는 계산하지 않는다 — 화면에서 빈 칸을 채워 저장한다.
        return view
    try:
        return {**view, **_core_plan(selected, doc, view["settings"])}
    except ValueError as error:
        # 계산을 못 한 이유는 화면에 그대로 보여 준다 — 계좌 목록·설정 입력은 계속 쓸 수 있어야 한다.
        return {**view, "error": str(error)}


def _core_plan(account_id: str, doc: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """저장된 코어 설정으로 계좌 요약·코어 표·오늘의 코어 액션을 계산한다."""
    from utils.strategy_trade_config import ROUND_SIZE_UNIT_KRW, TRADE_COUNTRIES
    from utils.strategy_trade_market import krw_rate
    from utils.strategy_trade_service import load_trade_account_state, load_unheld_closes

    country = str(doc["country_code"]).strip().lower()
    if country not in TRADE_COUNTRIES:
        raise ValueError(f"'{account_id}' 는 사고팔기 국가 계좌가 아닙니다: {country}")

    weights = _core_weights(settings["pool"])
    trade = _trade_totals(account_id)
    overlap = sorted(set(weights) & set(trade["tickers"]))
    if overlap:
        raise ValueError(f"코어와 사고팔기에 같은 종목이 있습니다: {', '.join(overlap)} — 한쪽에서 빼세요.")

    state = load_trade_account_state(account_id, country)
    tickers = list(weights)
    quantities = _held_quantities(account_id, tickers)
    prices = {ticker: state["closes"][ticker] for ticker in tickers if state["closes"].get(ticker)}
    prices.update(load_unheld_closes([ticker for ticker in tickers if ticker not in prices], settings["pool"], country))
    missing = [ticker for ticker in tickers if not prices.get(ticker)]
    if missing:
        raise ValueError(f"코어 종목 현재가가 없습니다: {', '.join(missing)}")

    # 예비 현금은 만원 — 사고팔기 회차 금액과 같은 환율로 계좌 통화로 바꾼다.
    reserve_cash = float(settings["reserve_cash"]) * ROUND_SIZE_UNIT_KRW / krw_rate(country)
    core = tuple(CoreHolding(ticker, weights[ticker], quantities[ticker], prices[ticker]) for ticker in tickers)
    names = _core_names(settings["pool"])
    changes = _daily_changes(country, tickers)
    plan = plan_core_trade(
        CoreTradeInputs(
            cash=float(state["cash"]),
            trade_value=trade["value"],
            reserve_cash=reserve_cash,
            blocked_buy_amount=sum(item["amount"] for item in trade["blocked_buys"]),
            floor_pct=float(settings["floor_pct"]),
            core=core,
        )
    )
    return {
        "summary": {
            "total_value": plan.total_value,
            "core_value": plan.core_value,
            "trade_value": trade["value"],
            "cash": float(state["cash"]),
            "reserve_cash": reserve_cash,
            "spare_cash": plan.spare_cash,
            "sellable_core": plan.sellable_core,
        },
        "action_groups": _action_groups(plan, core, names, trade["blocked_buys"], country),
        "core": [
            {
                "ticker": holding.ticker,
                "name": names.get(holding.ticker),
                "daily_change_pct": changes.get(holding.ticker),
                "weight_pct": holding.weight_pct,
                "price": holding.price,
                "quantity": holding.quantity,
                "value": holding.quantity * holding.price,
            }
            for holding in core
        ],
    }


def _core_names(pool: str) -> dict[str, str]:
    """코어 종목명 — 종목풀 명단의 이름(포트폴리오 전략 화면과 같은 소스)."""
    from utils.portfolio_service import load_universe

    return {str(row["ticker"]): str(row["name"]) for row in load_universe(pool) if row.get("name")}


def _daily_changes(country: str, tickers: list[str]) -> dict[str, float | None]:
    """코어 종목 일간 등락률 — 사고팔기 표와 같은 실시간 시세 소스. 못 받은 종목은 빈 값이다."""
    from services.price_service import get_realtime_snapshot

    snapshot = get_realtime_snapshot(country, tickers)
    return {
        ticker: (snapshot[ticker].get("changeRate") if isinstance(snapshot.get(ticker), dict) else None)
        for ticker in tickers
    }


def _action_groups(
    plan: CoreTradePlan,
    core: tuple[CoreHolding, ...],
    names: dict[str, str],
    blocked_buys: list[dict[str, Any]],
    country: str,
) -> list[dict[str, Any]]:
    """오늘의 액션 — 합성 화면과 같은 모양(그룹·줄)으로 조립한다. 보충이면 코어 매도 뒤에 못 산 회차 매수가 이어진다."""
    from core.strategy.mix.actions import action_summary
    from utils.formatters import format_price
    from utils.strategy_trade_config import TRADE_CURRENCIES
    from utils.strategy_trade_market import krw_rate

    if plan.action is None:
        return []
    currency = TRADE_CURRENCIES[country]
    rate = krw_rate(country)
    items: list[dict[str, Any]] = []
    for holding in core:
        trade = plan.quantities.get(holding.ticker, 0)
        if not trade:
            continue
        row = {
            "ticker": holding.ticker,
            "name": names.get(holding.ticker),
            "price": holding.price,
            "held_quantity": holding.quantity,
        }
        items.append(
            {
                "key": f"core-{holding.ticker}",
                "ticker": holding.ticker,
                "side": "buy" if trade > 0 else "sell",
                "title": "코어 보충 매도" if trade < 0 else "코어 적립 매수",
                "text": action_summary(row, trade, currency=currency, krw_rate=rate),
                "quantity": abs(trade),
            }
        )
    if plan.action == ACTION_REPLENISH:
        for buy in blocked_buys:
            row = {
                "ticker": buy["ticker"],
                "name": buy["name"],
                "price": buy["price"],
                "held_quantity": buy["held_quantity"],
            }
            items.append(
                {
                    "key": f"trade-{buy['ticker']}",
                    "ticker": buy["ticker"],
                    "side": "buy",
                    "title": f"사고팔기 {buy['round']}호 매수",
                    "text": action_summary(row, int(buy["quantity"]), currency=currency, krw_rate=rate),
                    "quantity": int(buy["quantity"]),
                }
            )
    # 묶음 제목에 액션 종류와 금액(적립 = 현금 − 예비 현금, 보충 = 못 산 회차 금액 − 현금, 최소 비중까지)을 단다.
    amount = format_price(plan.amount, currency)
    title = (
        f"현금 보충 {amount} — 코어를 판 뒤 사고팔기 회차를 산다"
        if plan.action == ACTION_REPLENISH
        else f"코어 적립 {amount} — 예비 현금을 넘는 현금으로 코어를 산다"
    )
    return [{"key": "today", "title": title, "items": items, "section": "today"}]


def save_core_trade_settings(account_id: str, values: dict[str, Any]) -> dict[str, Any]:
    """코어 설정 셋을 함께 저장하고 갱신된 화면 데이터를 돌려준다(켜고 끄기는 계좌 설정에서 한다)."""
    from utils.account_settings_store import save_account_settings

    missing = [key for key in _SETTING_KEYS if key not in values]
    if missing:
        raise ValueError(f"코어 설정 값이 없습니다: {', '.join(missing)}")
    save_account_settings(account_id, {key: values[key] for key in _SETTING_KEYS})
    return load_core_trade_view(account_id)
