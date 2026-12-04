"""코어 사고팔기 판정 — 코어 적립(매수)·현금 보충(매도) 금액과 종목별 수량의 단일 소스.

코어는 포트폴리오 전략 비중대로 계속 보유하고, 사고팔기는 계좌 현금으로 회차를 산다.
금액은 모두 계좌 통화(종목 통화와 같다)다.

- 보충: 판정 구간에 매수선에 닿았는데 현금만 모자라 못 산 사고팔기 회차가 있으면, 그 회차 금액 합 − 현금만큼
  코어를 판다(코어 최소 비중 아래로는 팔지 않는다). 미리 팔아 두지 않는다 — 매수가 필요한 때만 판다.
- 적립: 보충할 회차가 없을 때 min(실현 기준 초과분, 여유 현금). 실현 기준 초과분 = 현금 + 사고팔기 보유
  매입원가 − 사고팔기 원금, 여유 현금 = 현금 − 사고팔기 종목들의 다음 회차 금액 합. 다음 회차 몫을 현금으로
  남겨 둬 적립한 코어를 곧바로 다시 파는 일을 줄인다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ACTION_ACCUMULATE = "accumulate"
ACTION_REPLENISH = "replenish"


@dataclass(frozen=True)
class CoreHolding:
    ticker: str
    #: 포트폴리오 전략 비중(%) — 코어 종목 비중 합은 100 이다.
    weight_pct: float
    quantity: int
    price: float


@dataclass(frozen=True)
class CoreTradeInputs:
    cash: float
    #: 사고팔기 보유 회차의 매입원가 합.
    trade_held_cost: float
    #: 사고팔기 보유 평가액 합.
    trade_value: float
    #: 사고팔기 종목들의 다음 회차 금액 합 — 적립할 때 이만큼은 현금으로 남겨 둔다.
    reserve: float
    #: 매수선에 닿았는데 현금이 모자라 못 산 회차 금액 합 — 보충 대상.
    blocked_buy_amount: float
    principal: float
    floor_pct: float
    core: tuple[CoreHolding, ...]


@dataclass(frozen=True)
class CoreTradePlan:
    core_value: float
    total_value: float
    #: 실현 기준 초과분(음수면 원금 아래).
    realized_excess: float
    #: 현금 − 다음 회차 몫(적립 여유).
    spare_cash: float
    #: 코어 최소 비중까지 팔 수 있는 금액.
    sellable_core: float
    action: str | None
    amount: float
    #: 종목별 주문 수량 — 매수는 양수, 매도는 음수.
    quantities: dict[str, int]


def _validate(inputs: CoreTradeInputs) -> None:
    numbers = (
        inputs.cash,
        inputs.trade_held_cost,
        inputs.trade_value,
        inputs.reserve,
        inputs.blocked_buy_amount,
        inputs.principal,
        inputs.floor_pct,
    )
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("코어 사고팔기 입력은 유한한 숫자여야 합니다.")
    if inputs.principal <= 0:
        raise ValueError("사고팔기 원금은 0보다 커야 합니다.")
    if not 0 <= inputs.floor_pct <= 100:
        raise ValueError("코어 최소 비중은 0~100% 입니다.")
    if not inputs.core:
        raise ValueError("코어 종목이 없습니다.")
    if abs(sum(holding.weight_pct for holding in inputs.core) - 100.0) > 0.01:
        raise ValueError("코어 종목 비중 합이 100%가 아닙니다.")
    for holding in inputs.core:
        if holding.price <= 0 or not math.isfinite(holding.price):
            raise ValueError(f"코어 종목 {holding.ticker} 의 현재가가 없습니다.")
        if holding.quantity < 0:
            raise ValueError(f"코어 종목 {holding.ticker} 의 보유 수량이 음수입니다.")


def _buy_quantities(core: tuple[CoreHolding, ...], core_value: float, budget: float) -> dict[str, int]:
    """적립 — 한 주씩, 적립 뒤 코어 목표 대비 가장 모자란 종목을 예산이 남는 동안 산다."""
    after = core_value + budget
    shortfalls = {
        holding.ticker: holding.weight_pct / 100.0 * after - holding.quantity * holding.price for holding in core
    }
    remaining = budget
    quantities: dict[str, int] = {}
    while True:
        affordable = [holding for holding in core if holding.price <= remaining]
        if not affordable:
            return quantities
        holding = max(affordable, key=lambda item: shortfalls[item.ticker])
        quantities[holding.ticker] = quantities.get(holding.ticker, 0) + 1
        shortfalls[holding.ticker] -= holding.price
        remaining -= holding.price


def _sell_quantities(core: tuple[CoreHolding, ...], core_value: float, amount: float, limit: float) -> dict[str, int]:
    """보충 — 보충 뒤 코어 목표 대비 가장 많이 남은 종목부터 판다.

    부족분(``amount``)을 채우도록 주 단위로 올림하되, 판 금액 합이 ``limit``(최소 비중까지 팔 수 있는 금액)을
    넘는 주는 팔지 않는다.
    """
    after = core_value - amount
    excesses = sorted(
        ((holding.quantity * holding.price - holding.weight_pct / 100.0 * after, holding) for holding in core),
        key=lambda item: item[0],
        reverse=True,
    )
    needed = amount
    sold = 0.0
    quantities: dict[str, int] = {}
    for excess, holding in excesses:
        if needed <= 0 or excess <= 0:
            break
        shares = min(holding.quantity, math.ceil(min(excess, needed) / holding.price))
        shares = min(shares, math.floor((limit - sold) / holding.price))
        if shares > 0:
            quantities[holding.ticker] = -shares
            sold += shares * holding.price
            needed -= shares * holding.price
    return quantities


def plan_core_trade(inputs: CoreTradeInputs) -> CoreTradePlan:
    """오늘의 코어 액션 — 적립·보충 중 하나 또는 없음."""
    _validate(inputs)
    core_value = sum(holding.quantity * holding.price for holding in inputs.core)
    total_value = core_value + inputs.trade_value + inputs.cash
    realized_excess = inputs.cash + inputs.trade_held_cost - inputs.principal
    spare_cash = inputs.cash - inputs.reserve
    sellable_core = max(0.0, core_value - inputs.floor_pct / 100.0 * total_value)

    action: str | None = None
    amount = 0.0
    quantities: dict[str, int] = {}
    if inputs.blocked_buy_amount > 0:
        # 못 산 회차가 있는 동안은 적립하지 않는다 — 그 현금이 먼저다.
        amount = min(max(0.0, inputs.blocked_buy_amount - inputs.cash), sellable_core)
        if amount > 0:
            quantities = _sell_quantities(inputs.core, core_value, amount, sellable_core)
            action = ACTION_REPLENISH if quantities else None
    elif realized_excess > 0 and spare_cash > 0:
        amount = min(realized_excess, spare_cash)
        quantities = _buy_quantities(inputs.core, core_value, amount)
        action = ACTION_ACCUMULATE if quantities else None
    return CoreTradePlan(
        core_value=core_value,
        total_value=total_value,
        realized_excess=realized_excess,
        spare_cash=spare_cash,
        sellable_core=sellable_core,
        action=action,
        amount=amount,
        quantities=quantities,
    )
