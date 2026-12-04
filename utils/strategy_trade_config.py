"""사고팔기 전략의 편집 설정과 회차 매수 수량 계산."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from math import isfinite
from typing import Any

from config import INVERSE_NAME_RE

# 전략 정의(풀·종목·계좌·파라미터)는 DB(`system_config.strategy_trade_settings.strategies`)가 단일 소스다 —
# 전략의 종목풀은 가격 출처이며, 대상은 계좌 국가(`TRADE_COUNTRIES`)의 개별주·ETF다.


#: 사고팔기를 운영할 수 있는 계좌·종목풀 국가 — 계좌 하나는 국가 하나이고 그 국가의 풀만 쓴다.
TRADE_COUNTRIES: tuple[str, ...] = ("kor", "us")

#: 국가별 거래 통화 — 매수에 쓰는 예수금의 통화다.
TRADE_CURRENCIES = {"kor": "KRW", "us": "USD"}


def trade_limit_bucket(name: str) -> str:
    """종목 원본 이름의 인버스 표기와 화면의 레버리지 분류 규칙을 공유한다."""
    return "short" if INVERSE_NAME_RE.search(name) else "long"


def is_eligible_pool(pool_config: dict[str, Any], countries: tuple[str, ...]) -> bool:
    """``countries`` 의 개별주·ETF 종목풀인지 확인한다."""
    return str(pool_config.get("country_code") or "").strip().lower() in countries and str(
        pool_config.get("pool_kind") or ""
    ).strip().lower() in {"stock", "etf"}


#: 미장 판정 시각 — 본장 개장 뒤·마감 전 이 시간(분).
US_JUDGE_OFFSET_MINUTES = 20


def _judge_windows(country: str) -> tuple[tuple[time, time], ...]:
    """판정 구간(현지 시각, 아침·마감 전) — 국장은 오전·오후 각 10분, 미장은 본장 개장·마감 기준.

    미장 본장은 서머타임에 따라 한국시간이 바뀌어 현지 시각으로 두고, 화면·슬랙에는 한국시간으로 바꿔 보인다
    (미장은 한국시간 겨울 23:50·05:40, 서머타임 22:50·04:40). 그 시각에 실제로 거래 중인지는
    `config.INSTRUMENT_TRADING_WINDOWS` 가 판정한다.
    """
    from config import MARKET_SCHEDULES

    if country == "kor":
        return ((time(9, 20), time(9, 30)), (time(15, 0), time(15, 10)))
    day = datetime(2000, 1, 1)
    offset = timedelta(minutes=US_JUDGE_OFFSET_MINUTES)
    session_open = datetime.combine(day, MARKET_SCHEDULES[country]["open"])
    session_close = datetime.combine(day, MARKET_SCHEDULES[country]["close"])
    return (
        ((session_open + offset).time(), (session_open + 2 * offset).time()),
        ((session_close - offset).time(), session_close.time()),
    )


#: 판정 구간(그 시장 현지 시각, (아침, 마감 전)) — 매수·매도 신호는 이 구간에서만, 구간마다 한 번 판정한다.
#: 아침 구간은 그날 주문(증권사 앱 주문 포함)이 하나라도 있으면, 마감 전 구간은 아침 구간이 끝난 뒤 주문이 있으면
#: 이미 쓴 것으로 보고 건너뛴다. 보유가 없으면 이 구간에 가격과 상관없이 현재가로 1호를 산다.
JUDGE_WINDOWS: dict[str, tuple[tuple[time, time], ...]] = {
    country: _judge_windows(country) for country in TRADE_COUNTRIES
}

# 화면에서 편집하는 파라미터 키 — DB 문서에 이 키로 저장된다.
TRADE_MODE_MANUAL = "manual"
TRADE_MODE_AUTO = "auto"
TRADE_MODE_DISABLED = "disabled"
_TRADE_MODE_RULES = {
    TRADE_MODE_AUTO: {"label": "자동", "buy": TRADE_MODE_AUTO, "sell": TRADE_MODE_AUTO},
    "buy_auto": {"label": "매수만 자동", "buy": TRADE_MODE_AUTO, "sell": TRADE_MODE_DISABLED},
    "sell_auto": {"label": "매도만 자동", "buy": TRADE_MODE_DISABLED, "sell": TRADE_MODE_AUTO},
    TRADE_MODE_MANUAL: {"label": "수동", "buy": TRADE_MODE_MANUAL, "sell": TRADE_MODE_MANUAL},
    "buy_manual": {"label": "매수만 수동", "buy": TRADE_MODE_MANUAL, "sell": TRADE_MODE_DISABLED},
    "sell_manual": {"label": "매도만 수동", "buy": TRADE_MODE_DISABLED, "sell": TRADE_MODE_MANUAL},
    TRADE_MODE_DISABLED: {"label": "정지", "buy": TRADE_MODE_DISABLED, "sell": TRADE_MODE_DISABLED},
}
TRADE_MODE_OPTIONS = tuple({"value": mode, "label": rule["label"]} for mode, rule in _TRADE_MODE_RULES.items())


def trade_mode_label(mode: str) -> str:
    return _TRADE_MODE_RULES[mode]["label"]


def trade_side_mode(mode: str, side: str) -> str:
    """선택한 활성화 모드에서 이 방향의 주문·신호에 적용하는 모드."""
    return _TRADE_MODE_RULES[mode][side]


def trade_allowed_sides(mode: str) -> list[str]:
    return [side for side in ("buy", "sell") if trade_side_mode(mode, side) != TRADE_MODE_DISABLED]


EDITABLE_CONFIG_KEYS: tuple[str, ...] = ("trigger_pct", "round_size", "rounds", "mode")

# 편집 가능 범위 — 화면 입력과 API 가 같은 한계를 쓴다.
PCT_MIN, PCT_MAX = 2.0, 50.0
# 회차 크기(`round_size`) — 국가와 무관하게 원화 금액(만원) 정수로 저장한다. 미장은 환율로 달러 수량을 환산한다.
ROUND_SIZE_UNIT_KRW = 10_000
DEFAULT_ROUND_SIZE = 100
ROUND_SIZE_MAX = (2**53 - 1) // ROUND_SIZE_UNIT_KRW
# 회차 수 0 = 목록에만 두고 사고팔지 않는 대기 — 보유 회차 이상만 저장되므로 보유가 없는 전략만 0 이 된다.
ROUNDS_MIN, ROUNDS_MAX = 0, 20


def validate_strategy_trade_config(values: dict[str, Any]) -> dict[str, float | int | str]:
    """편집 파라미터를 검증해 정규화된 dict 를 반환한다. 실패 시 ValueError."""
    if not isinstance(values, dict):
        raise ValueError("설정 형식이 올바르지 않습니다.")

    cleaned: dict[str, float | int | str] = {}

    raw_pct = values.get("trigger_pct")
    if not isinstance(raw_pct, (int, float)) or isinstance(raw_pct, bool):
        raise ValueError("'매매 간격' 은 숫자여야 합니다.")
    pct = round(float(raw_pct), 2)
    if not PCT_MIN <= pct <= PCT_MAX:
        raise ValueError(f"'매매 간격' 은 {PCT_MIN}~{PCT_MAX}(%) 사이여야 합니다.")
    cleaned["trigger_pct"] = pct

    size = values.get("round_size")
    if type(size) is not int or not 1 <= size <= ROUND_SIZE_MAX:
        raise ValueError("'회차 금액·수량'은 유효한 양의 정수여야 합니다.")
    cleaned["round_size"] = size

    raw_rounds = values.get("rounds")
    if not isinstance(raw_rounds, (int, float)) or isinstance(raw_rounds, bool) or float(raw_rounds) != int(raw_rounds):
        raise ValueError("'회차 수' 는 정수여야 합니다.")
    rounds = int(raw_rounds)
    if not ROUNDS_MIN <= rounds <= ROUNDS_MAX:
        raise ValueError(f"'회차 수' 는 {ROUNDS_MIN}~{ROUNDS_MAX} 사이여야 합니다.")
    cleaned["rounds"] = rounds

    # 저장된 구형 auto_order(bool)도 호환 변환한다.
    raw_mode = values.get("mode")
    if raw_mode is None and isinstance(values.get("auto_order"), bool):
        raw_mode = TRADE_MODE_AUTO if values["auto_order"] else TRADE_MODE_MANUAL
    if not isinstance(raw_mode, str) or raw_mode not in _TRADE_MODE_RULES:
        labels = "·".join(trade_mode_label(mode) for mode in _TRADE_MODE_RULES)
        raise ValueError(f"'활성화'는 {labels} 중 하나여야 합니다.")
    cleaned["mode"] = str(raw_mode)

    return cleaned


def round_buy_quantity(size: int, price: float, krw_rate: float) -> int:
    """회차 매수 수량 — 회차 금액(만원)으로 지정가에서 살 수 있는 최대 정수 주수. `krw_rate` 는 종목 통화→원 환율(원화 1.0)."""
    if not isfinite(price) or price <= 0 or not isfinite(krw_rate) or krw_rate <= 0:
        raise ValueError("회차 매수가와 환율은 양수여야 합니다.")
    return int((size * ROUND_SIZE_UNIT_KRW) // (price * krw_rate))


FIRST_ROUND_SIZE_MULTIPLIER = 2


def round_amount_manwon(round_size: int, round_no: int) -> int:
    """회차별 매수 금액(만원) — 처음 진입하는 1호만 회차 금액의 2배, 2호 이상은 1배."""
    if round_no < 1:
        raise ValueError(f"회차 번호는 1 이상이어야 합니다: {round_no}")
    return round_size * FIRST_ROUND_SIZE_MULTIPLIER if round_no == 1 else round_size


def strategy_max_capital_krw(round_size: int, rounds: int) -> int:
    """전략 최대 투입 자본(원) — 회차 수 0(대기)은 0원, 1 이상은 1호(2배)+2~N호(각 1배)."""
    if rounds <= 0:
        return 0
    return (round_size * FIRST_ROUND_SIZE_MULTIPLIER + round_size * (rounds - 1)) * ROUND_SIZE_UNIT_KRW
