"""모멘텀 신호 계산 — 백테스트·운용 현황·튜닝이 공유한다."""

from __future__ import annotations

import pandas as pd

from core.strategy.scoring import compute_eligibility_mask, compute_trend_frame, hold_eligible, rank_score
from utils.price_series import positive_prices

DAILY_MOVE_WINDOW = 20


def daily_volatility_pct(close):
    """신고가 지표와 간격 실험에서 쓰는 일간 수익률 표준편차(%)."""
    return close.pct_change().rolling(DAILY_MOVE_WINDOW).std() * 100


def _daily_average_move_pct(close: pd.Series) -> pd.Series:
    valid = positive_prices(close).replace(float("inf"), float("nan")).dropna()
    moves = valid.pct_change(fill_method=None).abs().rolling(DAILY_MOVE_WINDOW).mean() * 100
    return moves.reindex(close.index, method="ffill")


def daily_average_move_pct(close: pd.DataFrame) -> pd.DataFrame:
    """종목별로 최근 20개 일간 등락률 절댓값 평균(%)을 계산한다."""
    return close.apply(_daily_average_move_pct)


def latest_average_daily_move_pct(close: pd.Series | None) -> float | None:
    """최근 20거래일의 종가 대비 일간 수익률 절댓값 평균(%)."""
    if close is None or close.empty:
        return None
    value = _daily_average_move_pct(close).iloc[-1]
    return float(value) if pd.notna(value) else None


def entry_signal(signals: dict[str, pd.DataFrame], entry_vol_mult: float | None) -> pd.DataFrame:
    """진입 자격은 보유 자격에 배수 × 20거래일 일평균 변동폭 문턱을 적용한다."""
    if entry_vol_mult is None:
        return signals["eligible"]
    move = signals["average_daily_move_pct"]
    floor = float(entry_vol_mult) * move
    return signals["eligible"] & (signals["long"] > floor) & (signals["short"] >= floor) & move.notna()


def compute_signals(
    panel: dict[str, pd.DataFrame],
    short_ma_days: int,
    long_ma_days: int,
    ma_type: str,
    *,
    excluded: frozenset[str],
    confirmed_daily_moves: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """이평선 두 개로 만드는 신호 표(행 = 거래일, 열 = 종목) — 백테스트·화면이 같은 값을 본다.

    ``short``/``long`` 은 이격률(%)이다. 계산은 순위 화면과 **같은 공용 함수**를 쓴다 —
    이평선은 부분 평균(`compute_trend_frame`, min_periods=1)이고, 판정 포함 여부는
    누적 `MIN_TRADING_DAYS` 거래일(`compute_eligibility_mask`)이다. 예전에는 이평선
    기간을 다 채워야(`min_periods=기간`) 자격을 줬는데, 순위 화면은 신규 상장도 부분
    평균으로 ✅를 주는데 엔진만 못 사는 불일치가 있었다(2026-09 통일).

    ``excluded`` 는 거래 제외 종목 — 이격·우선순위(순위 번호)는 다른 종목과 똑같이 계산하되
    보유 자격만 막아 진입하지 못하게 한다. 제외가 없으면 빈 집합을 넘긴다.
    """
    close_df = panel["close"]
    short_frame = compute_trend_frame(close_df, short_ma_days, ma_type)
    long_frame = compute_trend_frame(close_df, long_ma_days, ma_type)
    known = close_df.notna() & compute_eligibility_mask(close_df)
    # 보유 자격은 순위 화면·종목풀 백테스트와 **같은 공용 규칙**(`hold_eligible`)이다.
    eligible = known & hold_eligible(long_frame, short_frame)
    eligible[[ticker for ticker in eligible.columns if ticker in excluded]] = False
    # 잠정 봉은 이격에만 반영하고, 진입 문턱은 마지막 확정 종가까지의 변동폭으로 유지한다.
    moves = (
        daily_average_move_pct(close_df)
        if confirmed_daily_moves is None
        else confirmed_daily_moves.reindex(close_df.index, method="ffill")
    )
    return {
        "short": short_frame,
        "long": long_frame,
        "known": known,
        "eligible": eligible,
        "average_daily_move_pct": moves,
        # 청산은 '자격을 잃었다고 판정할 수 있는 날'만 — 데이터가 없으면 유지한다.
        "exit": known & ~eligible,
        # 진입 우선순위 — 순위 화면과 같은 단일 기준(`rank_score`, 정의는 장기 이격률).
        "priority": rank_score(long_frame, short_frame),
    }
