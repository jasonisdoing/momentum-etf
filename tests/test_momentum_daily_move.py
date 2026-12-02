"""일평균 변동폭 진입 문턱과 장중 가격 분리를 검증한다."""

import unittest

import pandas as pd

from core.strategy.momentum.signals import compute_signals, entry_signal, latest_average_daily_move_pct


class MomentumDailyMoveTest(unittest.TestCase):
    def test_steady_returns_still_raise_the_entry_floor(self) -> None:
        close = pd.DataFrame(
            {"STOCK": [100 * 1.01**day for day in range(300)]},
            index=pd.bdate_range("2025-10-01", periods=300),
        )
        signals = compute_signals({"close": close}, 3, 4, "sma", excluded=frozenset())

        # 매일 1% 상승하면 표준편차는 0에 가깝지만 변동폭 기준으로는 2% 문턱을 넘지 못한다.
        self.assertAlmostEqual(latest_average_daily_move_pct(close["STOCK"]), 1.0)
        self.assertTrue(bool(entry_signal(signals, None).iloc[-1]["STOCK"]))
        self.assertFalse(bool(entry_signal(signals, 2.0).iloc[-1]["STOCK"]))

    def test_intraday_bar_changes_disparity_without_changing_daily_move(self) -> None:
        close = pd.DataFrame(
            {"STOCK": [100.0] * 21},
            index=pd.bdate_range("2026-10-01", periods=21),
        )
        confirmed = compute_signals({"close": close}, 3, 4, "sma", excluded=frozenset())
        live_close = close.copy()
        live_close.loc[close.index[-1] + pd.offsets.BDay()] = 140.0
        live = compute_signals(
            {"close": live_close},
            3,
            4,
            "sma",
            excluded=frozenset(),
            confirmed_daily_moves=confirmed["average_daily_move_pct"],
        )

        self.assertGreater(live["long"].iloc[-1]["STOCK"], 0)
        self.assertAlmostEqual(latest_average_daily_move_pct(live_close["STOCK"]), 2.0)
        self.assertEqual(live["average_daily_move_pct"].iloc[-1]["STOCK"], 0.0)

    def test_preview_and_engine_agree_with_missing_prices(self) -> None:
        closes = [100, 108] * 10 + [100]
        frame = pd.DataFrame({"STOCK": [*closes[:10], None, *closes[10:]]})
        signals = compute_signals({"close": frame}, 3, 4, "sma", excluded=frozenset())
        expected = (8 + (1 - 100 / 108) * 100) / 2
        self.assertAlmostEqual(latest_average_daily_move_pct(frame["STOCK"]), expected)
        self.assertAlmostEqual(signals["average_daily_move_pct"].iloc[-1]["STOCK"], expected)
        self.assertIsNone(latest_average_daily_move_pct(frame["STOCK"].iloc[:-1]))
