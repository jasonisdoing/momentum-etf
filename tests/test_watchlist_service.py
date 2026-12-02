"""관심목록 호주 ETF 지원·정규화·공개 응답 형식 단위 테스트."""

from unittest import TestCase, main
from unittest.mock import patch

from utils import watchlist_service


class WatchlistAustraliaPoolTest(TestCase):
    """호주 국가 설정, aus_etf 종목풀 검증 및 ASX 접두사 정규화를 검증한다."""

    POOL_ROWS = [
        {"ticker": "ASX:ACDC", "name": "Global X Battery Tech & Lithium ETF"},
        {"ticker": "ASX:VAS", "name": "Vanguard Australian Shares Index ETF"},
    ]

    def test_resolve_watchlist_stock_normalizes_au_pool_tickers(self):
        with patch("utils.stock_list_io.get_etfs", return_value=self.POOL_ROWS):
            self.assertEqual(
                watchlist_service.resolve_watchlist_stock("vas", "au"),
                {"ticker": "ASX:VAS", "name": "Vanguard Australian Shares Index ETF", "country_code": "au"},
            )
            self.assertEqual(
                watchlist_service.resolve_watchlist_stock("ASX:ACDC", "au"),
                {"ticker": "ASX:ACDC", "name": "Global X Battery Tech & Lithium ETF", "country_code": "au"},
            )
            self.assertEqual(
                watchlist_service.resolve_watchlist_stock("vas.ax", "au"),
                {"ticker": "ASX:VAS", "name": "Vanguard Australian Shares Index ETF", "country_code": "au"},
            )
            with self.assertRaises(ValueError):
                watchlist_service.resolve_watchlist_stock("UNKNOWN", "au")

    def test_public_country_intervals_editor_options_and_au_memos(self):
        import config
        from services import price_service

        document = {
            "revision": 3,
            "lists": [
                {
                    "id": "list-au",
                    "name": "호주 ETF",
                    "country": "au",
                    "stocks": [{"id": "s1", "symbol": "ASX:VAS"}, {"id": "s2", "symbol": "AUDKRW"}],
                    "groups": [{"id": "g1", "name": "테마", "stocks": [{"id": "s3", "symbol": "ASX:ACDC"}]}],
                }
            ],
        }
        with patch.object(price_service, "quote_session_changes", return_value={"show_extended": False}):
            result = watchlist_service._public(document)

        self.assertNotIn("quote_refresh_seconds", result)
        self.assertNotIn("quote_stale_seconds", result)
        options_by_country = {opt["value"]: opt for opt in result["country_options"]}
        self.assertEqual(options_by_country["us"]["quote_refresh_seconds"], 10)
        self.assertEqual(options_by_country["us"]["quote_stale_seconds"], 30)
        self.assertEqual(options_by_country["kor"]["quote_refresh_seconds"], 10)
        self.assertEqual(options_by_country["kor"]["quote_stale_seconds"], 30)
        self.assertTrue(options_by_country["au"]["use_pool"])
        self.assertFalse(options_by_country["au"]["show_extended"])
        self.assertEqual(options_by_country["au"]["quote_refresh_seconds"], 60)
        self.assertEqual(options_by_country["au"]["quote_stale_seconds"], 300)

        self.assertEqual(config.watchlist_quote_refresh_seconds("us"), 10)
        self.assertEqual(config.watchlist_quote_refresh_seconds("kor"), 10)
        self.assertEqual(config.watchlist_quote_refresh_seconds("au"), 60)
        with self.assertRaises(ValueError):
            config.watchlist_quote_refresh_seconds("jp")

        with patch("utils.stock_list_io.get_etfs", return_value=self.POOL_ROWS):
            editor = watchlist_service.load_watchlist_editor_options("au")
        self.assertEqual(
            editor["pool_options"],
            [
                {"ticker": "ASX:ACDC", "name": "Global X Battery Tech & Lithium ETF"},
                {"ticker": "ASX:VAS", "name": "Vanguard Australian Shares Index ETF"},
            ],
        )

        with patch("utils.stock_memo_store.get_stock_memos", return_value={"ASX:VAS": "호주 지수"}) as mock_memos:
            names_result = watchlist_service.load_watchlist_names("au", "ASX:VAS,ASX:ACDC,AUDKRW")
        mock_memos.assert_called_once_with({"ASX:VAS", "ASX:ACDC"})
        self.assertEqual(names_result, {"names": {"ASX:VAS": "호주 지수", "ASX:ACDC": None}})

    def test_validate_lists_normalizes_au_tickers_and_blocks_prefix_duplicates(self):
        raw = [
            {
                "id": "list-au",
                "name": "호주 ETF",
                "country": "au",
                "stocks": [{"id": "s1", "symbol": "vas"}],
                "groups": [],
            }
        ]
        with patch("utils.stock_list_io.get_etfs", return_value=self.POOL_ROWS):
            validated = watchlist_service._validate_lists(raw, [])
        self.assertEqual(validated[0]["stocks"], [{"id": "s1", "symbol": "ASX:VAS"}])

        duplicate_raw = [
            {
                "id": "list-au",
                "name": "호주 ETF",
                "country": "au",
                "stocks": [{"id": "s1", "symbol": "vas"}, {"id": "s2", "symbol": "ASX:VAS"}],
                "groups": [],
            }
        ]
        with patch("utils.stock_list_io.get_etfs", return_value=self.POOL_ROWS):
            with self.assertRaises(ValueError):
                watchlist_service._validate_lists(duplicate_raw, [])

    def test_confirmed_regular_close_converts_us_dot_ticker_for_yahoo(self):
        import pandas as pd
        import yfinance as yf

        from services import price_service
        from utils import effective_prices

        price_service._CONFIRMED_CLOSE_CACHE.pop(("us", "BRK.B"), None)
        self.addCleanup(price_service._CONFIRMED_CLOSE_CACHE.pop, ("us", "BRK.B"), None)
        history = pd.DataFrame(
            {"Close": [490.0, 500.0]},
            index=pd.to_datetime(["2026-11-30", "2026-12-01"]),
        )
        ticker_client = type("TickerStub", (), {"history": lambda self, **kwargs: history})()
        with (
            patch.object(effective_prices, "bar_anchor", return_value=pd.Timestamp("2026-12-01")),
            patch.object(yf, "Ticker", return_value=ticker_client) as mock_ticker,
        ):
            close, change_pct = price_service.get_confirmed_regular_close("us", "BRK.B")

        mock_ticker.assert_called_once_with("BRK-B")
        self.assertEqual(close, 500.0)
        self.assertAlmostEqual(change_pct, (500.0 / 490.0 - 1.0) * 100.0)


if __name__ == "__main__":
    main()
