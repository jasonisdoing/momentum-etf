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

    def test_public_includes_au_country_pool_options_and_stock_names(self):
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
        with (
            patch("utils.stock_list_io.get_etfs", return_value=self.POOL_ROWS),
            patch("services.price_service.quote_session_changes", return_value={"show_extended": False}),
        ):
            result = watchlist_service._public(document)

        au_option = next(opt for opt in result["country_options"] if opt["value"] == "au")
        self.assertTrue(au_option["use_pool"])
        self.assertFalse(au_option["show_extended"])
        self.assertEqual(
            result["pool_options"]["au"],
            [
                {"ticker": "ASX:ACDC", "name": "Global X Battery Tech & Lithium ETF"},
                {"ticker": "ASX:VAS", "name": "Vanguard Australian Shares Index ETF"},
            ],
        )
        au_list = result["lists"][0]
        self.assertEqual(au_list["stocks"][0]["name"], "Vanguard Australian Shares Index ETF")
        self.assertNotIn("name", au_list["stocks"][1])
        self.assertEqual(au_list["groups"][0]["stocks"][0]["name"], "Global X Battery Tech & Lithium ETF")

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


if __name__ == "__main__":
    main()
