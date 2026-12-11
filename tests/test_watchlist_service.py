"""관심목록 호주 ETF 지원·정규화·공개 응답 형식 단위 테스트."""

from datetime import datetime, timedelta
from unittest import TestCase, main
from unittest.mock import patch
from zoneinfo import ZoneInfo

from utils import watchlist_service


class TossDaymarketSessionTest(TestCase):
    def test_daymarket_quotes_continue_after_order_cutoff_until_premarket(self):
        from services.price_service import _extended_change
        from utils.market_session import DAYMARKET, PREMARKET, is_instrument_trading_time, market_session
        from utils.realtime_quotes import _toss_us_price_entry

        et = ZoneInfo("America/New_York")
        kst = ZoneInfo("Asia/Seoul")
        for month, day, korean_hour in ((12, 7, 17), (7, 8, 16)):
            with (
                self.subTest(month=month),
                patch(
                    "utils.trading_calendar.get_trading_days",
                    side_effect=lambda start, end, country: [datetime.fromisoformat(start)],
                ),
            ):
                before_cutoff = datetime(2026, month, day, 3, 49, tzinfo=et)
                at_cutoff = before_cutoff + timedelta(minutes=1)
                before_open = at_cutoff + timedelta(minutes=9)
                at_open = before_open + timedelta(minutes=1)
                self.assertEqual(before_open.astimezone(kst).hour, korean_hour)
                self.assertTrue(is_instrument_trading_time("us", "etf", now=before_cutoff))
                for instant in (at_cutoff, before_open):
                    self.assertFalse(is_instrument_trading_time("us", "etf", now=instant))
                    session = market_session("us", now=instant)
                    self.assertEqual(session["session"], DAYMARKET)
                    self.assertEqual(session["next_change_at"], at_open.isoformat())
                self.assertEqual(market_session("us", now=at_open)["session"], PREMARKET)
                self.assertTrue(is_instrument_trading_time("us", "etf", now=at_open))
                price = _toss_us_price_entry(
                    {"close": 102, "base": 100, "tradeDateTime": before_open.isoformat()}, DAYMARKET, ""
                )
                self.assertEqual(price["lastRegularClose"], 100)
                self.assertAlmostEqual(_extended_change("us", price, DAYMARKET, before_open), 2.0)


class WatchlistHourChangeTest(TestCase):
    def test_uses_nearest_earlier_premarket_bar_and_rejects_missing_baseline(self):
        from utils.watchlist_hour_change import hourly_change_pct

        for zone, open_hour, open_minute in (("America/New_York", 9, 30), ("Asia/Seoul", 9, 0)):
            with self.subTest(zone=zone):
                now = datetime(2026, 12, 4, open_hour, open_minute + 7, tzinfo=ZoneInfo(zone))
                target = now - timedelta(hours=1)
                points = [
                    (int((target - timedelta(minutes=7)).timestamp() * 1000), 90),
                    (int((target - timedelta(minutes=2)).timestamp() * 1000), 100),
                    (int((target + timedelta(minutes=3)).timestamp() * 1000), 101),
                ]
                self.assertAlmostEqual(hourly_change_pct(points, 102, now), 2)
                self.assertIsNone(hourly_change_pct([points[0], points[2]], 102, now))

    def test_quote_response_requests_hourly_history_only_for_korean_and_us_regular_lists(self):
        from fastapi_app.routes.quotes import get_quotes
        from services import price_service

        for country, session, enabled, expected in (
            ("kor", "regular", True, True),
            ("us", "regular", True, True),
            ("us", "premarket", True, False),
            ("us", "regular", False, False),
            ("kor", "closed", True, False),
            ("au", "regular", True, False),
        ):
            with (
                self.subTest(country=country, session=session, enabled=enabled),
                patch.object(
                    price_service, "get_realtime_snapshot_with_max_age", return_value={"AAA": {"nowVal": 102}}
                ),
                patch.object(price_service, "get_realtime_cache_meta", return_value={"is_stale": False}),
                patch.object(
                    price_service,
                    "quote_session_changes",
                    return_value={"session": session, "show_extended": session == "premarket", "changes": {}},
                ),
                patch("utils.watchlist_hour_change.watchlist_hour_change", return_value=2) as hourly,
            ):
                result = get_quotes(country, "AAA", "watchlist", None, hour_change=enabled)
                self.assertEqual(result["show_hour_change"], expected)
                quote = result["quotes"]["AAA"]
                self.assertEqual("hour_change_pct" in quote, expected)
                self.assertEqual(hourly.call_count, int(expected))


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

    def test_load_us_top_market_cap_companies_filters_and_stops_early(self):
        from utils import us_stock_market_service

        calls: list[tuple[str, int, int]] = []

        def fake_fetch(market: str, start_idx: int, page_size: int, *, max_attempts: int = 3):
            calls.append((market, start_idx, page_size))
            if market == "NSQ":
                return [
                    {"symbolCode": "AAPL", "itemName": "Apple Inc", "marketCap": "3500"},
                    {
                        "symbolCode": "TQQQ",
                        "itemName": "ProShares ETF",
                        "sectorCode": "5550",
                        "marketCap": "9999",
                    },
                    {"symbolCode": "GOOGM", "itemName": "Alphabet Conv Prf", "marketCap": "9998"},
                    {"symbolCode": "MSFT", "itemName": "Microsoft Corp", "marketCap": "3200"},
                ]
            if market == "NYS":
                return [
                    {"symbolCode": "BRK B", "itemName": "Berkshire Hathaway", "marketCap": "1000"},
                    {"symbolCode": "BAC PRL", "itemName": "Bank of America PRL", "marketCap": "9997"},
                    {
                        "symbolCode": "HALT",
                        "itemName": "Halted Corp",
                        "tradableStatus": "halt",
                        "marketCap": "9996",
                    },
                    {"symbolCode": "BBD", "itemName": "Banco Bradesco Preferred ADR", "marketCap": "900"},
                ]
            return [{"symbolCode": "CBOEX", "itemName": "Amex Corp", "marketCap": "100"}]

        with patch.object(us_stock_market_service, "_fetch_us_market_value_page", side_effect=fake_fetch):
            rows = us_stock_market_service.load_us_top_market_cap_companies(2)

        self.assertEqual(
            rows,
            [
                {"ticker": "AAPL", "name": "Apple Inc", "market_cap": 3500.0},
                {"ticker": "MSFT", "name": "Microsoft Corp", "market_cap": 3200.0},
            ],
        )
        # 첫 페이지가 짧으면 해당 거래소를 끝낸다.
        self.assertEqual(calls, [("NSQ", 0, 100), ("NYS", 0, 100), ("AMX", 0, 100)])

    def test_us_market_cap_ranks_companies_with_verified_classes_before_cutoff(self):
        from utils import us_stock_market_service as service

        traded_at = "2026-12-10T16:00:00-05:00"
        market = "NASDAQ"
        pages = {
            ("NSQ", 0): [
                {"symbolCode": "SPCX", "marketCap": "1890"},
                {"symbolCode": "GOOG", "itemName": "알파벳 Class C", "marketCap": "1497", "reutersCode": "GOOG.O"},
            ],
            ("NSQ", 1): [
                {"symbolCode": "GOOGL", "itemName": "알파벳 Class A", "marketCap": "1400", "reutersCode": "GOOGL.O"},
            ],
            ("NYS", 0): [{"symbolCode": "OTHER", "itemName": "알파벳 Class B", "marketCap": "70"}],
            ("AMX", 0): [{"symbolCode": "OTHER2", "marketCap": "60"}],
        }

        def fetch(exchange, page, size, skipped):
            return [
                {"exchangeCode": market if exchange == "NSQ" else exchange, "localTradedAt": traded_at, **row}
                for row in pages.get((exchange, page), [])
            ]

        def detail(url, **kwargs):
            ticker, cap = ("GOOGL", 1400) if "/GOOGL.O/" in url else ("GOOG", 1497)
            response = service.requests.Response()
            response.status_code = 200
            response.json = lambda: {
                "symbolCode": ticker,
                "stockCodeClassificationType": "ORD",
                "currencyType": {"code": "USD"},
                "localTradedAt": traded_at,
                "marketValueFullRaw": cap,
                "countOfListedStock": cap,
                "closePriceRaw": 1,
            }
            return response

        with (
            patch.object(service, "_NAVER_US_PAGE_SIZE_MAX", 2),
            patch.object(service, "_fetch_page_skipping_bad_items", side_effect=fetch),
            patch.object(service.requests, "get", side_effect=detail),
        ):
            rows = service.load_us_top_market_cap_companies(4)

        self.assertEqual(
            [(row["ticker"], row["market_cap"]) for row in rows],
            [
                ("GOOGL", 2897),
                ("SPCX", 1890),
                ("OTHER", 70),
                ("OTHER2", 60),
            ],
        )

    def test_load_kor_top_market_cap_stocks_filters_etfs_and_keeps_preferred(self):
        from utils import kor_stock_market_service

        calls: list[tuple[str, int]] = []

        def fake_fetch(market: str, page: int, page_size: int):
            calls.append((market, page))
            if market == "KOSPI":
                return {
                    "totalCount": 500,
                    "stocks": [
                        {
                            "itemCode": "069500",
                            "stockName": "KODEX 200 ETF",
                            "stockEndType": "etf",
                            "marketValue": "9999999",
                        },
                        {
                            "itemCode": "005930",
                            "stockName": "삼성전자",
                            "stockEndType": "stock",
                            "marketValue": "4000000",
                        },
                        {
                            "itemCode": "005935",
                            "stockName": "삼성전자우",
                            "stockEndType": "stock",
                            "marketValue": "500000",
                        },
                    ],
                }
            return {
                "totalCount": 500,
                "stocks": [
                    {
                        "itemCode": "247540",
                        "stockName": "에코프로비엠",
                        "stockEndType": "stock",
                        "marketValue": "200000",
                    },
                    {"itemCode": "086520", "stockName": "에코프로", "stockEndType": "stock", "marketValue": "150000"},
                ],
            }

        with patch.object(kor_stock_market_service, "_fetch_market_value_page", side_effect=fake_fetch):
            rows = kor_stock_market_service.load_kor_top_market_cap_stocks(2)

        self.assertEqual(
            rows,
            [
                {"ticker": "005930", "name": "삼성전자", "market_cap": 4000000},
                {"ticker": "005935", "name": "삼성전자우", "market_cap": 500000},
            ],
        )
        self.assertEqual(calls, [("KOSPI", 1), ("KOSDAQ", 1)])

    def test_market_cap_tabs_public_validation_and_loader(self):
        from services import price_service
        from utils import kor_stock_market_service, us_stock_market_service

        watchlist_service._MARKET_CAP_CACHE.invalidate()
        self.addCleanup(watchlist_service._MARKET_CAP_CACHE.invalidate)

        with patch.object(price_service, "quote_session_changes", return_value={"show_extended": False}):
            public = watchlist_service._public(None)
        self.assertEqual(public["market_cap_cache_seconds"], 86400)
        self.assertEqual(
            [(tab["id"], tab["name"], tab["country"], tab["limit"]) for tab in public["market_cap_tabs"]],
            [("market-cap:us", "🇺🇸 시총", "us", 30), ("market-cap:kor", "🇰🇷 시총", "kor", 30)],
        )

        with self.assertRaises(ValueError):
            watchlist_service._validate_lists(
                [{"id": "market-cap:us", "name": "🇺🇸 시총", "country": "us", "stocks": [], "groups": []}],
                [],
            )

        with patch.object(
            us_stock_market_service,
            "load_us_top_market_cap_companies",
            return_value=[{"ticker": "AAPL", "name": "Apple Inc", "market_cap": 3500.0}],
        ) as mock_us:
            us_result = watchlist_service.load_watchlist_market_cap_top("us")
        mock_us.assert_called_once_with(30)
        self.assertEqual(
            us_result["stocks"],
            [
                {"id": "market-cap:us:SP500", "symbol": "SP500", "name": "S&P500"},
                {"id": "market-cap:us:NDX100", "symbol": "NDX100", "name": "나스닥 100"},
                {"id": "market-cap:us:AAPL", "symbol": "AAPL", "name": "Apple Inc"},
            ],
        )

        with patch.object(
            kor_stock_market_service,
            "load_kor_top_market_cap_stocks",
            return_value=[{"ticker": "005930", "name": "삼성전자", "market_cap": 4000000}],
        ) as mock_kor:
            kor_result = watchlist_service.load_watchlist_market_cap_top("kor")
        mock_kor.assert_called_once_with(30)
        self.assertEqual(
            kor_result["stocks"],
            [
                {"id": "market-cap:kor:KOSPI", "symbol": "KOSPI", "name": "코스피"},
                {"id": "market-cap:kor:KOSDAQ", "symbol": "KOSDAQ", "name": "코스닥"},
                {"id": "market-cap:kor:005930", "symbol": "005930", "name": "삼성전자"},
            ],
        )

        self.assertEqual(price_service.reference_quote_source_symbol("SP500"), "^GSPC")
        self.assertEqual(price_service.reference_quote_source_symbol("NDX100"), "^NDX")
        self.assertEqual(price_service.reference_quote_source_symbol("KOSPI"), "KGG01P")
        self.assertEqual(price_service.reference_quote_source_symbol("KOSDAQ"), "QGG01P")

        with self.assertRaises(ValueError):
            watchlist_service.load_watchlist_market_cap_top("au")

    def test_yahoo_reference_symbols_never_blacklisted_and_download_single_threaded(self):
        import pandas as pd
        import yfinance as yf

        from services import price_service
        from utils import symbol_resolution_blacklist

        for symbol in ("^GSPC", "^NDX", "DX-Y.NYB"):
            self.assertIn(symbol, symbol_resolution_blacklist.NEVER_BLACKLIST_SYMBOLS)
            symbol_resolution_blacklist.mark_failed(symbol, source="야후", reason="테스트")
            self.assertFalse(symbol_resolution_blacklist.is_blacklisted(symbol))

        frame = pd.DataFrame(
            {"Close": [27000.0, 27100.0]},
            index=pd.to_datetime(["2026-12-01", "2026-12-02"]),
        )
        with patch.object(yf, "download", return_value=frame) as mock_download:
            result = price_service._fetch_yahoo_symbol_snapshot(["^NDX"])

        mock_download.assert_called_once()
        self.assertFalse(mock_download.call_args.kwargs["threads"])
        self.assertEqual(result["^NDX"]["nowVal"], 27100.0)
        self.assertEqual(result["^NDX"]["prevClose"], 27000.0)


if __name__ == "__main__":
    main()
