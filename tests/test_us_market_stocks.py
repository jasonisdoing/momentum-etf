"""미국 시총 API 변경과 S&P 500 구성종목 수집 회귀 테스트."""

from unittest import TestCase
from unittest.mock import call, patch

import requests

from scripts import update_us_market_stocks as batch
from utils import us_stock_market_service as service


def _response(status: int, body: bytes) -> requests.Response:
    response = requests.Response()
    response.url = service.NAVER_US_STOCK_MARKET_VALUE_URL
    response.status_code = status
    response._content = body
    return response


class UsMarketStocksTest(TestCase):
    def test_reads_naver_items_with_exchange_and_page_index(self):
        response = _response(200, b'{"index":1,"size":100,"items":[{"symbolCode":"BRK B"}]}')
        with patch.object(service.requests, "get", return_value=response) as get:
            page = service._fetch_us_market_value_page("NYS", 1, 100)

        self.assertEqual(page, [{"symbolCode": "BRK B"}])
        self.assertEqual(
            get.call_args.kwargs["params"],
            {"nationType": "USA", "exchangeType": "NYSE", "sortType": "marketCap", "index": 1, "size": 100},
        )

    def test_404_does_not_retry_or_split_page(self):
        skipped: list[int] = []
        with patch.object(service.requests, "get", return_value=_response(404, b"")) as get:
            with self.assertRaisesRegex(RuntimeError, "404"):
                service._fetch_page_skipping_bad_items("NSQ", 0, 100, skipped)
        get.assert_called_once()
        self.assertEqual(skipped, [])

    def test_desktop_ranking_reads_second_page_for_top_150(self):
        items = [
            {"symbolCode": f"STOCK{index}", "itemName": "종목", "marketCap": str(1000 - index)} for index in range(150)
        ]
        with (
            patch.object(service, "load_ticker_pool_map", return_value={}),
            patch.object(service, "load_ticker_pool_type_map", return_value={}),
            patch.object(service, "load_all_holding_tickers", return_value=set()),
            patch.object(service, "_apply_us_realtime_overlay"),
            patch.object(service, "_fetch_us_market_value_page", side_effect=[items[:100], items[100:]]) as fetch,
        ):
            ranking = service.load_us_stock_market("NSQ", 150)

        self.assertEqual(ranking["count"], 150)
        self.assertEqual(ranking["rows"][-1]["ticker"], "STOCK149")
        self.assertEqual(
            fetch.call_args_list,
            [
                call("NSQ", start_idx=0, page_size=100),
                call("NSQ", start_idx=1, page_size=100),
            ],
        )

    def test_only_500_splits_a_failed_page(self):
        seen = []

        def get(_url, *, params, **_kwargs):
            index = params["index"]
            size = params["size"]
            seen.append((index, size))
            if index * size <= 15 < (index + 1) * size:
                return _response(500, b"")
            return _response(200, b'{"items":[{"symbolCode":"OK"}]}')

        skipped: list[int] = []
        with patch.object(service.requests, "get", side_effect=get), patch.object(service.time, "sleep"):
            self.assertTrue(service._fetch_page_skipping_bad_items("NSQ", 0, 100, skipped))
        self.assertEqual(skipped, [15])
        self.assertIn((1, 50), seen)

    def test_sp500_uses_spdr_names_and_groups_share_classes(self):
        response = {
            "holdings": [
                {"ticker": "GOOGL", "name": "ALPHABET INC CL A", "price_lookup_supported": True},
                {"ticker": "GOOG", "name": "ALPHABET INC CL C", "price_lookup_supported": True},
                {"ticker": "FOXA", "name": "FOX CORP CLASS A", "price_lookup_supported": True},
                {"ticker": "FOX", "name": "FOX CORP CLASS B", "price_lookup_supported": True},
                {"ticker": "USD", "name": "US DOLLAR", "price_lookup_supported": False},
            ]
        }
        with patch.object(batch, "fetch_spdr_us_holdings", return_value=response):
            rows = batch._fetch_sp500()

        self.assertEqual([row["ticker"] for row in rows], ["GOOGL", "GOOG", "FOXA", "FOX"])
        self.assertEqual(rows[0]["name"], "ALPHABET INC CL A")
        for row, volume in zip(rows, [4, 2, 3, 1], strict=True):
            row["volume"] = volume
        batch._mark_duplicate_classes(rows)
        self.assertEqual([row["ticker"] for row in rows if row["duplicate_class"]], ["GOOG", "FOX"])
