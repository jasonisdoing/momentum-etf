"""합성 액션의 Slack 발송과 기존 주문 스레드 연결을 외부 접속 없이 검증한다."""

import json
from contextlib import nullcontext
from datetime import datetime
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from services.broker_api_service import BrokerApiError, OrderUncertainError
from utils import slack_mock_orders as slack
from utils import strategy_mix_orders as mix
from utils import strategy_trade_orders as order_store
from utils import strategy_trade_threads as threads


class MixOrderTest(TestCase):
    def setUp(self):
        self.request = {
            "env": "live",
            "strategy_id": "mix",
            "account_id": "a1",
            "ticker": "ETF",
            "side": "buy",
            "mix_action_key": "action",
            "label": "종목",
            "quantity": 36,
            "round": None,
            "rebuy": False,
        }
        self.item = {
            "key": "action",
            "ticker": "ETF",
            "side": "buy",
            "quantity": 36,
            "title": "매수",
            "text": "종목 36주",
        }
        self.group = {"section": "today", "title": "장중", "items": [self.item]}
        self.positions = {
            "account_id": "a1",
            "country": "kor",
            "account": {"holdings": {"ETF": {"quantity": 100}}},
            "holdings": [{"ticker": "ETF", "name": "종목"}],
            "actions": {"groups": [self.group]},
        }
        self.target = {"request": self.request, "thread_ts": "root", "message_ts": "reply", "channel": "test"}
        self.signal = {"thread_ts": "root", "action_key": "action", "side": "buy", "state": "sent"}
        self.db = Mock()
        self.db.find_one.return_value = self.signal
        self.db.update_one.return_value = SimpleNamespace(matched_count=1)
        self.orders = Mock()
        self.orders.find_one.return_value = None
        self.balance = {"holdings": [{"ticker": "ETF", "quantity": 100}], "cash": 50000}
        self._real_require_api_order_enabled = order_store.require_api_order_enabled
        patches = [
            patch(
                "utils.db_manager.get_db_connection", side_effect=AssertionError("테스트에서는 DB 연결을 열지 않는다.")
            ),
            patch(
                "utils.strategy_trade_signal_lock.get_db_connection",
                side_effect=AssertionError("테스트에서는 DB 연결을 열지 않는다."),
            ),
            patch.object(slack, "_account_line", return_value="계좌 a1"),
            patch.object(mix, "signal_lock", return_value=nullcontext()),
            patch.object(mix, "_signals", return_value=self.db),
            patch.object(mix, "_orders", return_value=self.orders),
            patch.object(mix, "can_withdraw_signal", return_value=True),
            patch.object(mix, "mix_positions", return_value=self.positions),
            patch.object(mix, "account_env", return_value="live"),
            patch.object(slack, "account_env", return_value="live"),
            patch.object(mix, "require_api_order_enabled"),
            patch.object(order_store, "order_limit_lock", return_value=nullcontext()),
            patch.object(order_store, "require_api_order_enabled"),
            patch.object(mix, "account_country", return_value="kor"),
            patch.object(order_store, "is_instrument_trading_time", return_value=True),
            patch.object(order_store, "_order_venue", return_value="KRX"),
            patch.object(mix, "fetch_broker_balance", return_value=self.balance),
            patch.object(mix, "list_order_states", return_value=[]),
            patch.object(mix, "resolve_ticker_meta", return_value={"is_etf": True, "name": "종목"}),
            patch.object(mix, "resolve_order_quote", return_value=("KRX", "매도 1호가", 100, None)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_send_submits_immediate_order_and_registers_follow(self):
        stored = {}

        def _find_one(query, *args, **kwargs):
            if not stored or stored.get("_id") != query.get("_id"):
                return None
            for k, v in query.items():
                if stored.get(k) != v:
                    return None
            return dict(stored)

        def _replace_one(query, doc, upsert=False):
            stored.clear()
            stored.update(doc)

        def _update_one(query, update):
            if not _find_one(query):
                return SimpleNamespace(matched_count=0)
            stored.update(update.get("$set", {}))
            for k in update.get("$unset", {}):
                stored.pop(k, None)
            return SimpleNamespace(matched_count=1)

        self.db.find_one.side_effect = _find_one
        self.db.replace_one.side_effect = _replace_one
        self.db.update_one.side_effect = _update_one
        placed = {
            "id": "order1",
            "strategy_label": "종목",
            "quantity": 36,
            "price": 100,
            "country": "kor",
            "venue": "KRX",
            "pair_id": None,
            "status": "pending",
        }
        with (
            patch.object(mix, "get_account_settings", return_value={"name": "계좌"}),
            patch.object(mix, "get_slack_channel", return_value="test"),
            patch.object(mix, "send_thread_message", return_value="root") as main,
            patch.object(mix, "record_signal_thread") as record_thread,
            patch.object(slack, "send_thread_message", return_value="reply") as reply,
            patch.object(mix, "register_signal_thread") as register,
            patch.object(slack, "_update_message"),
            patch.object(slack, "sync_signal_thread"),
            patch("utils.strategy_trade_threads.reserve_signal_for_order", return_value=True),
            patch("utils.strategy_trade_threads.finish_order_reservation"),
            patch.object(mix, "submit_order_record", return_value=placed) as submit,
        ):
            result = mix.send_mix_order_signal("a1", "action", "buy", 36)
        self.assertFalse(result["already_sent"])
        self.assertEqual(result["order"]["id"], "order1")
        self.assertIn("합성 오늘의 액션", main.call_args.args[0])
        record_thread.assert_called_once()
        self.assertEqual(record_thread.call_args.args[0], "root")
        self.assertEqual(record_thread.call_args.args[1][0]["origin"], "manual")
        self.assertEqual(record_thread.call_args.args[1][0]["round"], None)
        self.assertEqual(reply.call_args_list[0].args[2], "root")
        self.assertEqual(register.call_args.args[2][0]["request"]["mix_action_key"], "action")
        submit_record = submit.call_args.args[0]
        self.assertEqual(submit_record["signal_origin"], mix.SOURCE_MANUAL_ORDER)
        self.assertEqual(submit_record["mix_action_key"], "action")
        self.assertEqual(stored["held_quantity"], 100.0)
        self.assertNotIn("confirmation_id", stored)

    def test_send_precheck_failure_does_not_open_slack_thread(self):
        self.db.find_one.return_value = None
        self.balance["cash"] = 100
        with (
            patch.object(mix, "send_thread_message") as main,
            patch.object(mix, "record_signal_thread") as record_thread,
            patch.object(mix, "submit_order_record") as submit,
        ):
            with self.assertRaisesRegex(BrokerApiError, "예수금"):
                mix.send_mix_order_signal("a1", "action", "buy", 36)
        main.assert_not_called()
        record_thread.assert_not_called()
        submit.assert_not_called()

    def test_mix_auto_follow_1pct_and_pending_cancel_partial_keep(self):
        base = {
            "_id": "mix1",
            "account_id": "a1",
            "pool": "mix",
            "strategy_id": "mix",
            "strategy_label": "종목",
            "round": None,
            "mix_action_key": "action",
            "ticker": "ETF",
            "country": "kor",
            "instrument_kind": "etf",
            "venue": "KRX",
            "env": "live",
            "side": "buy",
            "quantity": 36,
            "filled_quantity": 0,
            "average_fill_price": 0,
            "initial_price": 1000,
            "price": 1000,
            "status": "pending",
            "order_no": "1",
            "created_at": order_store._now().isoformat(),
            "signal_origin": mix.SOURCE_MANUAL_ORDER,
            "slack": {"auto": False, "channel": "test", "message_ts": "reply", "thread_ts": "root"},
        }
        # 1) auto_follow_orders 쿼리가 mix 주문 포함 조건($nor)으로 조회된다.
        self.orders.find.return_value = [base]
        with patch.object(order_store, "_orders", return_value=self.orders):
            found = order_store.auto_follow_orders()
        self.assertEqual(found, [base])
        query = self.orders.find.call_args.args[0]
        self.assertEqual(query["$nor"], [{"round": None, "mix_action_key": None}])

        # 2) 매수 ±1%(1010원) 내 정정·초과 미체결 취소·부분체결 유지 + 스레드 회수 정리.
        record = dict(base)
        with (
            patch.object(order_store, "_orders", return_value=self.orders),
            patch.object(order_store, "_order_strategy", side_effect=AssertionError("합성은 전략뷰를 조회하지 않는다")),
            patch.object(order_store, "refresh_account_orders"),
            patch.object(order_store, "_current_order_no", return_value="1"),
            patch.object(
                order_store,
                "_modify_remaining",
                side_effect=lambda rec, rem, px: {**rec, "price": px, "remaining": rem},
            ) as modify,
            patch.object(order_store, "cancel_order", return_value={"message": "취소됨"}) as cancel,
            patch.object(order_store, "fetch_best_quote") as quote,
        ):
            # 1000 -> 1010 (한계 1010원 이내 정정)
            self.orders.find_one.return_value = dict(record)
            quote.return_value = {"bid": 1010, "ask": 1015}
            res = order_store.follow_record("mix1")
            self.assertEqual(res["follow_action"], "modified")
            modify.assert_called_once_with(record, 36, 1010)

            # 1020 (1% 초과) + 전량 미체결(pending) -> 취소
            modify.reset_mock()
            canceled_doc = {**record, "price": 1010, "status": "canceled", "filled_quantity": 0}
            self.orders.find_one.side_effect = [
                {**record, "price": 1010},
                {**record, "price": 1010},
                canceled_doc,
            ]
            quote.return_value = {"bid": 1020, "ask": 1025}
            res_cancel = order_store.follow_record("mix1")
            cancel.assert_called_once()
            self.assertEqual(res_cancel["follow_action"], "canceled")

            # 부분체결(partial) + 1020(초과) -> 취소하지 않고 한계 1010까지만 정정/유지
            cancel.reset_mock()
            partial_doc = {**record, "price": 1000, "status": "partial", "filled_quantity": 10}
            self.orders.find_one.side_effect = None
            self.orders.find_one.return_value = partial_doc
            res_partial = order_store.follow_record("mix1")
            cancel.assert_not_called()
            modify.assert_called_once_with(partial_doc, 26, 1010)
            self.assertEqual(res_partial["follow_action"], "modified")

            # 매도 -1%(990원) 한계 검증: 980원 부분체결은 취소하지 않고 990원으로 정정
            sell_doc = {
                **record,
                "side": "sell",
                "initial_price": 1000,
                "price": 1000,
                "status": "partial",
                "filled_quantity": 10,
            }
            self.orders.find_one.return_value = sell_doc
            quote.return_value = {"bid": 975, "ask": 980}
            modify.reset_mock()
            res_sell_partial = order_store.follow_record("mix1")
            cancel.assert_not_called()
            modify.assert_called_once_with(sell_doc, 26, 990)
            self.assertEqual(res_sell_partial["follow_action"], "modified")

        # 한계 초과 취소 회수 시 합성 신호 기록을 지운다.
        with (
            patch.object(slack, "mark_slack_notified"),
            patch.object(slack, "release_signal_reservation"),
            patch.object(slack, "withdraw_signal", return_value=True) as withdraw,
            patch("utils.strategy_trade_notify.forget_signal_log") as forget_log,
        ):
            slack._withdraw_canceled_follow(record, {"status": "canceled", "filled_quantity": 0})
        withdraw.assert_called_once()
        forget_log.assert_not_called()
        self.db.delete_one.assert_called_once_with({"_id": {"account_id": "a1", "ticker": "ETF"}, "thread_ts": "root"})

    def test_duplicate_and_unconfirmed_signal_do_not_send(self):
        with patch.object(mix, "send_thread_message") as send:
            self.assertTrue(mix.send_mix_order_signal("a1", "action", "buy", 36)["already_sent"])
            self.signal["state"] = "sending"
            with self.assertRaisesRegex(BrokerApiError, "발송 결과"):
                mix.send_mix_order_signal("a1", "action", "buy", 36)
        send.assert_not_called()

    def test_withdraw_reuses_slack_path_for_existing_signal(self):
        self.signal["name"] = "종목"
        messages = Mock()
        messages.find_one.return_value = {}
        messages.update_one.return_value = SimpleNamespace(matched_count=1)
        with (
            patch.object(threads, "_messages", return_value=messages),
            patch.object(threads, "_signal_thread_has_orders", return_value=False),
            patch.object(threads, "resume_withdrawal") as resume,
        ):
            mix.withdraw_mix_order_signal("a1", "ETF", "root")
        claim = messages.update_one.call_args.args[1]["$set"]
        self.assertIn("종목 매수", claim["withdrawal_text"])
        self.assertNotIn("None호", claim["withdrawal_text"])
        resume.assert_called_once_with("root")
        self.db.delete_one.assert_called_once_with(
            {
                "_id": {"account_id": "a1", "ticker": "ETF"},
                "thread_ts": "root",
                "state": "sent",
            }
        )

    def test_stale_or_ordered_signal_cannot_be_withdrawn(self):
        with patch.object(mix, "withdraw_signal") as withdraw:
            self.db.find_one.return_value = None
            with self.assertRaisesRegex(BrokerApiError, "다른 신호"):
                mix.withdraw_mix_order_signal("a1", "ETF", "old")
            withdraw.assert_not_called()
            self.db.find_one.return_value = {**self.signal, "name": "종목"}
            withdraw.return_value = False
            with self.assertRaisesRegex(BrokerApiError, "회수할 수 없습니다"):
                mix.withdraw_mix_order_signal("a1", "ETF", "root")
        self.db.delete_one.assert_not_called()

    def test_screen_hides_withdraw_when_order_already_exists(self):
        self.db.find.return_value = [self.signal]
        with patch.object(mix, "can_withdraw_signal", return_value=False):
            self.assertEqual(
                mix.mix_order_signals("a1", [self.group], self.positions["account"]),
                {"action": {"state": "sent", "withdraw_key": None}},
            )

    def test_filled_order_shows_pending_sync_until_balance_updates(self):
        # 1) 체결되었지만 portfolio_master 보유 수량이 주문 전 그대로(100주)면 동기화 대기 상태를 반환한다.
        self.db.find.return_value = [{**self.signal, "held_quantity": 100.0}]
        self.orders.find_one.return_value = {
            "status": "filled",
            "filled_quantity": 36,
            "updated_at": "2026-12-02T09:20:00+09:00",
        }
        self.assertEqual(
            mix.mix_order_signals("a1", [self.group], self.positions["account"]),
            {"action": {"state": "filled_pending_sync", "withdraw_key": None}},
        )

        # 2) 잔고 동기화로 보유 수량이 바뀌면(부분체결 반영 등) 대기 배지를 내린다.
        synced_account = {"holdings": {"ETF": {"quantity": 110}}}
        self.assertEqual(mix.mix_order_signals("a1", [self.group], synced_account), {})

        # 3) held_quantity 기록 이전 신호는 계좌 updated_at 과 주문 완료 시각을 비교한다.
        self.db.find.return_value = [self.signal]
        stale_account = {"holdings": {"ETF": {"quantity": 100}}, "updated_at": "2026-12-02T09:10:00+09:00"}
        self.assertEqual(
            mix.mix_order_signals("a1", [self.group], stale_account),
            {"action": {"state": "filled_pending_sync", "withdraw_key": None}},
        )
        fresh_account = {"holdings": {"ETF": {"quantity": 100}}, "updated_at": "2026-12-02T09:25:00+09:00"}
        self.assertEqual(mix.mix_order_signals("a1", [self.group], fresh_account), {})

        # 4) 체결 수량이 0인 만료/취소 주문은 동기화 대기 상태로 보이지 않는다.
        self.orders.find_one.return_value = {
            "status": "expired",
            "filled_quantity": 0,
            "updated_at": "2026-12-02T09:20:00+09:00",
        }
        self.assertEqual(mix.mix_order_signals("a1", [self.group], stale_account), {})

    def test_closed_session_blocks_send_and_previously_sent_order(self):
        with (
            patch.object(order_store, "is_instrument_trading_time", return_value=False),
            patch.object(mix, "send_thread_message") as send,
            patch.object(mix, "resolve_order_quote") as quote,
            patch.object(mix, "submit_order_record") as submit,
        ):
            with self.assertRaisesRegex(BrokerApiError, "거래 시간이 아닙니다"):
                mix.send_mix_order_signal("a1", "action", "buy", 36)
            with self.assertRaisesRegex(BrokerApiError, "거래 시간이 아닙니다"):
                mix.resolve_mix_order(self.request, "root")
            with self.assertRaisesRegex(BrokerApiError, "거래 시간이 아닙니다"):
                mix.place_mix_order(self.request, self.target, {}, "view")
        send.assert_not_called()
        quote.assert_not_called()
        submit.assert_not_called()

    def test_us_extended_sessions_use_common_schedule(self):
        from utils.market_session import is_instrument_trading_time

        zone = ZoneInfo("America/New_York")
        self.positions["country"] = "us"
        for hour, minute in ((7, 0), (17, 0), (21, 0)):
            with (
                self.subTest(hour=hour),
                patch.object(mix, "account_country", return_value="us"),
                patch.object(mix, "_now", return_value=datetime(2026, 11, 17, hour, minute, tzinfo=zone)),
                patch("utils.trading_calendar.get_trading_days", return_value=[True]),
                patch.object(order_store, "is_instrument_trading_time", side_effect=is_instrument_trading_time),
                patch.object(mix, "resolve_us_exchange", return_value="OQ"),
            ):
                self.assertEqual(mix.resolve_mix_order(self.request, "root")["quantity"], 36)

    def test_submit_rechecks_venue_after_confirmation(self):
        with (
            patch.object(order_store, "_order_venue", return_value="KRX"),
            patch.object(order_store, "_orders") as records,
            patch.object(order_store, "place_limit_order") as place,
        ):
            with self.assertRaisesRegex(BrokerApiError, "거래소가 바뀌었습니다"):
                order_store.submit_order_record({"venue": "NXT", "strategy_label": "종목"}, "buy", 100)
        records.assert_not_called()
        place.assert_not_called()

    def test_tomorrows_action_can_be_ordered(self):
        self.group["section"] = "later"
        self.assertEqual(mix.resolve_mix_order(self.request, "root")["quantity"], 36)

    def test_common_slack_modal_uses_latest_quantity_and_terms(self):
        self.item["quantity"] = 16
        with patch.object(slack, "_update_view") as update:
            slack.fill_confirm_modal({"target": self.target, "view_id": "view"})
        view = update.call_args.args[1]
        summary = view["blocks"][0]["text"]["text"]
        self.assertIn("16주 매수", summary)
        self.assertIn("지정가 100원", summary)
        self.assertNotIn("1호가", summary)
        self.assertNotIn("신호 가격 비교 없음", summary)
        metadata = json.loads(view["private_metadata"])
        self.assertEqual(metadata["confirmed"], {"quantity": 16, "price": 100, "venue": "KRX"})
        self.assertEqual(metadata["confirmation_id"], "view")

    def test_recheck_and_one_use_confirmation(self):
        terms = {"quantity": 36, "price": 100, "venue": "KRX"}
        with patch.object(mix, "submit_order_record") as submit:
            self.item["quantity"] = 16
            with self.assertRaises(mix.MixOrderChangedError):
                mix.place_mix_order(self.request, self.target, terms, "view")
            self.item["quantity"] = 36
            mix.place_mix_order(self.request, self.target, terms, "view")
            self.assertEqual(submit.call_args.args[0]["quantity"], 36)
            self.db.update_one.return_value = SimpleNamespace(matched_count=0)
            with self.assertRaises(mix.MixOrderChangedError):
                mix.place_mix_order(self.request, self.target, terms, "view")
        self.assertEqual(submit.call_count, 1)

    def test_partial_fill_and_out_of_sync_balance_are_blocked(self):
        with patch.object(mix, "list_order_states", return_value=[{"ticker": "ETF", "status": "partial"}]):
            with self.assertRaisesRegex(BrokerApiError, "미체결"):
                mix.resolve_mix_order(self.request, "root")
        self.balance["holdings"][0]["quantity"] = 120
        with self.assertRaisesRegex(BrokerApiError, "잔고 동기화"):
            mix.resolve_mix_order(self.request, "root")
        self.positions["account"]["holdings"]["ETF"]["quantity"] = 120
        self.item["quantity"] = 16
        self.assertEqual(mix.resolve_mix_order(self.request, "root")["quantity"], 16)

    def test_failed_precheck_preserves_confirmation_and_does_not_submit(self):
        with (
            patch.object(mix, "resolve_mix_order", side_effect=BrokerApiError("조회 통신 실패")),
            patch.object(mix, "submit_order_record") as submit,
        ):
            with self.assertRaises(order_store.OrderPrecheckError):
                mix.place_mix_order(self.request, self.target, {}, "confirmation")
        self.db.update_one.assert_not_called()
        submit.assert_not_called()

    def test_mix_ignores_daily_trade_limits_and_checks_only_order_enabled_switch(self):
        with (
            patch.object(mix, "require_api_order_enabled", side_effect=self._real_require_api_order_enabled),
            patch.object(order_store, "require_api_order_enabled", side_effect=self._real_require_api_order_enabled),
            patch.object(order_store, "_today_api_orders", side_effect=AssertionError("일일 한도 조회 금지")),
            patch.object(order_store, "load_account_docs") as docs,
            patch.object(order_store, "_orders") as orders_col,
            patch.object(
                order_store,
                "place_limit_order",
                return_value={"order_no": "1", "message": "접수", "status": "pending", "filled_quantity": 0},
            ),
            patch.object(order_store, "serialize_order", side_effect=lambda row: row),
        ):
            # 일일 건수·금액 한도가 비어 있어도 주문허용 스위치가 켜져 있으면 합성 사전검사·제출이 통과한다.
            docs.return_value = [
                {
                    "account_id": "a1",
                    "api_order_enabled": True,
                    "api_order_max_count": None,
                    "api_order_max_amount": None,
                }
            ]
            orders_col.return_value = Mock(insert_one=Mock(return_value=SimpleNamespace(inserted_id="rec-1")))
            prepared = mix.resolve_mix_order(self.request, "root")
            self.assertEqual(prepared["quantity"], 36)
            order_store.submit_order_record(
                {
                    "env": "live",
                    "account_id": "a1",
                    "pool": "mix",
                    "strategy_id": "mix",
                    "round": None,
                    "mix_action_key": "action",
                    "ticker": "ETF",
                    "strategy_label": "종목",
                    "country": "kor",
                    "instrument_kind": "etf",
                    "quantity": 36,
                    "venue": "KRX",
                    "slack": {"channel": "test", "thread_ts": "root", "message_ts": "reply"},
                },
                "buy",
                100,
            )

            # 반대로 주문허용 스위치가 꺼져 있으면 합성은 차단된다.
            docs.return_value = [{"account_id": "a1", "api_order_enabled": False}]
            with self.assertRaisesRegex(BrokerApiError, "주문 허용"):
                mix.resolve_mix_order(self.request, "root")

    def test_sell_uses_common_submission_and_cancel_controls(self):
        self.request["side"] = self.signal["side"] = self.item["side"] = "sell"
        terms = {"quantity": 36, "price": 100, "venue": "KRX"}
        target = {**self.target, "confirmed": terms, "confirmation_id": "view"}
        inserted = SimpleNamespace(inserted_id="record")
        store = Mock()
        store.insert_one.return_value = inserted
        store.find_one.return_value = {
            "_id": "record",
            "env": "live",
            "round": None,
            "created_at": order_store._now().isoformat(),
            "strategy_label": "종목",
            "side": "sell",
            "ticker": "ETF",
            "country": "kor",
            "quantity": 36,
            "price": 100,
            "filled_quantity": 0,
            "average_fill_price": 0,
            "status": "pending",
            "venue": "KRX",
        }
        with (
            patch.object(mix, "resolve_order_quote", return_value=("KRX", "매수 1호가", 100, None)),
            patch.object(order_store, "_orders", return_value=store),
            patch.object(order_store, "place_limit_order", return_value={"order_no": "123", "message": ""}) as broker,
            patch.object(slack, "_update_message") as update,
            patch.object(slack, "send_thread_message") as send,
            patch.object(slack, "sync_signal_thread"),
        ):
            slack._place(target)
        broker.assert_called_once_with("a1", "sell", "ETF", 36, 100, "KRX")
        self.assertEqual(store.insert_one.call_args.args[0]["mix_action_key"], "action")
        self.assertIn("주문 접수", send.call_args.args[0])
        # 접수 뒤 메시지에는 공용 주문 조작 버튼(호가 정정·주문 취소)이 남는다.
        actions = [element["action_id"] for element in update.call_args.args[1][-1]["elements"]]
        self.assertEqual(actions, [slack.MODIFY_ACTION_ID, slack.CANCEL_ACTION_ID])

    def test_indeterminate_record_remains_active_after_refresh(self):
        self.orders.find.return_value = [
            {
                "_id": "uncertain",
                "account_id": "a1",
                "country": "kor",
                "mix_action_key": "action",
                "status": "submitting",
                "order_no": None,
                "created_at": "2025-01-03T10:00:00+09:00",
            }
        ]
        with (
            patch.object(order_store, "_orders", return_value=self.orders),
            patch.object(order_store, "list_order_states", return_value=[]),
            patch.object(
                order_store, "_now", return_value=datetime(2025, 1, 3, 10, 0, 5, tzinfo=ZoneInfo("Asia/Seoul"))
            ),
        ):
            order_store.refresh_account_orders("a1")
        self.orders.update_one.assert_not_called()

    def test_indeterminate_submission_keeps_button_off(self):
        target = {**self.target, "confirmed": {}, "confirmation_id": "view"}
        with (
            patch.object(mix, "place_mix_order", side_effect=OrderUncertainError("접수 불명")),
            patch.object(slack, "_update_message") as update,
            patch.object(slack, "send_thread_message") as send,
        ):
            slack._place(target)
        self.assertIn("접수 여부", send.call_args.args[0])
        self.assertTrue(all(block["type"] != "actions" for block in update.call_args.args[1]))


class OverseasOrderStateTest(TestCase):
    """실제 활성 여부가 신호 차단과 주문 결과에 일관되게 반영되는지 검증한다."""

    def setUp(self):
        from services import broker_trade_service as broker
        from services import meritz_api_service as meritz

        self.broker, self.meritz = broker, meritz
        self.raw = {
            "oder_date": "20261124",
            "oder_no": 776692,
            "orgl_oder_no": 0,
            "iscd": "DIVB.AX",
            "iscd_name": "DIVB",
            "seln_byov_clcd": "2",
            "odqt": 3,
            "cntg_qty": 0,
            "ncnt_qty": 0,
            "oder_able_qty": 0,
            "cncl_cnfr_qty": 0,
            "ovrs_stck_oder_stat_cls_code": "0",
            "ovrs_stck_oder_prc": 67.91,
            "cntg_crnc_prc": 0,
            "oder_rctf_cncl_cls_code": "0",
        }
        self.history = {
            **meritz._us_today_order_row(self.raw),
            "status": "pending",
            "unfilled_quantity": 3,
            "current_order_no": "776692",
        }
        self.today = [self.raw]
        self.store = Mock()
        self.store.find_one.return_value = None
        self.store.find.return_value = []
        self._real_require_api_order_enabled = order_store.require_api_order_enabled
        patches = [
            patch.object(
                broker, "_account_doc", return_value={"country_code": "us", "broker_api": {"provider": "MERITZ"}}
            ),
            patch.object(broker, "list_day_orders", side_effect=lambda account, day: [dict(self.history)]),
            patch.object(meritz, "_get", side_effect=lambda *args: {"rsp_cd": "0000", "data": self.today}),
            patch.object(mix, "_orders", return_value=self.store),
            patch.object(mix, "list_order_states", side_effect=broker.list_order_states),
            patch.object(mix, "broker_order_date", return_value="20261124"),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_confirmed_inactive_day_order_allows_new_signal(self):
        mix._require_no_open_order("a1", "DIVB", "us")
        row = self.broker.list_order_states("a1", "20261124")[0]
        self.assertEqual((row["status"], row["unfilled_quantity"]), ("expired", 0))

    def test_live_or_partially_filled_order_blocks_new_signal(self):
        for filled, remaining in ((0, 3), (1, 2)):
            with self.subTest(filled=filled):
                self.raw.update(cntg_qty=filled, ncnt_qty=remaining, oder_able_qty=remaining)
                with self.assertRaisesRegex(BrokerApiError, "미체결"):
                    mix._require_no_open_order("a1", "DIVB", "us")

    def test_partial_expiry_preserves_fills(self):
        self.raw.update(cntg_qty=1, cntg_crnc_prc=67.91)
        row = self.broker.list_order_states("a1", "20261124")[0]
        self.assertEqual((row["status"], row["filled_quantity"], row["average_fill_price"]), ("expired", 1, 67.91))
        mix._require_no_open_order("a1", "DIVB", "us")

    def test_missing_or_failed_current_query_does_not_assume_expiry(self):
        self.today.clear()
        with self.assertRaisesRegex(BrokerApiError, "상태 확인"):
            mix._require_no_open_order("a1", "DIVB", "us")
        with patch.object(self.meritz, "_get", side_effect=BrokerApiError("연결 실패")):
            with self.assertRaisesRegex(BrokerApiError, "연결 실패"):
                mix._require_no_open_order("a1", "DIVB", "us")

    def test_inconsistent_quantities_do_not_allow_new_signal(self):
        self.raw["oder_able_qty"] = 3
        with self.assertRaisesRegex(BrokerApiError, "서로 다릅니다"):
            mix._require_no_open_order("a1", "DIVB", "us")
        self.raw["oder_able_qty"] = 0
        self.history["filled_quantity"] = 1
        with self.assertRaisesRegex(BrokerApiError, "체결 수량"):
            mix._require_no_open_order("a1", "DIVB", "us")

    def test_amended_active_order_blocks_original_order(self):
        self.today.append({**self.raw, "oder_no": 776693, "orgl_oder_no": 776692, "ncnt_qty": 3, "oder_able_qty": 3})
        row = self.broker.list_order_states("a1", "20261124")[0]
        self.assertEqual((row["order_no"], row["current_order_no"], row["status"]), ("776692", "776693", "pending"))
        with self.assertRaisesRegex(BrokerApiError, "미체결"):
            mix._require_no_open_order("a1", "DIVB", "us")

    def test_new_active_order_missing_from_history_is_still_blocked(self):
        self.today.append({**self.raw, "oder_no": 776700, "ncnt_qty": 3, "oder_able_qty": 3})
        with self.assertRaisesRegex(BrokerApiError, "미체결"):
            mix._require_no_open_order("a1", "DIVB", "us")

    def test_same_order_number_on_another_date_does_not_prove_expiry(self):
        self.raw["oder_date"] = "20261125"
        with self.assertRaisesRegex(BrokerApiError, "상태 확인"):
            mix._require_no_open_order("a1", "DIVB", "us")

    def test_order_refresh_uses_actual_state_and_keeps_live_order_after_session(self):
        self.store.find.return_value = [
            {
                "_id": "record",
                "account_id": "a1",
                "country": "us",
                "order_no": "776692",
                "created_at": "2026-11-24T12:01:17+09:00",
                "status": "pending",
            }
        ]
        with (
            patch.object(order_store, "_orders", return_value=self.store),
            patch.object(order_store, "list_order_states", side_effect=self.broker.list_order_states),
            patch.object(order_store, "is_order_open", side_effect=AssertionError("시각만으로 만료시키면 안 된다")),
        ):
            order_store.refresh_account_orders("a1")
            self.assertEqual(self.store.update_one.call_args.args[1]["$set"]["status"], "expired")
            self.raw.update(ncnt_qty=3, oder_able_qty=3)
            order_store.refresh_account_orders("a1")
            self.assertEqual(self.store.update_one.call_args.args[1]["$set"]["status"], "pending")

    def test_incorrectly_expired_api_order_still_blocks_trade_strategy(self):
        from utils import strategy_trade_ledger as ledger

        self.raw.update(ncnt_qty=3, oder_able_qty=3)
        rows = self.broker.list_order_states("a1", "20261124")
        with patch.object(order_store, "_orders", return_value=self.store):
            result = ledger._manual_orders(rows, ["DIVB"], {("20261124", "776692"): "manual_order"}, "a1")
        self.assertEqual(result["DIVB"][0]["source"], "api")
        strategy = {"manual_orders": result["DIVB"], "label": "DIVB"}
        with self.assertRaisesRegex(BrokerApiError, "미체결"):
            order_store._require_no_manual_order(strategy, "buy")


class MeritzUsSymbolFormatTest(TestCase):
    """메리츠 해외 심볼(BRK.B ↔ BRK-B) 요청 변환과 응답 파싱을 검증한다."""

    def test_symbol_helpers_convert_between_hyphen_and_dot(self):
        from services import meritz_api_service as meritz

        self.assertEqual(meritz._to_meritz_us_symbol("BRK-B"), "BRK.B")
        self.assertEqual(meritz._to_meritz_us_symbol("AAPL"), "AAPL")
        self.assertEqual(meritz._from_meritz_us_iscd("BRK.B.NY"), "BRK-B")
        self.assertEqual(meritz._from_meritz_us_iscd("BRK.B"), "BRK-B")
        self.assertEqual(meritz._from_meritz_us_iscd("DIVB.AX"), "DIVB")

    def test_us_requests_send_dot_symbol_and_responses_restore_hyphen(self):
        from services import meritz_api_service as meritz

        def fake_resolve(account_id, method, path, *, success=None, params=None, body=None):
            self.assertEqual(params["iscd"], "BRK.B")
            return {"data": {"iscd": "BRK.B" if params["mrkt_cls_code"] == "NY" else ""}}

        with patch.object(meritz, "_request", side_effect=fake_resolve):
            self.assertEqual(meritz.resolve_us_exchange("a1", "BRK-B"), "NY")

        quote_payload = {
            "askp1": "500.10",
            "bidp1": "500.00",
            "askp_rsqn1": "10",
            "bidp_rsqn1": "12",
            "korea_hour": "235000",
            "prdy_clpr": "499.00",
            **{f"askp{i}": "0" for i in range(2, 11)},
            **{f"bidp{i}": "0" for i in range(2, 11)},
        }
        with patch.object(meritz, "_request", return_value={"data": quote_payload}) as mock_req:
            quote = meritz.fetch_us_best_quote("a1", "BRK-B", "NY")
            self.assertEqual(quote["ask"], 500.10)
            self.assertEqual(mock_req.call_args.kwargs["params"]["iscd"], "BRK.B")

        with patch.object(
            meritz, "_request", return_value={"data": {"warn_cls_code": "0", "oder_no": 12345}, "rsp_msg": "ok"}
        ) as mock_req:
            meritz.place_us_limit_order("a1", "buy", "BRK-B", 1, 500.0, "NY")
            self.assertEqual(mock_req.call_args.kwargs["body"]["ovrs_stck_symb_iscd"], "BRK.B")

        history_row = {
            "oder_date": "20261201",
            "oder_no": 1001,
            "orgl_oder_no": 0,
            "iscd": "BRK.B.NY",
            "kor_isnm": "버크셔 해서웨이 B",
            "seln_byov_clcd": "2",
            "oder_dqty": 1,
            "ovrs_stck_oder_prc": 500.0,
            "cntg_dqty": 1,
            "cntg_crnc_prc": 500.0,
            "cntg_ymdh": "2026-12-01 00:10:00",
            "ovrs_stck_oder_stat_cls_code": "0",
            "oder_rctf_cncl_cls_code": "0",
            "aspr_type_code": "01",
        }
        self.assertEqual(meritz._us_row_from_history(history_row)["symbol"], "BRK-B")

        today_row = {
            "oder_date": "20261201",
            "oder_no": 1001,
            "orgl_oder_no": 0,
            "iscd": "BRK.B.NY",
            "iscd_name": "버크셔 해서웨이 B",
            "seln_byov_clcd": "2",
            "odqt": 1,
            "cntg_qty": 0,
            "ncnt_qty": 1,
            "oder_able_qty": 1,
            "cncl_cnfr_qty": 0,
            "ovrs_stck_oder_stat_cls_code": "0",
            "ovrs_stck_oder_prc": 500.0,
            "cntg_crnc_prc": 0,
            "oder_rctf_cncl_cls_code": "0",
        }
        self.assertEqual(meritz._us_today_order_row(today_row)["ticker"], "BRK-B")
