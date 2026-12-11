"""사고팔기 수동 주문과 신호 생명주기 회귀 검증. 외부 전송·주문·DB는 사용하지 않는다."""

import base64
import json
import time
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from datetime import date, datetime, timedelta
from io import StringIO
from threading import Event, Lock, Thread
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import requests
from pymongo.errors import DuplicateKeyError

from scripts import slack_mock_order_notify as order_job
from services import meritz_api_service as meritz
from services.broker_api_service import BrokerApiError, OrderUncertainError
from utils import slack_mock_orders as slack
from utils import strategy_trade_ledger as ledger
from utils import strategy_trade_notify as notify
from utils import strategy_trade_orders as orders
from utils import strategy_trade_service as trade_service
from utils import strategy_trade_signal_lock as locking
from utils import strategy_trade_threads as threads
from utils.strategy_trade_ledger import _day_trades

_REAL_SEND_ORDER_MESSAGES = slack.send_signal_order_messages
_REAL_LOAD_SENT_LOG = notify._load_sent_log
_REAL_SAVE_SENT_LOG = notify._save_sent_log
_REAL_CLOSE_THREADS = slack.close_session_threads
_REAL_SEND_THREAD_MESSAGE = threads.send_thread_message


class MemoryCollection:
    """테스트에서 실제 선점 경합을 만드는 최소 원자 저장소."""

    def __init__(self):
        self.docs = []
        self.lock = Lock()

    def matches(self, doc, query):
        for key, expected in query.items():
            if key == "$nor":
                if any(self.matches(doc, item) for item in expected):
                    return False
                continue
            if key == "$or":
                if not any(self.matches(doc, item) for item in expected):
                    return False
                continue
            value = doc
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if isinstance(expected, dict):
                for op, target in expected.items():
                    if op == "$ne" and value == target:
                        return False
                    if op == "$exists" and (value is not None) != target:
                        return False
                    if op == "$gte" and (value is None or value < target):
                        return False
                    if op == "$gt" and (value is None or value <= target):
                        return False
                    if op == "$lt" and (value is None or value >= target):
                        return False
                    if op == "$in" and value not in target:
                        return False
            elif value != expected:
                return False
        return True

    def find(self, query, projection=None):
        with self.lock:
            return deepcopy([d for d in self.docs if self.matches(d, query)])

    def find_one(self, query, projection=None):
        result = self.find(query)
        return result[0] if result else None

    def insert_one(self, doc):
        with self.lock:
            if "_id" in doc and any(d.get("_id") == doc["_id"] for d in self.docs):
                raise DuplicateKeyError("중복")
            from bson import ObjectId

            doc.setdefault("_id", ObjectId())
            self.docs.append(deepcopy(doc))
            return SimpleNamespace(inserted_id=doc["_id"])

    def delete_one(self, query):
        with self.lock:
            index = next((i for i, d in enumerate(self.docs) if self.matches(d, query)), None)
            if index is None:
                return SimpleNamespace(deleted_count=0)
            del self.docs[index]
            return SimpleNamespace(deleted_count=1)

    def update_one(self, query, update, upsert=False):
        with self.lock:
            for doc in self.docs:
                if self.matches(doc, query):
                    self.apply_update(doc, update)
                    return SimpleNamespace(matched_count=1)
            if upsert:
                doc = deepcopy(query)
                self.apply_update(doc, update)
                self.docs.append(doc)
        return SimpleNamespace(matched_count=0)

    @staticmethod
    def apply_update(doc, update):
        for operator, changes in update.items():
            for key, value in changes.items():
                node = doc
                parts = key.split(".")
                for part in parts[:-1]:
                    node = node.setdefault(part, {})
                if operator == "$set":
                    node[parts[-1]] = deepcopy(value)
                elif operator == "$unset":
                    node.pop(parts[-1], None)


class ManualOrdersTest(TestCase):
    def setUp(self):
        self.config = MemoryCollection()
        self.messages = MemoryCollection()
        self.orders = MemoryCollection()
        self.sent = {}
        self.failures = {}
        self.strategy = {
            "strategy_id": "s1",
            "account_id": "a1",
            "account_name": "계좌",
            "pool": "test",
            "ticker": "ETF",
            "label": "종목",
            "country": "kor",
            "instrument_kind": "etf",
            "config": {"trigger_pct": 8, "mode": "manual"},
            "index": {"close": 100, "prev_close": 110, "name": "지수"},
            "status": {"held_count": 0, "last_buy_price": None, "first_entry_time": "09:20"},
            "manual_orders": [],
            "fill_events": [],
            "rounds": [
                {
                    "round": 1,
                    "held": False,
                    "is_next": True,
                    "ticker": "ETF",
                    "name": "종목",
                    "buy_limit": None,
                    "buy_index": None,
                    "sell_limit": None,
                    "close": 100,
                    "quantity": 10,
                    "buy_reached": True,
                    "sell_reached": False,
                    "close_entry": True,
                    "rebuy_after_sell": False,
                    "cash_short": False,
                    "budget_short": False,
                    "fill_price": None,
                }
            ],
        }
        self.payload = {"account_id": "a1", "strategy_id": "s1", "side": "buy", "round": 1}
        patches = [
            patch("utils.db_manager.get_db_connection", side_effect=AssertionError("외부 DB 금지")),
            patch("utils.strategy_trade_signal_lock.get_db_connection", return_value={"system_config": self.config}),
            patch.object(threads, "_messages", return_value=self.messages),
            patch.object(orders, "_orders", return_value=self.orders),
            patch.object(orders, "_order_strategy", side_effect=lambda *a, **k: deepcopy(self.strategy)),
            patch.object(
                notify,
                "load_settings",
                return_value={
                    "strategies": {"s1": {"account_id": "a1", "pool": "test", "ticker": "ETF"}},
                    "accounts": {"a1": {"slack_enabled": True}},
                },
            ),
            patch.object(notify, "_load_sent_log", side_effect=lambda: deepcopy(self.sent)),
            patch.object(notify, "_save_sent_log", side_effect=self.save),
            patch.object(notify, "_load_order_failures", side_effect=lambda: deepcopy(self.failures)),
            patch.object(notify, "record_order_failure", side_effect=self._record_failure),
            patch.object(notify, "clear_order_failure", side_effect=self._clear_failure),
            patch.object(notify, "build_message", return_value="신호"),
            patch.object(orders, "buy_amount_limit_preview", return_value=None),
            patch.object(orders, "find_duplicate_order", return_value=None),
            patch.object(orders, "is_instrument_trading_time", return_value=True),
            patch.object(orders, "active_order_keys", return_value=set()),
            patch.object(notify, "refresh_all_ledgers", return_value={}),
            patch.object(
                notify,
                "load_views_where",
                side_effect=lambda *a, **k: {"strategies": [deepcopy(self.strategy)], "errors": {}},
            ),
            patch.object(notify, "_can_notify", return_value=True),
            patch.object(notify, "_session_closed", return_value=False),
            patch.object(
                threads,
                "open_signal_threads",
                side_effect=lambda roots: self.messages.find(
                    {"signal_used": {"$ne": True}, "withdrawal_done": {"$ne": True}}
                ),
            ),
            patch.object(slack, "close_session_threads", return_value=0),
            patch.object(slack, "send_signal_order_messages", return_value=1),
            patch.object(orders, "place_limit_order", side_effect=AssertionError("실제 주문 금지")),
            patch.object(threads, "send_slack_message_v2", side_effect=AssertionError("실제 Slack 금지")),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.sender = Mock(side_effect=self.send)
        for p in (
            patch.object(threads, "send_thread_message", self.sender),
            patch.object(notify, "_send_live_message", self.sender),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _record_failure(self, strategy_id, round_no, side, reason, *, amount_limit_hold_krw=None):
        self.failures[notify._failure_key(strategy_id, round_no, side)] = {
            "strategy_id": strategy_id,
            "round": round_no,
            "side": side,
            "reason": str(reason).strip(),
            "at": datetime.now(notify.KST).isoformat(),
            **({"amount_limit_hold_krw": amount_limit_hold_krw} if amount_limit_hold_krw is not None else {}),
        }

    def _clear_failure(self, strategy_id, round_no, side, *, hold_only=False):
        key = notify._failure_key(strategy_id, round_no, side)
        if not hold_only or self.failures.get(key, {}).get("amount_limit_hold_krw") is not None:
            self.failures.pop(key, None)

    def save(self, value):
        if isinstance(value, notify._SentLog):
            for key in value.saved:
                if key not in value:
                    self.sent.pop(key, None)
            self.sent.update(deepcopy(value))
            value.saved = deepcopy(dict(value))
        else:
            self.sent = deepcopy(value)

    def send(self, *args, **kwargs):
        ts = str(len(self.messages.docs) + 1)
        self.messages.insert_one({"thread_ts": ts, "ts": ts, "channel": "test"})
        return ts

    def manual(self):
        preview = notify.preview_manual_order(self.payload)
        return notify.submit_manual_order(preview)

    def test_trade_modes_gate_each_signal_direction_and_automatic_submission(self):
        from utils.strategy_trade_config import TRADE_MODE_OPTIONS, validate_strategy_trade_config

        cases = [
            ("auto", "자동", [("buy", True), ("sell", True)]),
            ("buy_auto", "매수만 자동", [("buy", True)]),
            ("sell_auto", "매도만 자동", [("sell", True)]),
            ("manual", "수동", [("buy", False), ("sell", False)]),
            ("buy_manual", "매수만 수동", [("buy", False)]),
            ("sell_manual", "매도만 수동", [("sell", False)]),
            ("disabled", "정지", []),
        ]
        self.assertEqual(list(TRADE_MODE_OPTIONS), [{"value": mode, "label": label} for mode, label, _ in cases])
        self.strategy["rounds"].append(
            {
                **self.strategy["rounds"][0],
                "round": 2,
                "held": True,
                "is_next": False,
                "sell_reached": True,
                "sell_index": 100,
                "rebuy_after_sell": True,
                "profit_pct": None,
            }
        )
        for mode, _, expected in cases:
            with self.subTest(mode=mode):
                values = {"trigger_pct": 5, "round_size": 100, "rounds": 10, "mode": mode}
                self.assertEqual(validate_strategy_trade_config(values)["mode"], mode)
                self.strategy["config"]["mode"] = mode
                triggers = notify.collect_triggers(self.strategy)
                self.assertEqual([(t["action"], slack.is_auto_trigger(self.strategy, t)) for t in triggers], expected)
                for trigger in triggers:
                    self.assertEqual(trigger["rebuy"], trigger["action"] == "sell" and mode in ("auto", "manual"))

    def test_current_mode_rejects_blocked_web_and_existing_slack_orders(self):
        self.strategy["config"]["mode"] = "sell_auto"
        with (
            patch.object(orders, "account_env", return_value="live"),
            patch.object(orders, "fetch_best_quote") as quote,
            patch.object(orders, "submit_order_record") as submit,
        ):
            with self.assertRaisesRegex(orders.RoundNotOrderableError, "매수가 정지"):
                notify.preview_manual_order(self.payload)
            with self.assertRaisesRegex(orders.RoundNotOrderableError, "매수가 정지"):
                orders.place_order("a1", "test", "s1", "buy", 1, {"thread_ts": "old"})
            with self.assertRaisesRegex(orders.RoundNotOrderableError, "매수가 정지"):
                orders.place_swap("a1", "test", "s1", 1, {"thread_ts": "old-combo"})
            self.strategy["config"]["mode"] = "buy_manual"
            with self.assertRaisesRegex(orders.RoundNotOrderableError, "매도가 정지"):
                orders.place_order("a1", "test", "s1", "sell", 1, {"thread_ts": "old-sell"})
            quote.assert_not_called()
            submit.assert_not_called()

    def test_sell_only_view_turns_rebuy_setup_into_single_sell(self):
        now = datetime(2026, 11, 30, 9, 25, tzinfo=trade_service.KST)
        lots = (
            ledger.Lot(1, 10_000, "2026-11-27", ledger.SOURCE_HTS),
            ledger.Lot(1, 5_000, "2026-11-27", ledger.SOURCE_HTS),
        )
        state = ledger.Ledger(2, lots, (), (), now.isoformat(), "kor", "2026-11-30", 7_500)
        setting = {
            "pool": "test",
            "ticker": "ETF",
            "name": "종목",
            "trigger_pct": 5,
            "round_size": 100,
            "rounds": 3,
            "exchange": None,
        }
        with (
            patch.object(trade_service, "krw_rate", return_value=1),
            patch.object(trade_service, "_load_ticker_status", return_value={"close": 5_500, "name": "종목"}),
            patch.object(trade_service, "_first_entry_at", return_value=(True, now)),
            patch.object(trade_service, "datetime", wraps=datetime) as clock,
        ):
            clock.now.return_value = now
            for mode, name, rebuy in (
                ("auto", "종목", True),
                ("sell_auto", "종목", False),
                ("sell_manual", "종목", False),
                ("auto", "KODEX 인버스", True),
            ):
                with self.subTest(mode=mode, name=name):
                    view = trade_service._build_strategy_view(
                        "s1",
                        {**setting, "mode": mode, "name": name},
                        {"ETF": 5_500},
                        state,
                        10_000_000,
                        kind="etf",
                        country="kor",
                    )
                    triggers = notify.collect_triggers({**view, "account_id": "a1"})
                    self.assertEqual([(t["action"], t["rebuy"]) for t in triggers], [("sell", rebuy)])
                    self.assertEqual(view["status"]["next_round"], 3 if mode == "auto" else None)

    def test_manual_then_auto_and_repeated_manual(self):
        self.assertTrue(self.manual()["sent"])
        self.assertTrue(self.manual()["duplicate"])
        notify.notify_strategy_trade()
        self.assertEqual(self.sender.call_count, 1)

    def test_auto_then_manual(self):
        notify.notify_strategy_trade()
        self.assertTrue(self.manual()["duplicate"])
        self.assertEqual(self.sender.call_count, 1)

    def test_us_signal_waits_through_aftermarket_order_gap(self):
        from utils.market_session import is_instrument_trading_time

        def trading_days(start, end, country):
            return [datetime.fromisoformat(start)]

        with patch("utils.trading_calendar.get_trading_days", side_effect=trading_days):
            for month, day, hour in ((12, 4, 9), (7, 10, 8)):
                for delta, allowed in ((0, True), (1, False), (4, False), (10, False), (11, True)):
                    now = datetime(2026, month, day, hour, 49, tzinfo=notify.KST) + timedelta(minutes=delta)
                    with self.subTest(now=now):
                        self.assertEqual(is_instrument_trading_time("us", "etf", now=now), allowed)

    def test_order_message_failure_withdraws_root_and_releases_signal(self):
        with (
            patch.object(slack, "send_signal_order_messages", side_effect=ValueError("호가 오류")),
            patch.object(threads, "update_slack_message") as update,
            patch.object(threads, "_delete_replies"),
            patch.object(threads, "_forget_replies"),
        ):
            result = notify.notify_strategy_trade()

        self.assertIn("주문 메시지 실패 1건", result["reason"])
        self.assertEqual(result["triggers"], [])
        self.assertEqual(self.sent, {})
        self.assertTrue(self.messages.find_one({"thread_ts": "1"})["withdrawal_done"])
        self.assertIn("회수", update.call_args.args[0])

    def test_nxt_unavailable_holds_signal_until_krx_aftermarket(self):
        self.strategy["instrument_kind"] = "stock"
        at_nxt = datetime(2026, 12, 11, 15, 45, tzinfo=notify.KST)
        at_krx = at_nxt.replace(hour=16, minute=0)
        with (
            patch.object(notify, "datetime", wraps=datetime) as clock,
            patch.object(
                slack, "resolve_signal_order", side_effect=orders.BrokerApiError("NXT 매수 1호가 없음")
            ) as resolve,
        ):
            clock.now.return_value = at_nxt
            for _ in range(2):
                result = notify.notify_strategy_trade()
                self.assertFalse(result["sent"])
                self.assertIn("신호 1건 보류", result["reason"])
                self.assertEqual(self.sent, {})
            self.sender.assert_not_called()
            self.assertEqual(resolve.call_count, 2)

            clock.now.return_value = at_krx
            self.assertTrue(notify.notify_strategy_trade()["sent"])
            self.sender.assert_called_once()
            self.assertEqual(resolve.call_count, 2)

    def test_nxt_available_uses_prepared_order_in_signal(self):
        self.strategy["instrument_kind"] = "stock"
        at_nxt = datetime(2026, 12, 11, 15, 45, tzinfo=notify.KST)
        order = {"venue": "NXT", "price": 100}
        with (
            patch.object(notify, "datetime", wraps=datetime) as clock,
            patch.object(slack, "resolve_signal_order", return_value=order) as resolve,
        ):
            clock.now.return_value = at_nxt
            self.assertTrue(notify.notify_strategy_trade()["sent"])
        resolve.assert_called_once()
        self.assertEqual(slack.send_signal_order_messages.call_args.kwargs["prepared_orders"], {(1, "buy"): order})

    def test_auto_buy_exceeding_amount_limit_is_shown_without_sending_slack(self):
        self.strategy["config"]["mode"] = "buy_auto"
        terms = {"limit_krw": 5000, "used_krw": 4800, "amount_krw": 700, "projected_krw": 5500}
        usage = {"enabled": True, "max_amount": 5000, "used_amount": 4800}
        with (
            patch.object(slack, "resolve_signal_order", return_value={"price": 700, "quantity": 1}),
            patch.object(orders, "buy_amount_limit_preview", side_effect=[terms, terms, None]) as preview,
        ):
            for _ in range(2):
                self.assertFalse(notify.notify_strategy_trade()["sent"])
            self.sender.assert_not_called()
            self.assertEqual(self.sent, {})
            screen = notify.mark_sent_rounds({"strategies": [self.strategy], "order_limit": usage})
            issue = screen["strategies"][0]["rounds"][0]["order_failures"][0]
            self.assertEqual(issue["kind"], "amount_limit_hold")
            self.assertEqual(issue["reason"], "남은 한도 200원 · 필요 금액 700원")
            usage["max_amount"] = 5500
            notify.mark_sent_rounds(screen)
            self.assertEqual(self.strategy["rounds"][0]["order_failures"], [])
            usage["max_amount"] = 5000
            self.strategy["rounds"][0]["buy_reached"] = False
            notify.mark_sent_rounds(screen)
            self.assertEqual(self.strategy["rounds"][0]["order_failures"], [])
            self.strategy["rounds"][0]["buy_reached"] = True
            self.assertTrue(notify.notify_strategy_trade()["sent"])
            self.assertEqual(self.failures, {})
            self.assertEqual(preview.call_count, 3)
            self.sender.assert_called_once()

    def test_partial_order_message_failure_preserves_reply_and_signal(self):
        def send_then_fail(*args, **kwargs):
            self.messages.insert_one({"thread_ts": "1", "ts": "2", "channel": "test"})
            raise ValueError("다음 주문 메시지 실패")

        with (
            patch.object(slack, "send_signal_order_messages", side_effect=send_then_fail),
            patch.object(threads, "update_slack_message") as update,
        ):
            result = notify.notify_strategy_trade()

        self.assertIn("주문 메시지 실패 1건", result["reason"])
        self.assertIn("s1:1-buy", self.sent)
        self.assertIsNotNone(self.messages.find_one({"thread_ts": "1", "ts": "2"}))
        update.assert_not_called()

    def test_simultaneous_manual_auto_only_one_send(self):
        entered, release = Event(), Event()
        failures = []
        original = self.sender.side_effect

        def wait_send(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise AssertionError("대기 시간 초과")
            return original(*args, **kwargs)

        self.sender.side_effect = wait_send

        def worker():
            try:
                notify.notify_strategy_trade()
            except Exception as exc:
                failures.append(exc)

        insert = self.config.insert_one

        def release_on_contention(doc):
            try:
                insert(doc)
            except DuplicateKeyError:
                release.set()
                raise

        worker_thread = Thread(target=worker)
        worker_thread.start()
        try:
            self.assertTrue(entered.wait(5))
            with patch.object(self.config, "insert_one", side_effect=release_on_contention) as attempted:
                self.assertTrue(self.manual()["duplicate"])
            self.assertGreaterEqual(attempted.call_count, 2)
        finally:
            release.set()
            worker_thread.join(5)
        self.assertFalse(failures)
        self.assertEqual(self.sender.call_count, 1)

    def test_batch_preparation_does_not_block_manual_send(self):
        preparing, release = Event(), Event()
        failures = []

        def refresh():
            preparing.set()
            if not release.wait(5):
                raise AssertionError("대기 시간 초과")
            return {}

        def worker():
            try:
                notify.notify_strategy_trade()
            except Exception as exc:
                failures.append(exc)

        with patch.object(notify, "refresh_all_ledgers", side_effect=refresh):
            batch = Thread(target=worker)
            batch.start()
            try:
                self.assertTrue(preparing.wait(5))
                self.assertEqual(self.config.docs, [])
                self.assertTrue(self.manual()["sent"])
            finally:
                release.set()
                batch.join(5)
        self.assertFalse(failures)
        self.assertEqual(self.sender.call_count, 1)

    def test_lock_timeout_does_not_retry_sending(self):
        from utils import strategy_trade_signal_lock as locking

        with locking.signal_lock("a1", "ETF"):
            # 대기 한도를 넘긴 시각을 바로 돌려줘 실제로 기다리지 않는다.
            with patch.object(locking, "monotonic", side_effect=[0, locking._LOCK_WAIT_SECONDS + 1]):
                with self.assertRaisesRegex(locking.SignalBusyError, "신호 작업"):
                    self.manual()
        self.sender.assert_not_called()

    def test_slow_slack_for_one_ticker_does_not_block_other_ticker_or_lose_records(self):
        entered, release = Event(), Event()
        failures = []
        original = self.sender.side_effect

        def slow_send(*args, **kwargs):
            if not entered.is_set():
                entered.set()
                if not release.wait(5):
                    raise AssertionError("대기 시간 초과")
            return original(*args, **kwargs)

        def worker():
            try:
                notify.notify_strategy_trade()
            except Exception as exc:
                failures.append(exc)

        self.sender.side_effect = slow_send
        with (
            patch("utils.db_manager.get_db_connection", return_value={"system_config": self.config}),
            patch.object(notify, "_load_sent_log", _REAL_LOAD_SENT_LOG),
            patch.object(notify, "_save_sent_log", _REAL_SAVE_SENT_LOG),
        ):
            batch = Thread(target=worker)
            batch.start()
            try:
                self.assertTrue(entered.wait(5))
                self.strategy = {**deepcopy(self.strategy), "strategy_id": "s2", "ticker": "ETF2"}
                self.strategy["rounds"][0]["ticker"] = "ETF2"
                notify.load_settings.return_value["strategies"]["s2"] = {
                    "account_id": "a1",
                    "pool": "test",
                    "ticker": "ETF2",
                }
                self.payload["strategy_id"] = "s2"
                self.assertTrue(self.manual()["sent"])
            finally:
                release.set()
                batch.join(5)
            self.assertFalse(batch.is_alive())
            self.assertFalse(failures)
            sent = _REAL_LOAD_SENT_LOG()
            self.assertEqual(set(sent), {"s1:1-buy", "s2:1-buy"})
            self.assertTrue(all(entry["signal_ts"] for entry in sent.values()))
        self.assertEqual(self.sender.call_count, 2)

    def test_batch_skips_busy_ticker_and_continues_with_other_ticker(self):
        from utils import strategy_trade_signal_lock as locking

        second = {**deepcopy(self.strategy), "strategy_id": "s2", "ticker": "ETF2"}
        second["rounds"][0]["ticker"] = "ETF2"
        notify.load_settings.return_value["strategies"]["s2"] = {"account_id": "a1", "pool": "test", "ticker": "ETF2"}
        with (
            locking.signal_lock("a1", "ETF"),
            patch.object(
                notify, "load_views_where", return_value={"strategies": [self.strategy, second], "errors": {}}
            ),
        ):
            result = notify.notify_strategy_trade()
        self.assertTrue(result["sent"])
        self.assertIn("다음 배치", result["reason"])
        self.assertEqual([entry["strategy_id"] for entry in result["triggers"]], ["s2"])
        self.assertEqual(self.sender.call_count, 1)
        previous_second = self.sent["s2:1-buy"]["signal_ts"]
        with patch.object(
            notify, "load_views_where", return_value={"strategies": [self.strategy, second], "errors": {}}
        ):
            self.assertTrue(notify.notify_strategy_trade()["sent"])
        self.assertEqual(set(self.sent), {"s1:1-buy", "s2:1-buy"})
        self.assertEqual(self.sent["s2:1-buy"]["signal_ts"], previous_second)
        self.assertEqual(self.sender.call_count, 2)

    def test_slow_withdrawal_does_not_block_other_ticker_or_delete_its_signal(self):
        entered, release = Event(), Event()
        failures = []

        def slow_withdrawal(*args):
            entered.set()
            if not release.wait(5):
                raise AssertionError("대기 시간 초과")

        def worker():
            try:
                threads.withdraw_signal_by_key("s1:1-buy")
            except Exception as exc:
                failures.append(exc)

        with (
            patch("utils.db_manager.get_db_connection", return_value={"system_config": self.config}),
            patch.object(notify, "_load_sent_log", _REAL_LOAD_SENT_LOG),
            patch.object(notify, "_save_sent_log", _REAL_SAVE_SENT_LOG),
            patch.object(threads, "resume_withdrawal", side_effect=slow_withdrawal),
        ):
            self.manual()
            withdrawal = Thread(target=worker)
            withdrawal.start()
            try:
                self.assertTrue(entered.wait(5))
                self.strategy = {**deepcopy(self.strategy), "strategy_id": "s2", "ticker": "ETF2"}
                self.strategy["rounds"][0]["ticker"] = "ETF2"
                notify.load_settings.return_value["strategies"]["s2"] = {
                    "account_id": "a1",
                    "pool": "test",
                    "ticker": "ETF2",
                }
                self.payload["strategy_id"] = "s2"
                self.assertTrue(self.manual()["sent"])
            finally:
                release.set()
                withdrawal.join(5)
            self.assertFalse(withdrawal.is_alive())
            self.assertFalse(failures)
            self.assertEqual(set(_REAL_LOAD_SENT_LOG()), {"s2:1-buy"})
            self.assertFalse(threads.reserve_signal_for_order("1", "1"))

    def test_atomic_log_save_preserves_other_ticker_changes_and_deletions(self):
        with patch("utils.db_manager.get_db_connection", return_value={"system_config": self.config}):
            first, second = notify._SentLog({}), notify._SentLog({})
            first["s1:1-buy"] = {"ticker": "ETF"}
            second["s2:1-buy"] = {"ticker": "ETF2"}
            _REAL_SAVE_SENT_LOG(first)
            _REAL_SAVE_SENT_LOG(second)
            deleting, updating = _REAL_LOAD_SENT_LOG(), _REAL_LOAD_SENT_LOG()
            del deleting["s1:1-buy"]
            updating["s2:1-buy"]["signal_ts"] = "new"
            _REAL_SAVE_SENT_LOG(updating)
            _REAL_SAVE_SENT_LOG(deleting)
            self.assertEqual(dict(_REAL_LOAD_SENT_LOG()), {"s2:1-buy": {"ticker": "ETF2", "signal_ts": "new"}})

    def test_concurrent_tickers_cannot_exceed_account_order_limit(self):
        from services.broker_api_service import BrokerApiError

        entered, release = Event(), Event()
        failures = []
        base = {
            "account_id": "a1",
            "env": "live",
            "ticker": "ETF",
            "quantity": 1,
            "strategy_label": "종목",
            "venue": "KRX",
        }

        def slow_broker(*args):
            entered.set()
            if not release.wait(5):
                raise AssertionError("대기 시간 초과")
            return {"order_no": "1", "message": ""}

        def worker():
            try:
                orders.submit_order_record(base, "buy", 100)
            except Exception as exc:
                failures.append(exc)

        with (
            patch.object(
                orders,
                "load_account_docs",
                return_value=[
                    {
                        "account_id": "a1",
                        "api_order_enabled": True,
                        "api_order_max_count": 1,
                        "api_order_max_amount": 1000,
                    }
                ],
            ),
            patch.object(orders, "account_country", return_value="kor"),
            patch.object(orders, "krw_rate", return_value=1),
            patch.object(orders, "_order_venue", return_value="KRX"),
            patch.object(orders, "serialize_order", side_effect=lambda value: value),
            patch.object(orders, "place_limit_order", side_effect=slow_broker) as broker,
        ):
            first = Thread(target=worker)
            first.start()
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaisesRegex(BrokerApiError, "순매수 건수 한도"):
                    orders.submit_order_record({**base, "ticker": "ETF2"}, "buy", 100)
                self.assertEqual(broker.call_count, 1)
            finally:
                release.set()
                first.join(5)
        self.assertFalse(first.is_alive())
        self.assertFalse(failures)
        self.assertEqual(len(self.orders.docs), 1)

    def test_order_limit_usage_keeps_negative_net_sell_and_allows_offsetting_buy(self):
        self.orders.docs.extend(
            [
                {
                    "_id": "s1",
                    "account_id": "a1",
                    "strategy_id": "s1",
                    "side": "sell",
                    "price": 300,
                    "quantity": 1,
                    "status": "filled",
                    "created_at": orders._now().isoformat(),
                },
                # 합성('mix') 주문은 사고팔기 일일 건수·금액 한도 집계에서 제외된다.
                {
                    "_id": "mix1",
                    "account_id": "a1",
                    "strategy_id": "mix",
                    "side": "buy",
                    "price": 999999,
                    "quantity": 10,
                    "status": "filled",
                    "created_at": orders._now().isoformat(),
                },
            ]
        )
        with (
            patch.object(
                orders,
                "load_account_docs",
                return_value=[
                    {
                        "account_id": "a1",
                        "api_order_enabled": True,
                        "api_order_max_count": 5,
                        "api_order_max_amount": 1000,
                    }
                ],
            ),
            patch.object(orders, "account_country", return_value="kor"),
            patch.object(orders, "krw_rate", return_value=1),
        ):
            usage = orders.order_limit_usage("a1")
            self.assertEqual(usage["used_amount"], -300)
            self.assertEqual(usage["used_count"], -1)
            self.assertEqual(usage["total_count"], 1)
            self.assertEqual(usage["max_total_count"], 20)
            orders._require_order_allowed("a1", "live", 1300, 1, 1)
            with self.assertRaisesRegex(Exception, "주문 금액 한도"):
                orders._require_order_allowed("a1", "live", 1301, 1, 1)

            # 순매수 건수 한도(5건)에 닿으면 매수는 막히고 매도(-1)는 허용된다.
            now_iso = orders._now().isoformat()
            self.orders.docs.extend(
                {
                    "_id": f"b{i}",
                    "account_id": "a1",
                    "side": "buy",
                    "price": 10,
                    "quantity": 1,
                    "status": "filled",
                    "created_at": now_iso,
                }
                for i in range(6)
            )
            self.assertEqual(orders.order_limit_usage("a1")["used_count"], 5)
            with self.assertRaisesRegex(Exception, "순매수 건수 한도"):
                orders._require_order_allowed("a1", "live", 10, 1, 1)
            orders._require_order_allowed("a1", "live", -10, -1, 1)

            # 매수+매도 총 건수가 일일 총 주문 상한(max_count × 4 = 20)에 닿으면 순매수가 0이어도 막힌다.
            self.orders.docs.clear()
            for i in range(10):
                self.orders.docs.append(
                    {
                        "_id": f"pair-b{i}",
                        "account_id": "a1",
                        "side": "buy",
                        "price": 10,
                        "quantity": 1,
                        "status": "filled",
                        "created_at": now_iso,
                    }
                )
                self.orders.docs.append(
                    {
                        "_id": f"pair-s{i}",
                        "account_id": "a1",
                        "side": "sell",
                        "price": 10,
                        "quantity": 1,
                        "status": "filled",
                        "created_at": now_iso,
                    }
                )
            self.assertEqual(orders.order_limit_usage("a1")["used_count"], 0)
            self.assertEqual(orders.order_limit_usage("a1")["total_count"], 20)
            with self.assertRaisesRegex(Exception, "총 주문 건수 상한"):
                orders._require_order_allowed("a1", "live", -10, -1, 1)

    def test_long_and_inverse_share_one_amount_limit(self):
        settings = {
            "account_id": "a1",
            "api_order_enabled": True,
            "api_order_max_count": 5,
            "api_order_max_amount": 1500,
        }
        used = [
            {"strategy_label": "KODEX 200", "price": 1000, "quantity": 1, "side": "buy"},
            {"strategy_label": "KODEX 인버스", "price": 250, "quantity": 1, "side": "buy"},
            {"strategy_label": "KODEX 코스닥150선물인버스", "price": 50, "quantity": 1, "side": "sell"},
        ]
        with (
            patch.object(orders, "load_account_docs", return_value=[settings]),
            patch.object(orders, "account_env", return_value="live"),
            patch.object(orders, "account_country", return_value="kor"),
            patch.object(orders, "krw_rate", return_value=1),
            patch.object(orders, "_today_api_orders", return_value=used),
        ):
            usage = orders.order_limit_usage("a1")
            self.assertEqual(usage["used_count"], 1)
            # 일반·인버스 종목의 순매수를 합쳐 한 한도로 센다.
            self.assertEqual(usage["used_amount"], 1200)
            orders._require_order_allowed("a1", "live", 300, 1, 1)
            with self.assertRaisesRegex(orders.OrderAmountLimitError, "주문 금액 한도") as excess:
                orders._require_order_allowed("a1", "live", 301, 1, 1)
            approval = {**excess.exception.terms, "day": orders._now().date().isoformat()}
            orders._require_order_allowed("a1", "live", 301, 1, 1, amount_approval=approval)
            settings["api_order_max_amount"] = None
            with self.assertRaisesRegex(orders.BrokerApiError, "금액 한도가 설정돼 있지"):
                orders._require_order_allowed("a1", "live", 1, 1, 1)
            with self.assertRaisesRegex(orders.BrokerApiError, "금액 한도가 설정돼 있지"):
                orders._require_order_allowed("a1", "live", -1, 0, 2)
            orders._require_order_allowed("a1", "live", -1, -1, 1)

    def test_live_reservation_renews_and_is_not_stolen_after_created_at_is_old(self):
        from datetime import UTC, timedelta

        from utils import strategy_trade_signal_lock as locking

        renewed = Event()
        update = self.config.update_one

        def observe_update(*args, **kwargs):
            result = update(*args, **kwargs)
            renewed.set()
            return result

        with (
            patch.object(locking, "_LOCK_RENEW_SECONDS", 0.01),
            patch.object(self.config, "update_one", side_effect=observe_update),
            locking.signal_lock("a1", "ETF"),
        ):
            key = locking._signal_key("a1", "ETF")
            update({"_id": key}, {"$set": {"created_at": datetime.now(UTC) - timedelta(seconds=121)}})
            self.assertTrue(renewed.wait(2))
            with self.assertRaises(locking.SignalBusyError):
                with locking.batch_signal_lock("a1", "ETF"):
                    self.fail("실행 중인 예약을 빼앗았습니다.")
        self.assertIsNone(self.config.find_one({"_id": key}))

    def test_next_day_price_return_and_settings_keep_manual(self):
        self.manual()
        self.strategy["index"]["close"] = 200
        self.strategy["rounds"][0]["buy_reached"] = False
        tomorrow = datetime(2030, 1, 2, 20, tzinfo=notify.KST)
        with patch.object(notify, "_session_closed", return_value=True):
            self.assertEqual(
                notify._settle_unused_signals([self.strategy], self.sent, tomorrow, {"s1"}, ("a1", "ETF")), (0, 0)
            )
            self.assertFalse(notify._close_sessions([self.strategy], self.sent, tomorrow, {"s1"}))
            self.assertFalse(notify._drop_closed_session_signals(self.sent, {"s1"}))
        self.assertFalse(threads.withdraw_signal("1", "settings_changed", "간격 변경"))
        self.assertEqual(len(self.sent), 1)

    def test_direct_withdraw_prevents_old_message_order(self):
        self.manual()
        with patch.object(threads, "resume_withdrawal") as resume:
            result = threads.withdraw_signal_by_key("s1:1-buy")
        self.assertEqual(result["records_deleted"], 1)
        resume.assert_called_once_with("1")
        self.assertFalse(self.sent)
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))
        self.assertTrue(self.manual()["sent"])

    def test_filled_old_message_blocked_and_new_cycle_allowed(self):
        self.manual()
        self.orders.insert_one(
            {
                "round": 1,
                "side": "buy",
                "slack": {"thread_ts": "1", "message_ts": "1"},
                "status": "filled",
                "filled_quantity": 10,
            }
        )
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))
        self.assertTrue(self.messages.find_one({"thread_ts": "1"})["signal_completed"])
        self.assertTrue(self.manual()["sent"])
        self.assertEqual(self.sender.call_count, 2)
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))
        self.assertTrue(threads.reserve_signal_for_order("2", "2"))
        self.assertFalse(threads.reserve_signal_for_order("2", "2"))

    def test_order_finished_after_ledger_snapshot_does_not_resend_signal(self):
        notify.notify_strategy_trade()
        signal_ts = self.sent["s1:1-buy"]["signal_ts"]
        # 원장 계산 뒤 체결된 주문 — 원장은 아직 미보유라 같은 회차 트리거가 다시 나온다.
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 1,
                "side": "buy",
                "slack": {"thread_ts": signal_ts, "message_ts": signal_ts},
                "status": "filled",
                "filled_quantity": 10,
                "updated_at": "2999-01-01T00:00:00+09:00",
            }
        )
        notify.notify_strategy_trade()
        self.assertEqual(self.sender.call_count, 1)

    def test_expired_manual_signal_is_hidden_and_retired_without_fill_confirmation(self):
        self.manual()
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 1,
                "side": "buy",
                "status": "expired",
                "filled_quantity": 0,
                "slack": {"thread_ts": "1", "message_ts": "1"},
            }
        )
        self.assertEqual(
            notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})["strategies"][0]["rounds"][0][
                "slack_signals"
            ],
            [],
        )
        # 장 시작 전에도 이미 만료된 신호는 정리한다. 새 주문·체결 확인 메시지는 보내지 않는다.
        with patch.object(notify, "_can_notify", return_value=False):
            notify.notify_strategy_trade()
        self.assertFalse(self.sent)
        self.sender.assert_called_once()
        root = self.messages.find_one({"thread_ts": "1", "ts": "1"})
        self.assertTrue(root["signal_expired"])
        self.assertNotIn("signal_completed", root)
        self.assertEqual(len(root["signal_entries"]), 1)
        self.assertEqual(self.orders.docs[0]["status"], "expired")
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))
        with self.assertRaises(orders.RoundNotOrderableError):
            orders._require_current_signal("1", "a1", "test", "s1", 1)

    def test_expired_signal_allows_fresh_manual_signal_before_batch_cleanup(self):
        self.manual()
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 1,
                "side": "buy",
                "status": "expired",
                "filled_quantity": 0,
                "slack": {"thread_ts": "1", "message_ts": "1"},
            }
        )
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))
        self.assertTrue(self.manual()["sent"])
        self.assertEqual(self.sent["s1:1-buy"]["signal_ts"], "2")
        self.assertTrue(self.messages.find_one({"thread_ts": "1"})["signal_expired"])
        self.assertTrue(threads.reserve_signal_for_order("2", "2"))
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))

    def test_partially_filled_expired_sell_requires_current_remaining_quantity(self):
        self.strategy["status"]["held_count"] = 1
        self.strategy["rounds"][0].update(
            held=True, is_next=False, fill_price=100, sell_limit=108, sell_index=108, profit_pct=0
        )
        self.payload["side"] = "sell"
        self.manual()
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 1,
                "side": "sell",
                "status": "expired",
                "filled_quantity": 4,
                "slack": {"thread_ts": "1", "message_ts": "1"},
            }
        )
        old_preview = notify.preview_manual_order(self.payload)
        self.strategy["rounds"][0]["quantity"] = 6
        with self.assertRaisesRegex(ValueError, "변경"):
            notify.submit_manual_order(old_preview)
        self.assertTrue(self.manual()["sent"])
        self.assertEqual(self.sent["s1:1-sell"]["quantity"], 6)
        self.assertEqual(self.sent["s1:1-sell"]["signal_ts"], "2")
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))
        self.assertEqual(self.orders.docs[0]["filled_quantity"], 4)

    def test_inflight_pair_and_unsubmitted_manual_signals_are_not_retired(self):
        self.manual()
        self.assertEqual(notify.retire_expired_signals(self.sent, ("a1", "ETF")), 0)
        self.sent["s1:1-buy"]["rebuy"] = True
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 1,
                "side": "sell",
                "status": "expired",
                "filled_quantity": 0,
                "slack": {"thread_ts": "1", "message_ts": "1"},
            }
        )
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 1,
                "side": "buy",
                "status": "submitting",
                "filled_quantity": 0,
                "slack": {"thread_ts": "1", "message_ts": "1"},
            }
        )
        self.assertEqual(notify.retire_expired_signals(self.sent, ("a1", "ETF")), 0)
        self.assertIn("s1:1-buy", self.sent)

    def test_expiring_one_message_keeps_other_message_in_shared_thread_open(self):
        self.manual()
        self.messages.docs[0]["signal_entries"][0]["origin"] = "auto"
        other = {**deepcopy(self.sent["s1:1-buy"]), "round": 2, "action": "sell", "origin": "auto"}
        self.sent["s1:2-sell"] = other
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 1,
                "side": "buy",
                "status": "expired",
                "filled_quantity": 0,
                "slack": {"thread_ts": "1", "message_ts": "expired"},
            }
        )
        self.assertEqual(notify.retire_expired_signals(self.sent, ("a1", "ETF")), 1)
        self.assertEqual(set(self.sent), {"s1:2-sell"})
        self.assertNotIn("signal_expired", self.messages.find_one({"thread_ts": "1"}))
        self.assertFalse(threads.reserve_signal_for_order("1", "expired"))
        self.assertTrue(threads.reserve_signal_for_order("1", "other"))

    def test_partial_fill_not_complete(self):
        self.manual()
        self.orders.insert_one(
            {
                "round": 1,
                "side": "buy",
                "slack": {"thread_ts": "1", "message_ts": "1"},
                "status": "pending",
                "filled_quantity": 3,
            }
        )
        self.assertFalse(notify._entry_filled(self.sent["s1:1-buy"], 1, {1: 100}, []))

    def test_first_buy_allows_live_quote_drift_while_state_change_requires_confirmation(self):
        # 1호 매수는 고정 지정가가 없어 확인창→주문 사이 현재가·예상 수량 변동으로 막히지 않는다.
        preview = notify.preview_manual_order(self.payload)
        self.strategy["rounds"][0].update(close=102, quantity=9)
        self.assertTrue(notify.submit_manual_order(preview)["sent"])

        # 반면 새 체결이나 고정 목표가(limit_price)가 바뀌면 재확인을 요구한다.
        self.sent.clear()
        preview_with_limit = notify.preview_manual_order(self.payload)
        self.strategy["rounds"][0]["buy_limit"] = 95
        with self.assertRaisesRegex(ValueError, "변경"):
            notify.submit_manual_order(preview_with_limit)

        self.strategy["rounds"][0]["buy_limit"] = None
        preview_cursor = notify.preview_manual_order(self.payload)
        self.strategy["fill_events"] = [{"cursor": ["2026-12-03T00:00:00", 1], "buy": True, "quantity": 1}]
        with self.assertRaisesRegex(ValueError, "변경"):
            notify.submit_manual_order(preview_cursor)
        self.assertEqual(self.sender.call_count, 1)

    def test_manual_amount_override_requires_explicit_and_untampered_confirmation(self):
        terms = {
            "limit_krw": 3_000_000,
            "used_krw": 6_360_565,
            "amount_krw": 999_810,
            "projected_krw": 7_360_375,
        }
        with (
            patch.dict("os.environ", {"FASTAPI_INTERNAL_TOKEN": "test-confirmation-key"}),
            patch.object(orders, "buy_amount_limit_preview", return_value=terms),
        ):
            preview = notify.preview_manual_order(self.payload)
            self.assertEqual(preview["amount_limit"]["projected_krw"], 7_360_375)
            response = notify.submit_manual_order(preview)
            self.assertIn("confirmation_required", response)
            self.sender.assert_not_called()

            modified = {**preview, "amount_limit": {**preview["amount_limit"], "projected_krw": 8_000_000}}
            with self.assertRaisesRegex(ValueError, "초과 확인"):
                notify.submit_manual_order({**modified, "confirm_amount_override": True})
            self.sender.assert_not_called()

            self.assertTrue(notify.submit_manual_order({**preview, "confirm_amount_override": True})["sent"])
            approval = slack.send_signal_order_messages.call_args.kwargs["amount_approval"]
            self.assertEqual(approval["projected_krw"], 7_360_375)
            self.sender.assert_called_once()

    def test_late_amount_limit_returns_new_confirmation(self):
        terms = {"limit_krw": 300, "used_krw": 250, "amount_krw": 100, "projected_krw": 350}
        with (
            patch.dict("os.environ", {"FASTAPI_INTERNAL_TOKEN": "test-confirmation-key"}),
            patch.object(slack, "send_signal_order_messages", side_effect=orders.OrderAmountLimitError(terms)),
        ):
            response = notify.submit_manual_order(notify.preview_manual_order(self.payload))
        self.assertEqual(response["confirmation_required"]["amount_limit"]["projected_krw"], 350)

    def test_confirmed_amount_override_keeps_other_order_limits(self):
        settings = {
            "account_id": "a1",
            "api_order_enabled": True,
            "api_order_max_amount": 300,
            "api_order_max_count": 5,
        }
        used = [{"price": 250, "quantity": 1, "side": "buy"}]
        approval = {
            "limit_krw": 300,
            "amount_krw": 100,
            "projected_krw": 350,
            "day": datetime.now(notify.KST).date().isoformat(),
        }
        with (
            patch.object(orders, "load_account_docs", return_value=[settings]),
            patch.object(orders, "_today_api_orders", return_value=used),
        ):
            with self.assertRaises(orders.OrderAmountLimitError):
                orders._check_order_allowed("a1", "live", 100, 1, 1, 1)
            actual = orders._check_order_allowed("a1", "live", 100, 1, 1, 1, amount_approval=approval)
            self.assertEqual(actual["projected_krw"], 350)
            with self.assertRaises(orders.OrderAmountLimitError):
                orders._check_order_allowed("a1", "live", 101, 1, 1, 1, amount_approval=approval)
            with self.assertRaises(orders.OrderAmountLimitError):
                orders._check_order_allowed(
                    "a1", "live", 100, 1, 1, 1, amount_approval={**approval, "day": "2000-01-01"}
                )
            settings["api_order_max_count"] = 1
            with self.assertRaisesRegex(orders.BrokerApiError, "순매수 건수 한도"):
                orders._check_order_allowed("a1", "live", 100, 1, 1, 1, amount_approval=approval)
            used.extend(used * 3)
            with self.assertRaisesRegex(orders.BrokerApiError, "총 주문 건수 상한"):
                orders._check_order_allowed("a1", "live", 100, 1, 1, 1, amount_approval=approval)

    def test_confirmed_override_is_recorded_and_second_order_rechecks_current_usage(self):
        settings = {"account_id": "a1", "api_order_enabled": True, "api_order_max_amount": 90, "api_order_max_count": 5}
        approval = {
            "limit_krw": 90,
            "amount_krw": 110,
            "projected_krw": 110,
            "day": datetime.now(notify.KST).date().isoformat(),
        }
        base = {
            "account_id": "a1",
            "env": "live",
            "ticker": "ETF",
            "quantity": 1,
            "strategy_id": "s1",
            "strategy_label": "종목",
            "venue": "KRX",
            "country": "kor",
            "instrument_kind": "etf",
        }
        with (
            patch.object(orders, "load_account_docs", return_value=[settings]),
            patch.object(orders, "account_country", return_value="kor"),
            patch.object(orders, "krw_rate", return_value=1),
            patch.object(orders, "_order_venue", return_value="KRX"),
            patch.object(orders, "serialize_order", side_effect=lambda value: value),
            patch.object(orders, "place_limit_order", return_value={"order_no": "1", "message": ""}) as broker,
        ):
            order = orders.submit_order_record(base, "buy", 100, amount_approval=approval)
            self.assertEqual(order["amount_limit_override"]["max_price"], 110)
            self.assertEqual(orders.order_limit_usage("a1")["used_amount"], 100)
            with self.assertRaises(orders.OrderAmountLimitError):
                orders.submit_order_record({**base, "ticker": "ETF2"}, "buy", 100, amount_approval=approval)
            with self.assertRaisesRegex(orders.BrokerApiError, "정정"):
                orders._modify_remaining(order, 1, 111)
            broker.assert_called_once()

    def test_automatic_order_does_not_use_manual_amount_approval(self):
        settings = {"account_id": "a1", "api_order_enabled": True, "api_order_max_amount": 90, "api_order_max_count": 5}
        approval = {
            "limit_krw": 90,
            "amount_krw": 100,
            "projected_krw": 100,
            "day": datetime.now(notify.KST).date().isoformat(),
        }
        with (
            patch.object(orders, "account_env", return_value="live"),
            patch.object(orders, "load_account_docs", return_value=[settings]),
            patch.object(orders, "account_country", return_value="kor"),
            patch.object(orders, "resolve_order", return_value={"price": 100, "quantity": 1}),
            patch.object(orders, "submit_order_record") as submit,
        ):
            with self.assertRaises(orders.OrderAmountLimitError):
                orders.place_order("a1", "test", "s1", "buy", 1, {"auto": True}, amount_approval=approval)
            submit.assert_not_called()

    def test_slack_amount_override_is_only_offered_for_confirmed_single_buy(self):
        terms = {"limit_krw": 300, "used_krw": 250, "amount_krw": 100, "projected_krw": 350}
        request = {"account_id": "a1", "side": "buy", "env": "live", "label": "종목", "ticker": "ETF", "round": 1}
        order = {"quantity": 1, "price": 100, "country": "kor"}
        with (
            patch.object(slack, "account_env", return_value="live"),
            patch.object(slack, "_resolve_request", return_value=order),
            patch.object(slack, "buy_amount_limit_preview", return_value=terms) as lookup,
            patch.object(slack, "_order_price_details", return_value="가격"),
            patch.object(slack, "_account_line", return_value="계좌"),
            patch.object(slack, "_update_view") as update,
        ):
            slack.fill_confirm_modal({"target": {"request": request, "thread_ts": "root"}, "view_id": "view"})
            view = update.call_args.args[1]
            self.assertEqual(view["submit"]["text"], "한도 초과로 주문")
            submitted = slack.submitted_request({"view": view})
            self.assertEqual(submitted["amount_approval"]["projected_krw"], 350)
            slack.fill_confirm_modal(
                {"target": {"request": {**request, "auto": True}, "thread_ts": "root"}, "view_id": "view"}
            )
            self.assertNotIn("amount_approval", json.loads(update.call_args.args[1]["private_metadata"]))
            lookup.assert_called_once()

    def test_ambiguous_send_not_retried(self):
        self.sender.side_effect = RuntimeError("전송 결과 불명")
        with self.assertRaises(RuntimeError):
            self.manual()
        self.assertTrue(self.manual()["duplicate"])
        self.assertEqual(self.sender.call_count, 1)

    def test_direct_trade_cycle_blocks_old_signal_and_allows_new(self):
        self.manual()
        self.strategy["fill_events"] = [
            {"cursor": ["2030-01-02", 1], "buy": True, "quantity": 10},
            {"cursor": ["2030-01-02", 2], "buy": False, "quantity": 10},
        ]
        with self.assertRaises(orders.RoundNotOrderableError):
            orders._require_current_signal("1", "a1", "test", "s1", 1)
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))
        self.assertTrue(self.manual()["sent"])
        self.assertEqual(self.sender.call_count, 2)

    def test_closed_session_blocks_preview_send_and_existing_slack_order(self):
        preview = notify.preview_manual_order(self.payload)
        with (
            patch.object(orders, "is_instrument_trading_time", return_value=False),
            patch.object(orders, "fetch_best_quote") as quote,
        ):
            with self.assertRaisesRegex(orders.BrokerApiError, "거래 시간이 아닙니다"):
                notify.preview_manual_order(self.payload)
            with self.assertRaisesRegex(orders.BrokerApiError, "거래 시간이 아닙니다"):
                notify.submit_manual_order(preview)
            with self.assertRaisesRegex(orders.BrokerApiError, "거래 시간이 아닙니다"):
                orders.resolve_order("a1", "test", "s1", "buy", 1, fresh=False)
        self.sender.assert_not_called()
        quote.assert_not_called()
        self.assertFalse(self.sent)

    def test_manual_sell_is_single_sell_and_only_last_round(self):
        self.strategy["status"]["held_count"] = 1
        self.strategy["rounds"][0].update(
            held=True,
            is_next=False,
            fill_price=100,
            sell_limit=108,
            sell_index=108,
            profit_pct=0,
            rebuy_after_sell=True,
        )
        self.payload.update(side="sell")
        _, trigger, _ = notify._manual_order(self.payload, fresh=False)
        self.assertEqual(trigger["action"], "sell")
        self.assertFalse(trigger["rebuy"])
        self.assertTrue(self.manual()["sent"])
        self.strategy["status"]["held_count"] = 2
        with self.assertRaises(orders.RoundNotOrderableError):
            notify.preview_manual_order(self.payload)

    def test_auto_order_follows_same_side_quote_within_initial_price_limit(self):
        # 1호·2호 구분 없이 최초가 ± 간격(8%)의 20%(1.6%) — 1,000원 매수 1,016원, 매도 984원(부분 체결은 취소 없이 한계까지 정정)
        self.strategy["status"]["held_count"] = 2
        self.strategy["rounds"] = [
            {"round": 1, "held": True, "fill_price": 1000},
            {"round": 2, "held": True, "fill_price": 920},
        ]

        def record(side, round_no, price):
            inserted = self.orders.insert_one(
                {
                    "account_id": "a1",
                    "pool": "test",
                    "strategy_id": "s1",
                    "strategy_label": "종목",
                    "env": "live",
                    "ticker": "ETF",
                    "country": "kor",
                    "instrument_kind": "etf",
                    "venue": "KRX",
                    "side": side,
                    "round": round_no,
                    "price": price,
                    "initial_price": price,
                    "quantity": 10,
                    "filled_quantity": 4,
                    "average_fill_price": price,
                    "status": "partial",
                    "order_no": "1",
                    "created_at": orders._now().isoformat(),
                    "slack": {"auto": True},
                }
            )
            return inserted.inserted_id

        def follow(order_id, bid, ask):
            with (
                patch.object(orders, "fetch_best_quote", return_value={"bid": bid, "ask": ask, "depth": None}),
                patch.object(orders, "_current_order_no", return_value="1"),
                patch.object(orders, "refresh_account_orders"),
                patch.object(orders, "cancel_order") as cancel,
                patch.object(orders, "broker_modify_order", return_value={"message": ""}) as modify,
            ):
                result = orders.follow_record(order_id)
            cancel.assert_not_called()
            return result, modify

        buy = record("buy", 2, 1000)
        result, modify = follow(buy, 1020, 1021)
        self.assertEqual(result["price"], 1016)
        self.assertEqual(result["follow_action"], "modified")
        self.assertEqual(modify.call_args.args[3:5], (6, 1016))
        result, modify = follow(buy, 1020, 1021)
        self.assertIsNone(result)
        modify.assert_not_called()

        sell = record("sell", 2, 1000)
        self.assertEqual(follow(sell, 989, 990)[0]["price"], 990)
        self.assertEqual(follow(sell, 969, 970)[0]["price"], 984)

        first = record("buy", 1, 1000)
        self.assertEqual(follow(first, 1030, 1031)[0]["price"], 1016)

        # 금액 한도 초과를 확인받은 미체결 매수 — 확인한 가격 위로는 따라가지 않되, 한계(1,016원) 안이면 취소하지 않는다.
        approved = record("buy", 1, 1000)
        self.orders.update_one(
            {"_id": approved},
            {"$set": {"status": "pending", "filled_quantity": 0, "amount_limit_override": {"max_price": 1000}}},
        )
        result, modify = follow(approved, 1005, 1006)
        self.assertIsNone(result)
        modify.assert_not_called()

    def test_manual_order_follows_from_initial_price_and_cancels_pending_on_exceed(self):
        self.strategy["config"]["trigger_pct"] = 5
        doc_id = self.orders.insert_one(
            {
                "account_id": "a1",
                "pool": "test",
                "strategy_id": "s1",
                "strategy_label": "종목",
                "env": "live",
                "ticker": "ETF",
                "country": "kor",
                "instrument_kind": "etf",
                "venue": "KRX",
                "side": "buy",
                "round": 3,
                "price": 10000,
                "initial_price": 10000,
                "quantity": 5,
                "filled_quantity": 0,
                "average_fill_price": 0.0,
                "status": "pending",
                "order_no": "1",
                "signal_origin": orders.SOURCE_MANUAL_ORDER,
                "created_at": orders._now().isoformat(),
                "slack": {"auto": False, "thread_ts": "T1", "message_ts": "M1", "channel": "C1"},
            }
        ).inserted_id

        def refresh_as_canceled(account_id):
            if canceled_flag[0]:
                self.orders.update_one({"_id": doc_id}, {"$set": {"status": "canceled"}})

        canceled_flag = [False]

        def mark_canceled(*args, **kwargs):
            canceled_flag[0] = True
            return {"message": "취소"}

        with (
            patch.object(
                orders,
                "fetch_best_quote",
                side_effect=[
                    {"bid": 10050, "ask": 10055, "depth": None},
                    {"bid": 10080, "ask": 10085, "depth": None},
                    {"bid": 10105, "ask": 10110, "depth": None},
                ],
            ),
            patch.object(orders, "_current_order_no", return_value="1"),
            patch.object(orders, "refresh_account_orders", side_effect=refresh_as_canceled),
            patch.object(orders, "broker_modify_order", return_value={"message": ""}) as modify,
            patch.object(orders, "cancel_order", side_effect=mark_canceled) as cancel,
        ):
            r1 = orders.follow_record(doc_id)
            r2 = orders.follow_record(doc_id)
            r3 = orders.follow_record(doc_id)

        self.assertEqual(r1["price"], 10050)
        self.assertEqual(r1["follow_action"], "modified")
        self.assertEqual(r2["price"], 10080)
        self.assertEqual(self.orders.find_one({"_id": doc_id})["initial_price"], 10000)
        self.assertEqual(modify.call_count, 2)
        cancel.assert_called_once_with("a1", "1", "ETF", "KRX")
        self.assertEqual(r3["follow_action"], "canceled")
        self.assertEqual(r3["status"], "canceled")

    def test_auto_first_round_order_cancels_pending_when_exceeded(self):
        self.strategy["config"]["trigger_pct"] = 10
        doc_id = self.orders.insert_one(
            {
                "account_id": "a1",
                "pool": "test",
                "strategy_id": "s1",
                "strategy_label": "종목",
                "env": "live",
                "ticker": "ETF",
                "country": "kor",
                "instrument_kind": "etf",
                "venue": "KRX",
                "side": "buy",
                "round": 1,
                "price": 1000,
                "initial_price": 1000,
                "quantity": 10,
                "filled_quantity": 0,
                "average_fill_price": 0.0,
                "status": "pending",
                "order_no": "1",
                "created_at": orders._now().isoformat(),
                "slack": {"auto": True, "thread_ts": "T1", "message_ts": "M1", "channel": "C1"},
            }
        ).inserted_id
        canceled_flag = [False]
        with (
            patch.object(orders, "fetch_best_quote", return_value={"bid": 1025, "ask": 1026, "depth": None}),
            patch.object(orders, "_current_order_no", return_value="1"),
            patch.object(
                orders,
                "refresh_account_orders",
                side_effect=lambda _: canceled_flag[0]
                and self.orders.update_one({"_id": doc_id}, {"$set": {"status": "canceled"}}),
            ),
            patch.object(
                orders,
                "cancel_order",
                side_effect=lambda *args: canceled_flag.__setitem__(0, True) or {"message": "취소"},
            ) as cancel,
            patch.object(orders, "broker_modify_order") as modify,
        ):
            result = orders.follow_record(doc_id)
        cancel.assert_called_once()
        modify.assert_not_called()
        self.assertEqual(result["follow_action"], "canceled")

    def test_follow_record_keeps_order_when_refresh_detects_partial_fill(self):
        self.strategy["config"]["trigger_pct"] = 10
        doc_id = self.orders.insert_one(
            {
                "account_id": "a1",
                "pool": "test",
                "strategy_id": "s1",
                "strategy_label": "종목",
                "env": "live",
                "ticker": "ETF",
                "country": "kor",
                "instrument_kind": "etf",
                "venue": "KRX",
                "side": "buy",
                "round": 1,
                "price": 1000,
                "initial_price": 1000,
                "quantity": 10,
                "filled_quantity": 0,
                "average_fill_price": 0.0,
                "status": "pending",
                "order_no": "1",
                "created_at": orders._now().isoformat(),
                "slack": {"auto": True},
            }
        ).inserted_id

        def mark_partial(_):
            self.orders.update_one({"_id": doc_id}, {"$set": {"status": "partial", "filled_quantity": 2}})

        with (
            patch.object(orders, "fetch_best_quote", return_value={"bid": 1025, "ask": 1026, "depth": None}),
            patch.object(orders, "_current_order_no", return_value="1"),
            patch.object(orders, "refresh_account_orders", side_effect=mark_partial),
            patch.object(orders, "cancel_order") as cancel,
            patch.object(orders, "broker_modify_order", return_value={"message": ""}) as modify,
        ):
            result = orders.follow_record(doc_id)

        cancel.assert_not_called()
        modify.assert_called_once_with("a1", "1", "ETF", 8, 1020, "KRX")
        self.assertEqual(result["follow_action"], "modified")
        self.assertEqual(result["price"], 1020)

    def test_follow_auto_orders_withdraws_canceled_thread_and_falls_back_when_pair_remains(self):
        base_record = {
            "_id": "oid-1",
            "account_id": "a1",
            "pool": "test",
            "strategy_id": "s1",
            "strategy_label": "종목",
            "env": "live",
            "ticker": "ETF",
            "country": "kor",
            "venue": "KRX",
            "side": "buy",
            "round": 1,
            "quantity": 10,
            "price": 1000,
            "slack": {"auto": True, "thread_ts": "T1", "message_ts": "M1", "channel": "C1"},
        }
        canceled_view = {
            "id": "oid-1",
            "status": "canceled",
            "filled_quantity": 0,
            "follow_action": "canceled",
            "pair_id": None,
        }
        with (
            patch.object(slack, "auto_follow_orders", return_value=[base_record]),
            patch.object(slack, "batch_signal_lock", lambda *args: nullcontext()),
            patch.object(slack, "follow_record", return_value=canceled_view),
            patch.object(slack, "mark_slack_notified") as mark_notified,
            patch.object(slack, "release_signal_reservation") as release,
            patch.object(slack, "withdraw_signal", return_value=True) as withdraw,
            patch("utils.strategy_trade_notify.forget_signal_log") as forget_log,
            patch.object(slack, "_finish") as finish,
        ):
            count = slack.follow_auto_orders(set())

        self.assertEqual(count, 1)
        mark_notified.assert_called_once_with("oid-1")
        release.assert_called_once_with("T1")
        withdraw.assert_called_once_with("T1", "follow_limit", "취소 주문가 1,000원")
        forget_log.assert_called_once_with("T1")
        finish.assert_not_called()

        with (
            patch.object(slack, "auto_follow_orders", return_value=[base_record]),
            patch.object(slack, "batch_signal_lock", lambda *args: nullcontext()),
            patch.object(slack, "follow_record", return_value=canceled_view),
            patch.object(slack, "mark_slack_notified"),
            patch.object(slack, "release_signal_reservation"),
            patch.object(slack, "withdraw_signal", return_value=False),
            patch("utils.strategy_trade_notify.forget_signal_log") as forget_log2,
            patch.object(slack, "_finish") as finish2,
        ):
            count2 = slack.follow_auto_orders(set())

        self.assertEqual(count2, 1)
        forget_log2.assert_not_called()
        finish2.assert_called_once()

    def test_auto_follow_orders_includes_manual_orders_and_excludes_confirmed_or_non_round(self):
        base = {
            "account_id": "a1",
            "status": "pending",
            "order_no": "1",
            "round": 1,
            "slack": {"auto": False, "thread_ts": "1", "message_ts": "2", "channel": "C1"},
        }
        self.orders.insert_one({**base, "_id": "auto", "slack": {**base["slack"], "auto": True}})
        self.orders.insert_one({**base, "_id": "manual", "signal_origin": orders.SOURCE_MANUAL_ORDER})
        self.orders.insert_one({**base, "_id": "confirmed", "signal_origin": orders.SOURCE_CONFIRMED})
        self.orders.insert_one({**base, "_id": "api", "signal_origin": orders.SOURCE_MANUAL_ORDER, "round": None})
        self.orders.insert_one({**base, "_id": "no_slack", "signal_origin": orders.SOURCE_MANUAL_ORDER, "slack": None})
        self.assertEqual([doc["_id"] for doc in orders.auto_follow_orders()], ["auto", "manual"])

    def test_open_confirm_modal_skips_db_lookup_and_handle_block_action_fills(self):
        client = Mock()
        client.views_open.return_value = {"view": {"id": "V1"}}
        payload = {
            "trigger_id": "T1",
            "channel": {"id": "C1"},
            "message": {"ts": "2", "thread_ts": "1"},
            "actions": [
                {
                    "action_id": slack.OPEN_ACTION_ID,
                    "value": slack.json.dumps(
                        {
                            "request": {
                                "env": "live",
                                "round": 1,
                                "account_id": "a1",
                                "pool": "test",
                                "strategy_id": "s1",
                                "side": "buy",
                                "label": "종목",
                                "ticker": "ETF",
                                "quantity": 10,
                            }
                        }
                    ),
                }
            ],
        }
        with (
            patch.object(slack, "_slack_client", return_value=client),
            patch.object(slack, "account_env", side_effect=AssertionError("모달 오픈 시 DB 조회 금지")),
            patch.object(slack, "fill_confirm_modal") as fill,
        ):
            slack.handle_block_action(payload)
        client.views_open.assert_called_once()
        fill.assert_called_once()
        self.assertEqual(fill.call_args.args[0]["view_id"], "V1")

    def test_reserve_signal_for_order_recovers_stale_reservation_after_ttl(self):
        from datetime import UTC

        self.messages.insert_one({"thread_ts": "1", "ts": "1"})
        self.assertTrue(threads.reserve_signal_for_order("1", "1"))
        # 3분 이내 중복 선점은 막는다.
        self.assertFalse(threads.reserve_signal_for_order("1", "1"))
        # 시각이 3분 이상 지난 고착 선점은 다시 선점할 수 있다.
        stale = datetime.now(UTC).replace(tzinfo=None) - threads._ORDER_RESERVE_TTL - timedelta(seconds=1)
        self.messages.docs[0]["order_reserved_at"] = stale
        self.assertTrue(threads.reserve_signal_for_order("1", "1"))
        # order_reserved_at 이 없는 구형 고착 문서도 재선점 가능하다.
        self.messages.docs[0].pop("order_reserved_at", None)
        self.assertTrue(threads.reserve_signal_for_order("1", "1"))

    def test_different_account_or_side_can_have_separate_signal(self):
        self.manual()
        entry = self.sent["s1:1-buy"]
        self.assertIsNone(notify._matching_signal(self.sent, {**entry, "strategy_id": "s2", "account_id": "a2"}))
        self.assertIsNone(notify._matching_signal(self.sent, {**entry, "action": "sell"}))
        self.assertIsNotNone(notify._matching_signal(self.sent, {**entry, "strategy_id": "s2"}))

    def test_order_record_source_flows_to_ledger(self):
        self.manual()
        base = orders._record_base(
            "live",
            "a1",
            "test",
            "s1",
            1,
            {
                "strategy_label": "종목",
                "ticker": "ETF",
                "quantity": 10,
                "venue": "KRX",
                "country": "kor",
                "instrument_kind": "etf",
            },
            {"thread_ts": "1"},
        )
        self.assertEqual(orders._fill_source(base), "manual_order")
        self.assertEqual(orders._fill_source({"round": 1}), "confirmed")
        # 회차 없는 주문은 API 주문 모달, 자동 주문 표시가 있으면 자동이다.
        self.assertEqual(orders._fill_source({"round": None}), "api")
        self.assertEqual(orders._fill_source({"round": 1, "slack": {"auto": True}}), "auto")

    def test_manual_message_submits_order_at_once_as_manual(self):
        _, trigger, _ = notify._manual_order(self.payload, fresh=False)
        with (
            patch.object(slack, "find_duplicate_order", return_value=None),
            patch.object(slack, "account_env", return_value="live"),
            patch.object(slack, "send_thread_message", return_value="reply") as send,
            patch.object(slack, "register_signal_thread") as register,
            patch.object(slack, "get_slack_channel", return_value="test"),
            patch.object(slack, "resolve_order", side_effect=AssertionError("발송 시 주문 호가 조회 금지")),
            patch.object(slack, "_submit_order") as submit,
        ):
            self.assertEqual(_REAL_SEND_ORDER_MESSAGES(self.strategy, [trigger], "root"), 1)
        self.assertEqual(send.call_args.args[2], "root")
        self.assertEqual(register.call_args.args[2][0]["request"]["side"], "buy")
        # 화면에서 확인한 수동 주문은 버튼 확인과 같은 경로로 바로 내고, 자동 주문 표시는 붙이지 않는다.
        target = submit.call_args.args[0]
        self.assertEqual((target["thread_ts"], target["message_ts"], target["kind"]), ("root", "reply", "order"))
        self.assertFalse(target["request"]["auto"])

    def test_manual_reply_has_no_ttl_and_close_keeps_buttons(self):
        self.manual()
        with (
            patch.object(threads, "send_slack_message_v2", return_value="reply"),
            patch.object(threads, "get_slack_channel", return_value="test"),
        ):
            _REAL_SEND_THREAD_MESSAGE("답글", thread_ts="1")
        self.assertNotIn("expires_at", self.messages.find_one({"ts": "reply"}))
        with (
            patch.object(
                slack,
                "signal_threads",
                return_value=[{"thread_ts": "1", "messages": [{"request": {"strategy_id": "s1"}}]}],
            ),
            patch.object(slack, "_update_message") as update,
        ):
            self.assertEqual(_REAL_CLOSE_THREADS([self.strategy]), 0)
        update.assert_not_called()

    def test_screen_hides_withdraw_after_order_and_signal_after_fill(self):
        self.manual()
        result = notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})
        signal = result["strategies"][0]["rounds"][0]["slack_signals"][0]
        self.assertTrue(signal["manual"])
        self.assertTrue(signal["can_withdraw"])
        order = {"round": 1, "side": "buy", "slack": {"thread_ts": "1", "message_ts": "1"}}
        self.orders.insert_one({**order, "status": "pending", "filled_quantity": 4})
        result = notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})
        self.assertFalse(result["strategies"][0]["rounds"][0]["slack_signals"][0]["can_withdraw"])
        self.orders.update_one({"slack.message_ts": "1"}, {"$set": {"status": "filled", "filled_quantity": 10}})
        result = notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})
        self.assertEqual(result["strategies"][0]["rounds"][0]["slack_signals"], [])

    def test_filled_message_does_not_block_other_automatic_message(self):
        self.manual()
        root = self.messages.docs[0]
        root["signal_entries"][0]["origin"] = "auto"
        self.orders.insert_one(
            {
                "round": 1,
                "side": "buy",
                "slack": {"thread_ts": "1", "message_ts": "one"},
                "status": "filled",
                "filled_quantity": 10,
            }
        )
        self.assertFalse(threads.reserve_signal_for_order("1", "one"))
        self.assertTrue(threads.reserve_signal_for_order("1", "two"))
        self.assertNotIn("signal_completed", root)

    def test_korean_first_entry_windows_and_next_entry_time(self):
        cases = (
            (9, 19, 59, False, "09:20"),
            (9, 20, 0, True, "09:20"),
            (9, 29, 59, True, "09:20"),
            (9, 30, 0, False, "15:00"),
            (14, 59, 59, False, "15:00"),
            (15, 0, 0, True, "15:00"),
            (15, 9, 59, True, "15:00"),
            (15, 10, 0, False, "09:20"),
        )
        with patch("utils.market_session.is_instrument_trading_time", return_value=True):
            for hour, minute, second, allowed, next_time in cases:
                now = datetime(2026, 11, 30, hour, minute, second, tzinfo=trade_service.KST)
                with self.subTest(now=now):
                    opened, start = trade_service._first_entry_at("etf", "kor", now=now)
                    self.assertEqual((opened, f"{start:%H:%M}"), (allowed, next_time))

    def test_first_entry_schedule_skips_weekends_after_close_or_on_holiday(self):
        for now, expected in (
            (datetime(2026, 11, 27, 15, 10, tzinfo=trade_service.KST), datetime(2026, 11, 30, 9, 20)),
            (datetime(2026, 11, 28, 12, 0, tzinfo=trade_service.KST), datetime(2026, 11, 30, 9, 20)),
            (datetime(2026, 11, 30, 10, 0, tzinfo=trade_service.KST), datetime(2026, 11, 30, 15, 0)),
        ):
            with self.subTest(now=now):
                opened, start = trade_service._first_entry_at("etf", "kor", now=now)
                self.assertFalse(opened)
                self.assertEqual(start, expected.replace(tzinfo=trade_service.KST))

    def _signals(
        self, now: datetime, *, prices: tuple[int, ...], close: int, today: str = "", market_date: str = "2026-11-30"
    ) -> dict:
        """보유 회차(``prices`` 체결가)와 오늘 체결(``today`` — B 매수·S 매도 순서)로 만든 전략 현황."""
        setting = {
            "pool": "test",
            "ticker": "ETF",
            "name": "종목",
            "trigger_pct": 3,
            "round_size": 100,
            "rounds": 5,
            "mode": "auto",
            "exchange": None,
        }
        lots = tuple(ledger.Lot(10, price, "2026-11-27", ledger.SOURCE_HTS) for price in prices)
        trades = tuple(
            ledger.Trade("2026-11-30", side == "B", 10, 100, ledger.SOURCE_HTS, str(index))
            for index, side in enumerate(today)
        )
        state = ledger.Ledger(len(lots) * 10, lots, trades, (), now.isoformat(), "kor", market_date, 100)
        with (
            patch.object(trade_service, "datetime", wraps=datetime) as clock,
            patch.object(trade_service, "krw_rate", return_value=1),
            patch.object(trade_service, "_load_ticker_status", return_value={"close": close, "name": "종목"}),
            patch("utils.market_session.is_instrument_trading_time", return_value=True),
        ):
            clock.now.return_value = now
            return trade_service._build_strategy_view(
                "s1", setting, {"ETF": close}, state, 10000000, kind="etf", country="kor"
            )

    def test_price_signals_fire_outside_first_entry_windows(self):
        midday = datetime(2026, 11, 30, 10, 0, tzinfo=trade_service.KST)
        # 구간 밖이어도 매도가·매수가에 닿으면 신호가 난다.
        self.assertTrue(self._signals(midday, prices=(100,), close=110)["rounds"][0]["sell_reached"])
        self.assertTrue(self._signals(midday, prices=(100,), close=90)["rounds"][1]["buy_reached"])
        # 1호(보유 없음)만 구간에서 산다.
        waiting = self._signals(midday, prices=(), close=100)
        self.assertFalse(waiting["rounds"][0]["buy_reached"])
        self.assertEqual(waiting["status"]["first_entry_time"], "15:00")
        entry = self._signals(datetime(2026, 11, 30, 15, 5, tzinfo=trade_service.KST), prices=(), close=100)
        self.assertTrue(entry["rounds"][0]["buy_reached"])
        self.assertTrue(entry["rounds"][0]["close_entry"])

    def test_daily_net_fill_limit_blocks_one_direction_only(self):
        midday = datetime(2026, 11, 30, 10, 0, tzinfo=trade_service.KST)
        # 오늘 매수 2번(순 +2) — 매수선에 닿아도 더 사지 않고, 매도는 낸다.
        bought = self._signals(midday, prices=(100, 97), close=90, today="BB")
        self.assertTrue(bought["status"]["day_buy_blocked"])
        self.assertFalse(bought["rounds"][2]["buy_reached"])
        self.assertTrue(self._signals(midday, prices=(100, 97), close=110, today="BB")["rounds"][1]["sell_reached"])
        # 매수 2번 뒤 매도 1번(순 +1) — 매수가 다시 열린다.
        self.assertTrue(self._signals(midday, prices=(100,), close=90, today="BBS")["rounds"][1]["buy_reached"])
        # 오늘 매도 2번(순 −2) — 매도가에 닿아도 더 팔지 않는다. 매수 1번이 끼면(순 −2 → 매수1·매도3) 세 번째까지 판다.
        sold = self._signals(midday, prices=(100,), close=110, today="SS")
        self.assertTrue(sold["status"]["day_sell_blocked"])
        self.assertFalse(sold["rounds"][0]["sell_reached"])
        self.assertTrue(self._signals(midday, prices=(100,), close=110, today="BSS")["rounds"][0]["sell_reached"])
        self.assertFalse(self._signals(midday, prices=(100,), close=110, today="BSSS")["rounds"][0]["sell_reached"])
        # 1호도 매수 한 번이다 — 순 +2 면 구간 안이어도 사지 않는다.
        window = datetime(2026, 11, 30, 15, 5, tzinfo=trade_service.KST)
        self.assertFalse(self._signals(window, prices=(), close=100, today="BBSSBB")["rounds"][0]["buy_reached"])

    def test_price_reached_with_zero_shares_reports_round_budget_hold(self):
        midday = datetime(2026, 11, 30, 10, 0, tzinfo=trade_service.KST)
        pending = self._signals(midday, prices=(1200000,), close=1164001)
        self.assertLess(pending["status"]["next_buy_drop_pct"], 0)
        self.assertIsNone(pending["rounds"][1]["round_budget_hold"])

        blocked = self._signals(midday, prices=(1200000,), close=1100000)
        self.assertGreater(blocked["status"]["next_buy_drop_pct"], 0)
        self.assertEqual(
            blocked["rounds"][1]["round_budget_hold"]["reason"], "회차 금액 1,000,000원 · 1주 필요 금액 1,100,000원"
        )
        self.assertEqual(notify.collect_triggers({**blocked, "account_id": "m_1"}), [])

        affordable = self._signals(midday, prices=(1200000,), close=1000000)
        self.assertIsNone(affordable["rounds"][1]["round_budget_hold"])
        self.assertEqual(notify.collect_triggers({**affordable, "account_id": "m_1"})[0]["quantity"], 1)

    def test_stale_ledger_emits_no_signal(self):
        midday = datetime(2026, 11, 30, 10, 0, tzinfo=trade_service.KST)
        stale = self._signals(midday, prices=(100,), close=110, market_date="2026-11-27")
        self.assertFalse(stale["status"]["ledger_current"])
        self.assertFalse(stale["rounds"][0]["sell_reached"])

    def test_manual_first_entry_allowed_when_automatic_entry_is_skipped(self):
        self.strategy["rounds"][0].update(buy_reached=False, close_entry=False)
        self.strategy["status"]["first_entry_time"] = "15:00"
        preview = notify.preview_manual_order(self.payload)
        self.assertEqual((preview["round"], preview["side"], preview["quantity"]), (1, "buy", 10))
        orders.place_limit_order.assert_not_called()

    def test_fill_sources_distinguish_manual_order(self):
        rows = [
            {
                "ticker": "ETF",
                "order_no": str(i),
                "side": "buy",
                "filled_quantity": 1,
                "average_fill_price": 100,
                "buy_sell": "buy",
            }
            for i in range(1, 4)
        ]
        sources = {("20300102", "2"): "manual_order", ("20300102", "3"): "confirmed"}
        with patch("utils.strategy_trade_ledger.is_buy", return_value=True):
            trades = _day_trades(rows, "ETF", datetime(2030, 1, 2).date(), sources)
        self.assertEqual([t.source for t in trades], ["hts", "manual_order", "confirmed"])

    def test_first_round_uses_double_amount_and_later_rounds_use_single(self):
        from utils.strategy_trade_config import round_amount_manwon, strategy_max_capital_krw

        self.assertEqual(round_amount_manwon(100, 1), 200)
        self.assertEqual(round_amount_manwon(100, 2), 100)
        with self.assertRaises(ValueError):
            round_amount_manwon(100, 0)

        self.assertEqual(strategy_max_capital_krw(100, 0), 0)
        self.assertEqual(strategy_max_capital_krw(100, 1), 2_000_000)
        self.assertEqual(strategy_max_capital_krw(100, 5), 6_000_000)

        self.strategy["config"]["round_size"] = 100
        self.strategy["cash"] = 10_000_000
        with (
            patch.object(orders, "require_order_session"),
            patch.object(orders, "resolve_order_quote", return_value=("KRX", "매수 1호가", 10_000, None)),
            patch.object(orders, "krw_rate", return_value=1.0),
        ):
            first = orders.resolve_order("a1", "test", "s1", "buy", 1, fresh=False)
            self.strategy["status"]["held_count"] = 1
            self.strategy["rounds"] = [
                {"round": 1, "held": True, "is_next": False, "quantity": 200, "sell_limit": 10_800},
                {
                    "round": 2,
                    "held": False,
                    "is_next": True,
                    "buy_limit": 9_200,
                    "close_entry": False,
                    "sell_limit": None,
                },
            ]
            second = orders.resolve_order("a1", "test", "s1", "buy", 2, fresh=False)
            # round_no 를 넘기지 않는 자동/단건 경로도 held_count+1 회차 금액을 사용한다.
            self.strategy["status"]["held_count"] = 0
            self.strategy["rounds"] = [
                {"round": 1, "held": False, "is_next": True, "buy_limit": None, "close_entry": True, "sell_limit": None}
            ]
            auto_first = orders.resolve_order("a1", "test", "s1", "buy", None, fresh=False)

        self.assertEqual(first["quantity"], 200)
        self.assertEqual(auto_first["quantity"], 200)
        self.assertEqual(second["quantity"], 100)

    def test_stopped_strategy_hides_buy_and_sell_failure_badges(self):
        self._record_failure("s1", 1, "buy", "매수 실패")
        self._record_failure("s1", 2, "sell", "매도 실패")
        self.strategy["rounds"].append({**self.strategy["rounds"][0], "round": 2, "held": True})

        active = notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})["strategies"][0]
        self.assertEqual([row["order_failures"][0]["side"] for row in active["rounds"]], ["buy", "sell"])

        self.strategy["config"]["mode"] = "disabled"
        stopped = notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})["strategies"][0]
        self.assertEqual([row["order_failures"] for row in stopped["rounds"]], [[], []])

    def test_clearing_stopped_failures_keeps_other_strategies(self):
        self._record_failure("s1", 1, "buy", "매수 실패")
        self._record_failure("s1", 2, "sell", "매도 실패")
        self._record_failure("s2", 1, "buy", "다른 전략 매수 실패")
        self.config.insert_one({"_id": notify._ORDER_FAILURES_KEY, "failures": self.failures})
        with patch("utils.db_manager.get_db_connection", return_value={"system_config": self.config}):
            notify.clear_strategy_order_failures({"s1"})
        self.assertEqual(set(self.config.find_one({"_id": notify._ORDER_FAILURES_KEY})["failures"]), {"s2:1-buy"})

    def test_screen_hides_amount_limit_failure_when_current_headroom_covers_order(self):
        from fastapi_app.routes import strategy_trade

        reason = "오늘 주문 금액 한도(5,000,000원)를 넘습니다 — 순매수 이미 4,887,835원, 이번 998,760원입니다."
        self._record_failure("s1", 1, "buy", reason)
        for max_amount, should_show in ((5_000_000, True), (6_361_405, False), (10_000_000, False)):
            with (
                self.subTest(max_amount=max_amount),
                patch.object(
                    strategy_trade,
                    "load_strategy_trade_view",
                    return_value={"account_id": "a1", "strategies": [deepcopy(self.strategy)]},
                ),
                patch.object(
                    strategy_trade,
                    "order_limit_usage",
                    return_value={
                        "enabled": True,
                        "max_amount": max_amount,
                        "used_amount": 5_362_645,
                    },
                ),
            ):
                view = strategy_trade._screen_view("a1")
                self.assertEqual(bool(view["strategies"][0]["rounds"][0]["order_failures"]), should_show)
        self.assertEqual(self.failures["s1:1-buy"]["reason"], reason)

    def test_order_failure_withdraws_with_reason_records_screen_status_and_clears_on_success(self):
        from utils.strategy_trade_orders import OrderPrecheckError

        target = {
            "request": {
                "env": "live",
                "account_id": "a1",
                "ticker": "ETF",
                "strategy_id": "s1",
                "pool": "test",
                "side": "buy",
                "round": 1,
                "label": "종목",
                "quantity": 10,
                "rebuy": False,
            },
            "channel": "test",
            "message_ts": "reply",
            "thread_ts": "1",
        }
        self.manual()
        self.assertIn("s1:1-buy", self.sent)
        failure = OrderPrecheckError(
            "주문 전 확인에 실패했습니다. 주문은 전송하지 않았습니다. 다시 시도해주세요. 상세: 오늘 순매수 건수 한도(5건)를 넘습니다."
        )
        with (
            patch.object(slack, "place_order", side_effect=failure),
            patch.object(slack, "_update_message"),
            patch.object(slack, "_note_blocks", return_value=[]),
            patch.object(slack, "_open_blocks", return_value=[]) as reopen,
            patch.object(slack, "_release_reservation") as release,
            patch.object(slack, "logger"),
            patch.object(threads, "update_slack_message") as slack_update,
            patch.object(threads, "_delete_replies"),
            patch.object(threads, "_forget_replies"),
        ):
            self.assertIsNone(slack._place(target))

        release.assert_called_once_with(target)
        reopen.assert_not_called()
        slack_update.assert_called_once()
        withdrawn_line = slack_update.call_args.args[0]
        self.assertIn("주문 실패", withdrawn_line)
        self.assertIn("오늘 순매수 건수 한도(5건)를 넘습니다.", withdrawn_line)
        # 발송 이력이 비워져 조건 해소 시 다음 배치·수동 주문이 다시 시도할 수 있고, 화면 상태에 실패 사유가 남는다.
        self.assertNotIn("s1:1-buy", self.sent)
        view = notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})
        self.assertEqual(view["strategies"][0]["rounds"][0]["slack_signals"], [])
        self.assertEqual(len(view["strategies"][0]["rounds"][0]["order_failures"]), 1)
        self.assertEqual(view["strategies"][0]["rounds"][0]["order_failures"][0]["side"], "buy")
        self.assertIn("순매수 건수 한도", view["strategies"][0]["rounds"][0]["order_failures"][0]["reason"])

        # 이후 주문이 접수되면 실패 흔적은 지워진다.
        with (
            patch.object(
                slack,
                "place_order",
                return_value={
                    "id": "ord-1",
                    "strategy_label": "종목",
                    "quantity": 10,
                    "price": 100,
                    "country": "kor",
                    "venue": "KRX",
                    "signal_price": None,
                },
            ),
            patch.object(slack, "_run_post_order_updates"),
            patch.object(slack, "_update_message"),
            patch.object(slack, "_note_blocks", return_value=[]),
            patch.object(slack, "_cancel_blocks", return_value=[]),
        ):
            self.assertIsNotNone(slack._place(target))
        view = notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})
        self.assertEqual(view["strategies"][0]["rounds"][0]["order_failures"], [])

    def test_realized_summary_filters_by_market_date_for_kor_and_us(self):
        # 국장·미장 모두 최근 24시간이 아니라 market_date 와 일치하는 거래 세션 날짜 체결만 당일 집계에 포함한다.
        for country in ("kor", "us"):
            snapshot = ledger.Ledger(
                quantity=10,
                lots=(),
                trades=(
                    ledger.Trade("2026-12-02", True, 5, 100.0, ledger.SOURCE_AUTO, "1"),
                    ledger.Trade("2026-12-02", False, 5, 110.0, ledger.SOURCE_AUTO, "2", realized=50.0),
                    ledger.Trade("2026-12-03", True, 3, 120.0, ledger.SOURCE_AUTO, "3"),
                    ledger.Trade("2026-12-03", False, 2, 130.0, ledger.SOURCE_AUTO, "4", realized=20.0),
                ),
                manual_orders=(),
                computed_at="2026-12-03T17:00:00+09:00",
                country=country,
                market_date="2026-12-02",
                average_price=100.0,
            )
            summary = trade_service._realized_summary(snapshot, market_date="2026-12-03")
            self.assertEqual(summary["today_buy_count"], 1, country)
            self.assertEqual(summary["today_sell_count"], 1, country)
            self.assertEqual(
                summary["today_trades"],
                [
                    {"side": "buy", "price": 120.0, "shares": 3},
                    {"side": "sell", "price": 130.0, "shares": 2},
                ],
                country,
            )
            self.assertEqual(summary["today_buy_amount"], 360.0, country)
            self.assertEqual(summary["today_sell_amount"], 260.0, country)
            self.assertEqual(summary["realized_today"], 20.0, country)
            self.assertEqual(summary["recent_buy_count"], 2, country)
            self.assertEqual(summary["recent_sell_count"], 2, country)
            self.assertEqual(summary["realized_recent"], 70.0, country)

    def test_mark_sent_rounds_marks_pending_sync_only_for_unapplied_filled_orders(self):
        self.strategy["ledger_at"] = "2026-12-03T19:03:00+09:00"
        self.strategy["status"]["held_count"] = 1
        self.strategy["rounds"] = [
            {**self.strategy["rounds"][0], "round": 1, "held": False, "is_next": False},
            {**self.strategy["rounds"][0], "round": 2, "held": True, "is_next": False},
            {**self.strategy["rounds"][0], "round": 3, "held": False, "is_next": True},
        ]
        # 1호 매수(원장 계산 이전 체결), 2호 매수(이미 보유 반영), 2호 매도(만료), 3호 매수(원장 이후 체결·미반영)
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 1,
                "side": "buy",
                "status": "filled",
                "updated_at": "2026-12-03T19:02:00+09:00",
            }
        )
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 2,
                "side": "buy",
                "status": "filled",
                "updated_at": "2026-12-03T19:04:00+09:00",
            }
        )
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 2,
                "side": "sell",
                "status": "expired",
                "updated_at": "2026-12-03T19:04:00+09:00",
            }
        )
        self.orders.insert_one(
            {
                "strategy_id": "s1",
                "round": 3,
                "side": "buy",
                "status": "filled",
                "updated_at": "2026-12-03T19:04:00+09:00",
            }
        )
        view = notify.mark_sent_rounds({"strategies": [deepcopy(self.strategy)]})
        by_round = {row["round"]: row["pending_sync_sides"] for row in view["strategies"][0]["rounds"]}
        self.assertEqual(by_round[1], [])
        self.assertEqual(by_round[2], [])
        self.assertEqual(by_round[3], ["buy"])

    def test_preview_manual_order_blocks_in_flight_or_pending_sync_orders(self):
        self.strategy["ledger_at"] = "2026-12-03T19:03:00+09:00"
        with patch.object(orders, "find_duplicate_order", return_value={"status": "pending"}):
            with self.assertRaisesRegex(ValueError, "진행 중"):
                notify.preview_manual_order(self.payload)

        self.orders.insert_one(
            {
                "account_id": "a1",
                "strategy_id": "s1",
                "round": 1,
                "side": "buy",
                "status": "filled",
                "updated_at": "2026-12-03T19:04:00+09:00",
            }
        )
        with self.assertRaisesRegex(ValueError, "반영 중"):
            notify.preview_manual_order(self.payload)

    def test_notify_finished_orders_refreshes_filled_trade_ledgers_and_ignores_errors(self):
        records = [
            {"_id": "o1", "account_id": "a1", "ticker": "AAPL", "round": 3, "filled_quantity": 1},
            {"_id": "o2", "account_id": "a1", "ticker": "SPY", "round": None, "filled_quantity": 2},
            {"_id": "o3", "account_id": "a1", "ticker": "QQQ", "round": 1, "filled_quantity": 0},
            {"_id": "o4", "account_id": "a2", "ticker": "NVDA", "round": 2, "filled_quantity": 3},
        ]

        def fake_refresh(account_id, tickers):
            if account_id == "a2":
                raise RuntimeError("refresh failed")
            return {}

        with (
            patch.object(slack, "refresh_slack_order_accounts", return_value={}),
            patch.object(slack, "finished_slack_orders", return_value=records),
            patch.object(slack, "_target_of", side_effect=lambda record: record),
            patch.object(slack, "serialize_order", side_effect=lambda record: record),
            patch.object(slack, "_finish"),
            patch.object(slack, "mark_slack_notified"),
            patch.object(slack, "refresh_ledgers", side_effect=fake_refresh) as refresh_mock,
            patch.object(slack, "logger"),
        ):
            sent, failures = slack.notify_finished_orders()

        self.assertEqual(sent, 4)
        self.assertEqual(failures, {})
        self.assertEqual(refresh_mock.call_args_list[0].args, ("a1", ["AAPL"]))
        self.assertEqual(refresh_mock.call_args_list[1].args, ("a2", ["NVDA"]))


class TradeLedgerRecoveryTest(TestCase):
    """회차 복구·설정 저장·주문 차단이 실제 보유를 추정값으로 바꾸지 않는지 검증한다."""

    def setUp(self):
        self.today = date(2026, 11, 24)
        self.cache = MemoryCollection()
        self.rows = {}
        timeline = [
            ("2026-10-21", True, 37, 16750),
            ("2026-10-22", True, 39, 16750),
            ("2026-10-27", True, 74, 15980),
            ("2026-11-09", False, 50, 16060),
            ("2026-11-12", True, 64, 15625),
            ("2026-11-13", False, 64, 15980),
            ("2026-11-18", True, 36, 15740),
            ("2026-11-20", False, 23, 15610),
        ]
        for index, (day, buy, quantity, price) in enumerate(timeline):
            self.rows[date.fromisoformat(day)] = [
                {
                    "ticker": "ETF",
                    "order_no": str(index + 1),
                    "side_label": "매수" if buy else "매도",
                    "filled_quantity": quantity,
                    "average_fill_price": price,
                }
            ]
        day = date(2026, 10, 21)
        while day < self.today:
            if day.weekday() < 5:
                self.cache.insert_one({"_id": f"a1:{day:%Y%m%d}", "rows": self.rows.get(day, [])})
            day += timedelta(days=1)
        self.sources = {
            ("20261113", "6"): ledger.SOURCE_AUTO,
            ("20261120", "8"): ledger.SOURCE_API,
        }
        self.history = ledger._History("a1", self.today, [], self.sources)
        self.collection = Mock()
        self.collection.find_one.return_value = {}
        self.current = {
            "s1": {
                "account_id": "a1",
                "ticker": "ETF",
                "pool": "test",
                "name": "종목",
                "trigger_pct": 5,
                "round_size": 10,
                "rounds": 10,
                "mode": "manual",
            }
        }
        patches = [
            patch("utils.db_manager.get_db_connection", side_effect=AssertionError("실제 DB 금지")),
            patch.object(ledger, "account_country", return_value="kor"),
            patch.object(ledger, "_cache", return_value=self.cache),
            patch.object(ledger, "_past_fills", side_effect=self.recent_fills),
            patch.object(ledger, "list_day_orders", side_effect=AssertionError("과거 추가 API 조회 금지")),
            patch.object(
                trade_service, "_trade_account_docs", return_value=[{"account_id": "a1", "country_code": "kor"}]
            ),
            patch.object(trade_service, "load_settings", return_value={"strategies": self.current}),
            patch.object(trade_service, "_eligible_pool_kinds", return_value=[]),
            patch.object(trade_service, "_ticker_options", return_value={}),
            patch.object(trade_service, "_settings_collection", return_value=self.collection),
            patch.object(trade_service, "_withdraw_changed_signals"),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def recent_fills(self, account, day):
        if day < self.today - timedelta(days=ledger.LOOKBACK_DAYS):
            raise AssertionError("최근 기간 이전은 저장 캐시만 사용해야 합니다.")
        return self.rows.get(day, [])

    def save(self, changes):
        row = {**self.current["s1"], "strategy_id": "s1", **changes}
        trade_service._save_account_trade("a1", True, [row], [])

    def test_stopping_and_reenabling_both_clear_old_failure_badges(self):
        with patch.object(notify, "clear_strategy_order_failures") as clear:
            self.save({"mode": "disabled"})
            clear.assert_called_once_with({"s1"})
            clear.reset_mock()

            self.current["s1"]["mode"] = "disabled"
            self.save({"mode": "manual"})
            clear.assert_called_once_with({"s1"})

    def test_amount_and_nonreducing_settings_save_without_unblocking_orders(self):
        for changes in ({"round_size": 50}, {"trigger_pct": 8}, {"rounds": 12}, {}):
            with self.subTest(changes=changes), patch.object(trade_service, "read_ledgers") as read:
                self.collection.update_one.reset_mock()
                self.save(changes)
                read.assert_not_called()
                self.collection.update_one.assert_called_once()
                saved = self.collection.update_one.call_args.args[1]["$set"]["strategies.s1"]
                self.assertEqual(saved["round_size"], changes.get("round_size", 10))
        with (
            patch.object(orders, "account_env", return_value="live"),
            patch.object(orders, "load_strategy_view", return_value={"error": "과거 체결 이력 부족"}),
            patch.object(orders, "submit_order_record") as submit,
        ):
            with self.assertRaises(orders.OrderPrecheckError):
                orders.place_order("a1", "test", "s1", "sell", 1, {"thread_ts": "root"})
        submit.assert_not_called()

    def test_reducing_rounds_requires_known_ledger_and_sufficient_rounds(self):
        with patch.object(trade_service, "read_ledgers", return_value={"ETF": ledger.LedgerError("이력 부족")}):
            with self.assertRaises(ValueError):
                self.save({"rounds": 5})
        self.collection.update_one.assert_not_called()
        known = SimpleNamespace(lots=[ledger.Lot(1, 100, "2026-10-21", ledger.SOURCE_HTS)] * 3)
        with patch.object(trade_service, "read_ledgers", return_value={"ETF": known}):
            with self.assertRaises(ValueError):
                self.save({"rounds": 2})
            self.collection.update_one.assert_not_called()
            self.save({"rounds": 5})
        self.collection.update_one.assert_called_once()

    def test_cached_recovery_matches_broker_quantity_and_preserves_old_prices(self):
        trades, closing = ledger._from_window(self.history, "ETF", 113)
        lots = ledger._replay(closing, [])
        self.assertEqual(sum(lot.shares for lot in lots), 113)
        self.assertEqual(
            [(lot.shares, lot.price) for lot in lots], [(37, 16750), (39, 16750), (24, 15980), (13, 15740)]
        )
        self.assertEqual(trades[0].day, "2026-10-21")
        later = ledger._History("a1", date(2026, 12, 31), [], self.sources)
        _, carried = ledger._from_anchor(
            {"as_of": "2026-11-23", "lots": [lot.__dict__ for lot in closing]}, later, "ETF", 113
        )
        self.assertEqual(carried, closing)

    def test_cached_gap_does_not_bridge_to_older_trades_or_save_anchor(self):
        self.cache.delete_one({"_id": "a1:20261023"})
        with self.assertRaises(ledger.LedgerError) as caught:
            ledger._from_window(self.history, "ETF", 113)
        self.assertIn("2026-10-23", str(caught.exception))
        self.assertIn("76주", str(caught.exception))
        empty = Mock()
        empty.find.return_value = []
        frozen = datetime(2026, 11, 24, 10, tzinfo=ledger.KST)
        with (
            patch.object(ledger, "datetime", wraps=datetime) as clock,
            patch.object(ledger, "_consistent_snapshot", return_value=({"ETF": (113, 16000)}, [])),
            patch.object(orders, "order_sources", return_value=self.sources),
            patch.object(ledger, "_anchors", return_value=empty),
            patch.object(ledger, "_snapshots", return_value=empty),
            patch.object(ledger, "_replace_ledger_document") as write,
        ):
            clock.now.return_value = frozen
            result = ledger.refresh_ledgers("a1", ["ETF"])
        self.assertIsInstance(result["ETF"], ledger.LedgerError)
        self.assertEqual(write.call_count, 1)
        self.assertIn("error", write.call_args.args[1])
        self.assertNotIn("lots", write.call_args.args[1])

    def test_cached_quantity_mismatch_is_not_accepted_as_new_basis(self):
        with self.assertRaises(ledger.LedgerError):
            ledger._from_window(self.history, "ETF", 112)

    def test_price_reversed_buys_sort_descending_and_sell_consumes_cheapest_first(self):
        # NVDA 사례처럼 중간 가격 매수가 섞여도 가격 내림차순으로 1~N호가 정렬되고 가장 싼 로트부터 매도된다.
        buys = [
            ledger.Trade("2026-11-12", True, 15, 168.60, ledger.SOURCE_HTS, "1"),
            ledger.Trade("2026-11-16", True, 6, 157.93, ledger.SOURCE_HTS, "2"),
            ledger.Trade("2026-11-18", True, 1, 154.08, ledger.SOURCE_API, "3"),
            ledger.Trade("2026-11-23", True, 3, 132.61, ledger.SOURCE_API, "4"),
            ledger.Trade("2026-11-23", True, 1, 136.15, ledger.SOURCE_API, "5"),
            ledger.Trade("2026-11-23", True, 1, 136.90, ledger.SOURCE_API, "6"),
        ]
        lots = ledger._replay([], buys)
        self.assertEqual(
            [(lot.shares, lot.price) for lot in lots],
            [(15, 168.60), (6, 157.93), (1, 154.08), (1, 136.90), (1, 136.15), (3, 132.61)],
        )
        recorded: list[ledger.Trade] = []
        after_sell = ledger._replay(
            lots, [ledger.Trade("2026-11-24", False, 4, 152.26, ledger.SOURCE_AUTO, "7")], recorded
        )
        self.assertEqual(
            [(lot.shares, lot.price) for lot in after_sell],
            [(15, 168.60), (6, 157.93), (1, 154.08), (1, 136.90)],
        )
        self.assertAlmostEqual(recorded[0].realized, 3 * (152.26 - 132.61) + 1 * (152.26 - 136.15))

    def test_intraday_flat_point_excludes_prior_unknown_holdings(self):
        row = {
            "ticker": "ETF",
            "order_no": "0",
            "side_label": "매도",
            "filled_quantity": 50,
            "average_fill_price": 17000,
        }
        self.cache.docs[0]["rows"].insert(0, row)
        trades, closing = ledger._from_window(self.history, "ETF", 113)
        self.assertTrue(trades[0].buy)
        self.assertEqual(sum(lot.shares for lot in closing), 113)

    def test_invalid_remaining_buy_price_is_not_replaced_with_average(self):
        self.rows[date(2026, 11, 18)][0]["average_fill_price"] = 0
        with self.assertRaises(ledger.LedgerError):
            ledger._from_window(self.history, "ETF", 113)


class MeritzOrderTransportTest(TestCase):
    """주문 전 조회 복구와 주문 전송의 중복 방지를 외부 호출 없이 검증한다."""

    def setUp(self):
        self.response = Mock(status_code=200)
        self.response.json.return_value = {"rsp_cd": "5766", "data": []}
        patches = {
            "token": patch.object(meritz, "_access_token", return_value="secret-token"),
            "token_db": patch.object(meritz, "_token_collection", return_value=Mock(find_one=Mock(return_value={}))),
            "mac": patch.object(meritz, "_mac_address", return_value="secret-mac"),
            "refresh": patch.object(meritz, "_issue_token", return_value="refreshed-token"),
            "get": patch.object(meritz.requests, "get", return_value=self.response),
            "post": patch.object(meritz.requests, "post", side_effect=AssertionError("실제 주문 금지")),
            "sleep": patch.object(meritz.time, "sleep"),
            "interval": patch.object(meritz, "_MIN_INTERVAL_SECONDS", 0),
            "logger": patch.object(meritz, "logger"),
            "db": patch("utils.db_manager.get_db_connection", side_effect=AssertionError("실제 DB 금지")),
        }
        self.mocks = {}
        for name, item in patches.items():
            self.mocks[name] = item.start()
            self.addCleanup(item.stop)

    def diagnostics(self):
        return "\n".join(call.args[0] % call.args[1:] for call in self.mocks["logger"].method_calls)

    def test_inquiry_recovers_after_connection_reset_and_timeout(self):
        self.mocks["get"].side_effect = [
            requests.ConnectionError(ConnectionResetError(54, "secret-token")),
            requests.ReadTimeout("secret-mac"),
            self.response,
        ]
        result = meritz._get("a1", meritz.HOLDINGS_PATH, {"private": "secret-query"})
        self.assertEqual(result["rsp_cd"], "5766")
        self.assertEqual(self.mocks["get"].call_count, 3)
        self.mocks["post"].assert_not_called()
        self.mocks["refresh"].assert_not_called()
        self.assertEqual([call.args[0] for call in self.mocks["sleep"].call_args_list], [0.5, 1.0])
        diagnostic = self.diagnostics()
        for expected in (
            meritz.HOLDINGS_PATH,
            "account=a1",
            "ConnectionResetError(errno=54)",
            "ReadTimeout",
            "outcome=recovered",
            "attempts=3",
            "elapsed_ms=",
            "request_id=",
        ):
            self.assertIn(expected, diagnostic)
        for secret in ("secret-token", "secret-mac", "secret-query", "authorization"):
            self.assertNotIn(secret, diagnostic)

    def test_exhausted_inquiry_never_submits_order(self):
        self.mocks["get"].side_effect = requests.ConnectionError(ConnectionResetError(54, "private-message"))
        with (
            patch.object(orders, "account_env", return_value="live"),
            patch.object(
                orders, "resolve_order", side_effect=lambda *args, **kwargs: meritz._get("a1", meritz.HOLDINGS_PATH, {})
            ),
            patch.object(orders, "submit_order_record") as submit,
        ):
            with self.assertRaises(orders.OrderPrecheckError) as caught:
                orders.place_order("a1", "test", "s1", "sell", 5, {"thread_ts": "root"})
        self.assertIn("주문은 전송하지 않았습니다", str(caught.exception))
        self.assertIn(meritz.HOLDINGS_PATH, str(caught.exception))
        self.assertIn("추적 ID", str(caught.exception))
        self.assertNotIn("private-message", str(caught.exception))
        self.assertEqual(self.mocks["get"].call_count, 3)
        submit.assert_not_called()
        self.mocks["post"].assert_not_called()
        self.assertIn("outcome=failed", self.diagnostics())

    def test_recovered_precheck_submits_exactly_once(self):
        self.response.json.return_value.update({"price": 100, "quantity": 4, "signal_price": 120})
        self.mocks["get"].side_effect = [requests.ReadTimeout(), self.response]
        with (
            patch.object(orders, "account_env", return_value="live"),
            patch.object(
                orders,
                "resolve_order",
                side_effect=lambda *args, **kwargs: meritz._get("a1", meritz.ORDER_HISTORY_PATH, {}),
            ),
            patch.object(orders, "_require_no_duplicate"),
            patch.object(orders, "_require_order_allowed"),
            patch.object(orders, "_record_base", return_value={}),
            patch.object(orders, "submit_order_record", return_value={"status": "pending"}) as submit,
        ):
            result = orders.place_order("a1", "test", "s1", "sell", 5, {"thread_ts": "root"})
        self.assertEqual(result["status"], "pending")
        self.assertEqual(self.mocks["get"].call_count, 2)
        submit.assert_called_once()

    def test_order_modify_cancel_posts_are_never_retried_on_network_errors(self):
        for path in (meritz.ORDER_PATH["buy"], meritz.ORDER_PATH["sell"], meritz.MODIFY_PATH, meritz.CANCEL_PATH):
            for failure in (requests.ConnectionError("secret-body"), requests.ReadTimeout("secret-body")):
                with self.subTest(path=path, error=type(failure).__name__):
                    self.mocks["post"].reset_mock()
                    self.mocks["post"].side_effect = failure
                    with self.assertRaises(OrderUncertainError) as caught:
                        meritz._request(
                            "a1", "POST", path, success=meritz._ORDER_CODES, body={"private": "secret-body"}
                        )
                    self.mocks["post"].assert_called_once()
                    self.assertIn("접수 여부", str(caught.exception))
                    self.assertNotIn("secret-body", str(caught.exception))
        self.mocks["get"].assert_not_called()
        self.mocks["refresh"].assert_not_called()
        self.mocks["sleep"].assert_not_called()

    def test_slack_reopens_only_known_unsent_order_not_uncertain_submission(self):
        target = {
            "request": {
                "env": "live",
                "account_id": "a1",
                "ticker": "ETF",
                "strategy_id": "s1",
                "pool": "test",
                "side": "sell",
                "round": 5,
                "label": "종목",
                "quantity": 4,
                "rebuy": False,
            },
            "channel": "test",
            "message_ts": "reply",
            "thread_ts": "root",
        }
        for failure, safe_to_retry in (
            (orders.OrderPrecheckError("주문 전 조회 실패. 주문은 전송하지 않았습니다."), True),
            (OrderUncertainError("접수 여부 불명"), False),
        ):
            with (
                self.subTest(failure=type(failure).__name__),
                patch.object(slack, "place_order", side_effect=failure),
                patch.object(slack, "_update_message"),
                patch.object(slack, "_note_blocks", return_value=[]),
                patch.object(slack, "_open_blocks", return_value=[]) as reopen,
                patch.object(slack, "send_thread_message") as send,
                patch.object(slack, "_release_reservation") as release,
                patch.object(slack, "withdraw_signal", return_value=True) as withdraw,
                patch("utils.strategy_trade_notify.forget_signal_log") as forget,
                patch("utils.strategy_trade_notify.record_order_failure") as record_fail,
                patch.object(slack, "logger"),
            ):
                self.assertIsNone(slack._place(target))
                if safe_to_retry:
                    release.assert_called_once_with(target)
                    withdraw.assert_called_once_with(
                        "root", "order_failed", "주문 전 조회 실패. 주문은 전송하지 않았습니다."
                    )
                    forget.assert_called_once_with("root")
                    record_fail.assert_called_once()
                    reopen.assert_not_called()
                    send.assert_not_called()
                else:
                    release.assert_not_called()
                    withdraw.assert_not_called()
                    reopen.assert_not_called()
                    self.assertIn("접수 여부", send.call_args.args[0])
        self.mocks["post"].assert_not_called()

    def test_permanent_inquiry_errors_are_not_retried(self):
        for error in (requests.exceptions.SSLError(), requests.exceptions.InvalidURL(), requests.RequestException()):
            with self.subTest(error=type(error).__name__):
                self.mocks["get"].reset_mock()
                self.mocks["get"].side_effect = error
                with self.assertRaises(BrokerApiError):
                    meritz._get("a1", meritz.HOLDINGS_PATH, {})
                self.mocks["get"].assert_called_once()
        self.mocks["sleep"].assert_not_called()

    def test_api_rejection_is_not_retried(self):
        self.response.json.return_value = {"rsp_cd": "denied", "rsp_msg": "조회 거부"}
        with self.assertRaises(BrokerApiError):
            meritz._get("a1", meritz.HOLDINGS_PATH, {})
        self.mocks["get"].assert_called_once()
        self.mocks["refresh"].assert_not_called()
        self.mocks["sleep"].assert_not_called()

    def test_explicit_token_rejection_refreshes_only_once(self):
        self.response.status_code = 401
        self.response.json.return_value = {"rsp_cd": meritz._TOKEN_EXPIRED_CODE}
        with self.assertRaises(meritz.MeritzTokenExpiredError):
            meritz._get("a1", meritz.HOLDINGS_PATH, {})
        self.assertEqual(self.mocks["get"].call_count, 4)
        self.mocks["refresh"].assert_called_once_with("a1", "secret-token")
        self.assertEqual([call.args[0] for call in self.mocks["sleep"].call_args_list], [1.0, 2.0])
        self.assertIn("stage=authentication", self.diagnostics())

    def test_refreshed_token_recovers_after_delayed_get_without_reissuing(self):
        expired = Mock(status_code=401)
        expired.json.return_value = {"rsp_cd": meritz._TOKEN_EXPIRED_CODE}
        self.mocks["get"].side_effect = [expired, expired, self.response]
        self.assertEqual(meritz._get("a1", meritz.HOLDINGS_PATH, {})["rsp_cd"], "5766")
        self.assertEqual(self.mocks["get"].call_count, 3)
        self.mocks["refresh"].assert_called_once_with("a1", "secret-token")
        self.mocks["sleep"].assert_called_once_with(1.0)
        self.assertIn("outcome=recovered", self.diagnostics())
        self.mocks["post"].assert_not_called()

    def test_post_auth_rejection_does_not_enter_get_delay_retry_loop(self):
        self.response.status_code = 401
        self.response.json.return_value = {"rsp_cd": meritz._TOKEN_EXPIRED_CODE}
        self.mocks["post"].side_effect = None
        self.mocks["post"].return_value = self.response
        with self.assertRaises(BrokerApiError):
            meritz._request("a1", "POST", meritz.ORDER_PATH["buy"], success=meritz._ORDER_CODES, body={})
        self.assertEqual(self.mocks["post"].call_count, 2)
        self.mocks["refresh"].assert_called_once()
        self.mocks["sleep"].assert_not_called()

    def test_token_refresh_does_not_reset_network_retry_budget(self):
        token_error = Mock(status_code=401)
        token_error.json.return_value = {"rsp_cd": meritz._TOKEN_EXPIRED_CODE}
        self.mocks["get"].side_effect = [
            requests.ReadTimeout(),
            token_error,
            requests.ReadTimeout(),
            requests.ReadTimeout(),
        ]
        with self.assertRaises(BrokerApiError):
            meritz._get("a1", meritz.HOLDINGS_PATH, {})
        self.assertEqual(self.mocks["get"].call_count, 4)
        self.mocks["refresh"].assert_called_once()
        self.assertEqual(len(self.mocks["sleep"].call_args_list), 2)


class MeritzTokenRefreshTest(TestCase):
    """공유 토큰의 중복 발급·만료 연장과 다른 계좌의 간섭을 막는지 검증한다."""

    def setUp(self):
        self.config = MemoryCollection()
        self.now = time.time()
        self.response = Mock(ok=True, status_code=200)
        self.response.json.return_value = {"access_token": "new-private-token", "expires_in": 43200}
        self.post = Mock(return_value=self.response)
        self.log = Mock()
        patches = [
            patch.object(meritz, "_token_collection", return_value=self.config),
            patch.object(locking, "get_db_connection", return_value={"system_config": self.config}),
            patch.object(meritz, "require_env_keys", return_value=("private-key", "private-secret")),
            patch.object(meritz.requests, "post", self.post),
            patch.object(meritz.requests, "get", side_effect=AssertionError("실제 조회 금지")),
            patch.object(meritz, "logger", self.log),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def put(self, token, expiry, issued):
        self.config.insert_one({"_id": "meritz_token:a1", "token": token, "exp": expiry, "issued_at": issued})

    def jwt(self, expiry):
        claims = json.dumps({"exp": expiry, "iat": self.now - 20, "private": "private-claims"}).encode()
        payload = base64.urlsafe_b64encode(claims).decode().rstrip("=")
        return f"header.{payload}.signature"

    def test_concurrent_workers_issue_one_token(self):
        entered, contended, release = Event(), Event(), Event()
        results, failures = [], []
        insert = self.config.insert_one

        def watched_insert(doc):
            try:
                return insert(doc)
            except DuplicateKeyError:
                contended.set()
                raise

        def slow_issue(*args, **kwargs):
            entered.set()
            if not release.wait(3):
                raise AssertionError("갱신 대기 시간 초과")
            return self.response

        def worker():
            try:
                results.append(meritz._access_token("a1"))
            except Exception as exc:
                failures.append(exc)

        self.post.side_effect = slow_issue
        with patch.object(self.config, "insert_one", side_effect=watched_insert):
            first, second = Thread(target=worker), Thread(target=worker)
            first.start()
            try:
                self.assertTrue(entered.wait(2))
                second.start()
                self.assertTrue(contended.wait(2))
            finally:
                release.set()
                first.join(3)
                if second.ident is not None:
                    second.join(3)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertFalse(failures)
        self.assertEqual(results, ["new-private-token", "new-private-token"])
        self.post.assert_called_once()

    def test_rejected_old_token_reuses_current_token_and_recent_same_token(self):
        self.put("current-private-token", self.now + 1000, self.now)
        self.assertEqual(meritz._issue_token("a1", "old-private-token"), "current-private-token")
        self.assertEqual(meritz._issue_token("a1", "current-private-token"), "current-private-token")
        self.post.assert_not_called()

    def test_another_account_refresh_is_not_blocked(self):
        with locking.broker_token_lock("a1"):
            self.assertEqual(meritz._access_token("a2"), "new-private-token")
        self.post.assert_called_once()

    def test_refresh_contention_defers_without_issuing_or_changing_token(self):
        with locking.broker_token_lock("a1"):
            with patch.object(locking, "monotonic", side_effect=[0, locking._LOCK_WAIT_SECONDS + 1]):
                with self.assertRaises(meritz.MeritzTokenRefreshBusyError):
                    meritz._issue_token("a1", None)
        self.post.assert_not_called()

    def test_jwt_expiry_caps_reported_lifetime_and_logs_only_fingerprints(self):
        expiry = int(self.now + 1800)
        token = self.jwt(expiry)
        self.response.json.return_value["access_token"] = token
        self.assertEqual(meritz._access_token("a1"), token)
        self.assertEqual(self.config.find_one({"_id": "meritz_token:a1"})["exp"], expiry)
        diagnostic = "\n".join(call.args[0] % call.args[1:] for call in self.log.method_calls)
        for secret in (token, "private-claims", "private-key", "private-secret"):
            self.assertNotIn(secret, diagnostic)
        self.assertIn("token_exp=", diagnostic)
        self.assertIn("token_fp=", diagnostic)

    def test_same_token_response_does_not_extend_existing_expiry(self):
        expiry = self.now + 1000
        self.put("same-private-token", expiry, self.now - 60)
        self.response.json.return_value["access_token"] = "same-private-token"
        meritz._issue_token("a1", "same-private-token")
        self.assertEqual(self.config.find_one({"_id": "meritz_token:a1"})["exp"], expiry)
        self.post.assert_called_once()

    def test_returned_expired_jwt_is_not_saved_as_fresh(self):
        self.response.json.return_value["access_token"] = self.jwt(self.now - 1)
        with self.assertRaises(meritz.MeritzTokenExpiredError):
            meritz._access_token("a1")
        self.assertIsNone(self.config.find_one({"_id": "meritz_token:a1"}))

    def test_cached_jwt_actual_expiry_overrides_incorrect_local_lifetime(self):
        self.put(self.jwt(self.now - 1), self.now + 43200, self.now - 60)
        self.assertEqual(meritz._access_token("a1"), "new-private-token")
        self.post.assert_called_once()

    def test_same_short_token_is_used_then_deferred_until_real_expiry(self):
        clock = [self.now]
        expiry = self.now + 50
        token = self.jwt(expiry)
        self.put(token, expiry, self.now - 43150)
        self.response.json.return_value["access_token"] = token
        with patch.object(meritz.time, "time", side_effect=lambda: clock[0]):
            self.assertEqual(meritz._access_token("a1"), token)
            saved = self.config.find_one({"_id": "meritz_token:a1"})
            self.assertEqual(saved["issued_at"], self.now - 43150)
            self.assertEqual(saved["exp"], expiry)
            clock[0] += 20
            self.assertEqual(meritz._access_token("a1"), token)
            self.assertEqual(self.post.call_count, 1)
            clock[0] += 20
            with self.assertRaises(meritz.MeritzTokenRefreshPendingError) as pending:
                meritz._access_token("a1")
            self.assertEqual(pending.exception.retry_at, expiry + 1)
            self.assertEqual(self.post.call_count, 1)
            clock[0] = expiry + 2
            self.response.json.return_value["access_token"] = self.jwt(clock[0] + 43200)
            meritz._access_token("a1")
            self.assertEqual(self.post.call_count, 2)

    def test_pending_refresh_prevents_order_submission_and_reissuance(self):
        token = self.jwt(self.now + 5)
        self.put(token, self.now + 5, self.now - 43195)
        self.config.update_one({"_id": "meritz_token:a1"}, {"$set": {"refresh_not_before": self.now + 6}})
        with (
            patch.object(meritz.time, "time", return_value=self.now),
            patch.object(meritz.time, "sleep") as sleep,
            patch.object(meritz, "_send_request") as send,
            meritz.defer_token_refresh(),
        ):
            with self.assertRaises(meritz.MeritzTokenRefreshPendingError):
                meritz._request("a1", "POST", meritz.ORDER_PATH["buy"], success=meritz._ORDER_CODES, body={})
        sleep.assert_not_called()
        send.assert_not_called()
        self.post.assert_not_called()

        self.config.update_one({"_id": "meritz_token:a1"}, {"$set": {"refresh_not_before": self.now + 20}})
        with (
            patch.object(meritz.time, "time", return_value=self.now),
            patch.object(meritz.time, "sleep") as sleep,
            patch.object(meritz, "_send_request") as send,
        ):
            with self.assertRaises(meritz.MeritzTokenRefreshPendingError):
                meritz._request("a1", "POST", meritz.ORDER_PATH["buy"], success=meritz._ORDER_CODES, body={})
        sleep.assert_not_called()
        send.assert_not_called()
        self.post.assert_not_called()

    def test_request_waits_briefly_at_expiry_boundary_and_succeeds(self):
        clock = [self.now]
        expiry = self.now + 5
        self.put(self.jwt(expiry), expiry, self.now - 43195)
        self.config.update_one({"_id": "meritz_token:a1"}, {"$set": {"refresh_not_before": expiry + 1}})
        order_response = Mock(status_code=200)
        order_response.json.return_value = {"rsp_cd": "0001"}
        sleeps: list[float] = []

        def advance(seconds: float) -> None:
            sleeps.append(seconds)
            clock[0] += seconds
            self.response.json.return_value["access_token"] = self.jwt(clock[0] + 43200)

        with (
            patch.object(meritz.time, "time", side_effect=lambda: clock[0]),
            patch.object(meritz.time, "sleep", side_effect=advance),
            patch.object(meritz, "_mac_address", return_value="AABBCCDDEEFF"),
            patch.object(meritz, "_send_request", return_value=order_response) as send,
        ):
            result = meritz._request("a1", "POST", meritz.ORDER_PATH["buy"], success=meritz._ORDER_CODES, body={})
        self.assertEqual(result["rsp_cd"], "0001")
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 6.1)
        self.post.assert_called_once()
        send.assert_called_once()

    def test_pending_refresh_error_message_includes_remaining_seconds_and_kst_time(self):
        retry_at = self.now + 11.2
        retry_label = datetime.fromtimestamp(retry_at, meritz._KST).strftime("%H:%M:%S")
        with patch.object(meritz.time, "time", return_value=self.now):
            future = meritz.MeritzTokenRefreshPendingError(retry_at)
            expired = meritz.MeritzTokenRefreshPendingError(self.now)
        self.assertEqual(str(future), f"인증 갱신 중 — 약 12초 후({retry_label}) 다시 시도하세요.")
        self.assertEqual(str(expired), "인증 갱신 중 — 잠시 후 다시 시도하세요.")

    def test_other_workers_new_token_is_reused_during_refresh_cooldown(self):
        self.put("new-private-token", self.now + 1000, self.now)
        self.config.update_one({"_id": "meritz_token:a1"}, {"$set": {"refresh_not_before": self.now + 5}})
        self.assertEqual(meritz._issue_token("a1", "old-private-token"), "new-private-token")
        self.post.assert_not_called()

    def test_pending_authentication_is_not_changed_to_round_error(self):
        pending = meritz.MeritzTokenRefreshPendingError(self.now + 10)
        with (
            patch("services.broker_trade_service.require_trade_account"),
            patch.object(trade_service, "refresh_ledgers", side_effect=pending),
        ):
            with self.assertRaises(meritz.MeritzTokenRefreshPendingError):
                trade_service._account_ledgers({"a1": ["ETF"]}, fresh=True)


class OrderNotificationIsolationTest(TestCase):
    def test_account_failure_does_not_change_its_orders_or_stop_next_account(self):
        records = {
            account: [
                {
                    "_id": account,
                    "account_id": account,
                    "country": "kor",
                    "order_no": account,
                    "created_at": orders._now().isoformat(),
                    "status": "pending",
                }
            ]
            for account in ("a1", "a2")
        }
        store = Mock()
        store.distinct.return_value = ["a1", "a2"]
        store.find.side_effect = lambda query: records[query["account_id"]]

        def broker(account, day):
            if account == "a1":
                raise meritz.MeritzTokenExpiredError("token expired")
            return [
                {
                    "order_date": day,
                    "order_no": "a2",
                    "status": "filled",
                    "filled_quantity": 1,
                    "average_fill_price": 100,
                }
            ]

        with (
            patch.object(orders, "_orders", return_value=store),
            patch.object(orders, "list_order_states", side_effect=broker),
            patch.object(orders, "_broker_status", side_effect=lambda record, state: state),
        ):
            failures = orders.refresh_slack_order_accounts()
        self.assertEqual(set(failures), {"a1"})
        store.update_one.assert_called_once()
        self.assertEqual(store.update_one.call_args.args[0], {"_id": "a2"})
        self.assertEqual(store.update_one.call_args.args[1]["$set"]["status"], "filled")

    def test_successful_accounts_keep_result_notifications(self):
        failures = {"a1": meritz.MeritzTokenExpiredError("expired")}
        records = [{"_id": account, "account_id": account} for account in ("a1", "a2")]
        with (
            patch.object(slack, "refresh_slack_order_accounts", return_value=failures),
            patch.object(slack, "finished_slack_orders", return_value=records),
            patch.object(slack, "_target_of", side_effect=lambda record: record),
            patch.object(slack, "serialize_order", side_effect=lambda record: record),
            patch.object(slack, "_finish") as finish,
            patch.object(slack, "mark_slack_notified") as notified,
        ):
            sent, pending = slack.notify_finished_orders()
        self.assertEqual(sent, 1)
        self.assertEqual(set(pending), {"a1"})
        finish.assert_called_once_with(records[1], records[1])
        notified.assert_called_once_with("a2")

    def test_failed_accounts_are_excluded_from_thread_sync(self):
        threads_to_sync = [
            {"thread_ts": account, "messages": [{"request": {"account_id": account}}]} for account in ("a1", "a2")
        ]
        with (
            patch.object(slack, "signal_threads", return_value=threads_to_sync),
            patch.object(slack, "sync_signal_thread", return_value=orders.MESSAGE_DONE) as sync,
        ):
            self.assertEqual(slack.sync_signal_threads({"a1"}), 1)
        sync.assert_called_once_with("a2")

    def test_other_accounts_still_receive_close_warning(self):
        records = [{"_id": account, "account_id": account} for account in ("a1", "a2")]
        order = {
            "id": "a2",
            "env": "live",
            "side": "buy",
            "quantity": 2,
            "filled_quantity": 0,
            "price": 100,
            "country": "kor",
            "pair_id": None,
        }
        with (
            patch.object(slack, "close_warning_slack_orders", return_value=records),
            patch.object(slack, "serialize_order", return_value=order),
            patch.object(slack, "_request_of", return_value={}),
            patch.object(slack, "_target_of", return_value={"thread_ts": "a2"}),
            patch.object(slack, "close_warning_text", return_value="마감"),
            patch.object(slack, "_cancel_blocks", return_value=[]),
            patch.object(slack, "_note", return_value={}),
            patch.object(slack, "_update_message"),
            patch.object(slack, "send_thread_message") as send,
            patch.object(slack, "mark_slack_close_warned") as mark,
        ):
            self.assertEqual(slack.notify_close_approaching({"a1"}), 1)
        send.assert_called_once()
        self.assertEqual(send.call_args.kwargs["thread_ts"], "a2")
        mark.assert_called_once_with("a2")

    def test_batch_continues_warning_and_sync_and_reports_non_token_errors(self):
        for failure, exit_code in ((meritz.MeritzTokenExpiredError("expired"), 0), (BrokerApiError("other"), 1)):
            with (
                self.subTest(failure=type(failure).__name__),
                patch.object(order_job, "load_env_if_present"),
                patch.object(order_job, "notify_finished_orders", return_value=(1, {"a1": failure})),
                patch.object(order_job, "follow_auto_orders", return_value=0) as follow,
                patch.object(order_job, "notify_close_approaching", return_value=2) as warning,
                patch.object(order_job, "sync_signal_threads", return_value=3) as sync,
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(order_job.main(), exit_code)
                follow.assert_called_once_with({"a1"})
                warning.assert_called_once_with({"a1"})
                sync.assert_called_once_with({"a1"})


if __name__ == "__main__":
    main()


class TradeHistoryRoundPlacementTest(TestCase):
    """이력의 매수·매도 연결과 원장 회차가 같은 행을 가리키는지 검증한다."""

    def attach(self, trades, initial=()):
        recorded = []
        lots = ledger._replay(list(initial), trades, recorded)
        snapshot = ledger.Ledger(
            quantity=sum(lot.shares for lot in lots),
            lots=tuple(lots),
            trades=tuple(recorded),
            manual_orders=(),
            computed_at="2026-11-25T00:25:00+09:00",
            country="us",
            market_date="2026-11-24",
            average_price=0,
        )
        regular = list(lots)
        positions = trade_service.ladder.ladder_positions([lot.price for lot in regular], 10)
        rows = [
            {"round": number, "position": position, "held": True, "fill_price": lot.price}
            for number, (position, lot) in enumerate(zip(positions, regular, strict=True), start=1)
        ]
        rows.extend(
            {"round": number, "position": (positions[-1] if positions else 0) + number - len(regular), "held": False}
            for number in range(len(regular) + 1, 11)
        )
        view = {
            "ticker": "SOXL",
            "rounds": rows,
            "config": {"trigger_pct": 10},
            "instrument_kind": "etf",
            "country": "us",
            "index": {"close": 32},
        }
        with patch.object(trade_service, "_history_calendar", return_value=([], {})):
            trade_service._attach_trade_history(view, snapshot, {}, [])
        return view, snapshot

    @staticmethod
    def buy(price, shares=5, day="2026-11-24"):
        return ledger.Trade(day, True, shares, price, ledger.SOURCE_AUTO, None)

    @staticmethod
    def sell(price, shares, day="2026-11-24"):
        return ledger.Trade(day, False, shares, price, ledger.SOURCE_AUTO, None)

    @staticmethod
    def positions_for(view, side, pair):
        return [
            position
            for position, days in view["trades_by_position"].items()
            for badges in days.values()
            for badge in badges
            if badge["side"] == side and pair in badge["pairs"]
        ]

    def test_soxl_buy_15_and_16_stay_on_round_7_and_8(self):
        past = [
            event for _ in range(8) for event in (self.buy(100, day="2026-11-02"), self.sell(110, 5, day="2026-11-02"))
        ]
        trades = past + [self.buy(price) for price in (68.62, 63.89, 55.97, 53.72, 46.59, 44.32, 39.535, 35.33)]
        view, snapshot = self.attach(trades)
        self.assertEqual(self.positions_for(view, "buy", 15), [7])
        self.assertEqual(self.positions_for(view, "buy", 16), [8])
        self.assertEqual(snapshot.quantity, 40)
        self.assertAlmostEqual(view["history_summary"]["realized"], 400)

    def test_partial_multi_round_sell_and_rebuy_follow_their_buy_rounds(self):
        trades = [self.buy(price) for price in (100, 95, 90)]
        trades += [self.sell(105, 6), self.buy(89)]
        view, snapshot = self.attach(trades)
        self.assertEqual(self.positions_for(view, "buy", 2), [2])
        self.assertEqual(self.positions_for(view, "buy", 3), [3])
        self.assertEqual(self.positions_for(view, "sell", 2), [2])
        self.assertEqual(self.positions_for(view, "sell", 3), [3])
        self.assertEqual(self.positions_for(view, "buy", 4), [3])
        self.assertEqual(snapshot.quantity, 14)
        self.assertAlmostEqual(view["history_summary"]["realized"], 85)

    def test_round_with_price_gap_uses_its_display_position(self):
        view, _ = self.attach([self.buy(price) for price in (100, 89, 60)])
        position = next(row["position"] for row in view["rounds"] if row["round"] == 3)
        self.assertEqual(position, 6)
        self.assertEqual(self.positions_for(view, "buy", 3), [position])

    def test_current_holdings_link_even_when_cycle_starts_before_history(self):
        initial = [ledger.Lot(5, price, "2026-09-01", ledger.SOURCE_HTS) for price in (100, 96)]
        view, _ = self.attach([self.buy(90)], initial)
        self.assertEqual(self.positions_for(view, "buy", 1), [3])

    def test_old_cycle_and_price_sorted_trades_keep_price_positions(self):
        trades = [self.buy(200), self.buy(180), self.sell(190, 10), self.buy(100), self.buy(90), self.buy(105)]
        view, snapshot = self.attach(trades)
        self.assertEqual([lot.price for lot in snapshot.lots], [105, 100, 90])
        self.assertEqual(self.positions_for(view, "buy", 2), [trade_service.ladder.ladder_position(180, 105, 10)])
        self.assertEqual(self.positions_for(view, "buy", 5), [1])
        self.assertEqual(
            self.positions_for(view, "buy", 3), [next(r["position"] for r in view["rounds"] if r["round"] == 2)]
        )
        self.assertEqual(
            self.positions_for(view, "buy", 4), [next(r["position"] for r in view["rounds"] if r["round"] == 3)]
        )

    def test_paired_orders_use_us_order_date_after_korean_midnight(self):
        trades = [self.sell(100, 5), self.buy(99)]
        records = [
            {
                "country": "us",
                "created_at": "2026-11-25T00:05:00+09:00",
                "order_no": str(index + 1),
                "side": "buy" if trade.buy else "sell",
                "filled_quantity": 5,
                "average_fill_price": trade.price,
                "pair_id": "pair",
                "round": 7,
            }
            for index, trade in enumerate(trades)
        ]
        self.assertEqual(trade_service._paired_trade_rounds(trades, records), {0: 7, 1: 7})


class TokenRefreshBatchRecoveryTest(TestCase):
    """토큰 경계 대기를 계좌별로 처리하고 재시도 소진 시에만 장애로 확정한다."""

    def run_sync(self, due_times, recover):
        from utils import broker_balance_sync as sync

        clock, calls, attempted = [1000.0], [], set()
        accounts = [{"account_id": key, "broker_api": {"provider": "MERITZ"}} for key in due_times]

        def attempt(account_id):
            self.assertTrue(meritz._defer_token_refresh.get())
            calls.append((account_id, clock[0]))
            if account_id not in attempted or not recover:
                attempted.add(account_id)
                raise meritz.MeritzTokenRefreshPendingError(max(clock[0] + 1, due_times[account_id]))
            return {"account_id": account_id, "ok": True}

        def sleep(seconds):
            self.assertLessEqual(seconds, 30)
            clock[0] += seconds

        with (
            patch("utils.account_settings_store.load_live_account_docs", return_value=accounts),
            patch.object(sync, "_sync_account", side_effect=attempt),
            patch.object(sync, "_load_failing", return_value=False),
            patch.object(sync, "_save_failing") as save,
            patch.object(sync, "_notify", return_value=True) as notify_slack,
            patch.object(sync, "epoch_time", side_effect=lambda: clock[0]),
            patch.object(sync, "sleep", side_effect=sleep),
            patch.object(sync, "batch_resume_at", return_value=None),
        ):
            result = sync.sync_all()
        return result, calls, notify_slack, save

    def test_accounts_retry_independently_and_send_one_recovery_summary(self):
        result, calls, notices, save = self.run_sync({"a1": 1050, "a2": 1003}, recover=True)
        self.assertTrue(all(account["ok"] for account in result["accounts"]))
        self.assertEqual(calls, [("a1", 1000), ("a2", 1000), ("a2", 1003), ("a1", 1050)])
        notices.assert_called_once()
        save.assert_not_called()

    def test_persistent_authentication_failure_has_a_bounded_retry_budget(self):
        result, calls, notices, save = self.run_sync({"a1": 1001}, recover=False)
        self.assertFalse(result["accounts"][0]["ok"])
        self.assertEqual(len(calls), 4)
        notices.assert_called_once()
        save.assert_called_once()


class PoolTickersCountryFilterTest(TestCase):
    """사고팔기 종목 선택 시 국가별 개별주 시장 필터가 올바르게 적용되는지 검증한다."""

    def test_us_stock_pool_includes_us_stocks_and_excludes_etf_or_unknown(self):
        rows = [
            {"ticker": "AAPL", "name": "Apple Inc.", "is_etf": False, "market": "NSQ"},
            {"ticker": "BRK-B", "name": "Berkshire", "is_etf": False, "market": ""},
            {"ticker": "SPY", "name": "SPDR S&P 500", "is_etf": True, "market": "NYS"},
            {"ticker": "QQQ", "name": "Invesco QQQ", "is_etf": None, "market": "NSQ"},
        ]
        with patch("utils.stock_list_io.get_etfs", return_value=rows):
            self.assertEqual(
                trade_service._pool_tickers("us_stock", "stock", "us"),
                {"AAPL": "Apple Inc.", "BRK-B": "Berkshire"},
            )

    def test_kor_stock_pool_allows_only_kospi_and_kosdaq(self):
        rows = [
            {"ticker": "005930", "name": "삼성전자", "is_etf": False, "market": "KOSPI"},
            {"ticker": "247540", "name": "에코프로비엠", "is_etf": False, "market": "KOSDAQ"},
            {"ticker": "999999", "name": "코넥스종목", "is_etf": False, "market": "KONEX"},
            {"ticker": "069500", "name": "KODEX 200", "is_etf": True, "market": "KOSPI"},
        ]
        with patch("utils.stock_list_io.get_etfs", return_value=rows):
            self.assertEqual(
                trade_service._pool_tickers("kor_stock", "stock", "kor"),
                {"005930": "삼성전자", "247540": "에코프로비엠"},
            )


class HistoryCalendarTest(TestCase):
    """요약 30일 거래일 목록과 상세 이전 체결일 등락률 계산을 검증한다."""

    @staticmethod
    def _closes_series():
        import pandas as pd

        dates = pd.to_datetime(["2026-10-15", "2026-10-16", "2026-11-01", "2026-11-02", "2026-11-03"])
        return pd.Series([100.0, 102.0, 110.0, 115.5, 113.19], index=dates)

    def test_summary_days_includes_untraded_days_and_today_and_excludes_old_trades(self):
        view = {
            "pool": "kor_etf",
            "ticker": "229200",
            "label": "KODEX 코스닥150",
            "country": "kor",
            "index": {"change_pct": 1.25},
        }
        as_of = date(2026, 12, 1)
        trade_days = {"2026-10-16", "2026-11-03"}
        with (
            patch.object(trade_service, "_cached_closes", return_value=self._closes_series()),
            patch("utils.market_session.market_today", return_value=as_of),
            patch("utils.market_session.trading_day_today", return_value=as_of),
        ):
            summary_days, pcts = trade_service._history_calendar(view, as_of, trade_days)

        # 2026-11-01(window_start) ~ 2026-12-01 안의 확정 종가 거래일(미체결 11-02 포함) + 오늘(12-01)
        self.assertEqual(summary_days, ["2026-11-01", "2026-11-02", "2026-11-03", "2026-12-01"])
        # 30일 이전 체결일(2026-10-16)은 요약 열에서 빠지지만 상세 등락률에는 포함된다.
        self.assertNotIn("2026-10-16", summary_days)
        self.assertEqual(pcts["2026-10-16"], 2.0)
        self.assertEqual(pcts["2026-11-02"], 5.0)
        self.assertEqual(pcts["2026-12-01"], 1.25)

    def test_summary_days_start_at_first_trade_within_window(self):
        view = {
            "pool": "kor_etf",
            "ticker": "229200",
            "label": "KODEX 코스닥150",
            "country": "kor",
            "index": {"change_pct": 1.25},
        }
        as_of = date(2026, 12, 1)
        with (
            patch.object(trade_service, "_cached_closes", return_value=self._closes_series()),
            patch("utils.market_session.market_today", return_value=as_of),
            patch("utils.market_session.trading_day_today", return_value=as_of),
        ):
            summary_days, _ = trade_service._history_calendar(view, as_of, {"2026-11-02"})

        # 첫 체결일(11-02)이 30일 안이면 그날부터 — 그 전 거래일(11-01)은 빠진다.
        self.assertEqual(summary_days, ["2026-11-02", "2026-11-03", "2026-12-01"])

    def test_empty_holdings_still_populates_summary_days(self):
        snapshot = ledger.Ledger(
            quantity=0,
            lots=(),
            trades=(),
            manual_orders=(),
            computed_at="2026-12-01T10:00:00+09:00",
            country="kor",
            market_date="2026-12-01",
            average_price=0.0,
        )
        view = {
            "pool": "kor_etf",
            "ticker": "229200",
            "label": "KODEX 코스닥150",
            "country": "kor",
            "instrument_kind": "etf",
            "config": {"trigger_pct": 4},
            "rounds": [{"round": 1, "position": 1, "held": False}],
            "index": {"close": 12000, "change_pct": -0.5},
        }
        as_of = date(2026, 12, 1)
        with (
            patch.object(trade_service, "_cached_closes", return_value=self._closes_series()),
            patch("utils.market_session.market_today", return_value=as_of),
            patch("utils.market_session.trading_day_today", return_value=as_of),
        ):
            trade_service._attach_trade_history(view, snapshot, {}, [])

        self.assertEqual(view["summary_days"], ["2026-11-01", "2026-11-02", "2026-11-03", "2026-12-01"])
        self.assertEqual(view["trade_day_change_pcts"]["2026-12-01"], -0.5)
        self.assertEqual(view["trade_day_change_pcts"]["2026-11-02"], 5.0)
