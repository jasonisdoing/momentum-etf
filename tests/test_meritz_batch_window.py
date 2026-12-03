"""메리츠 배치 점검 시간과 큐 차단을 검증한다."""

from datetime import datetime
from unittest import TestCase
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from fastapi import HTTPException

from fastapi_app.routes.system import SystemActionRequest, post_system_action
from infra.server_scheduler import CRONTAB_FILE, _build_trigger, _parse_crontab
from utils import batch_queue, broker_balance_sync
from utils.batch_windows import MERITZ_BALANCE_JOB, batch_resume_at
from utils.system_service import SCHEDULE_ROWS

KST = ZoneInfo("Asia/Seoul")


class MeritzBatchWindowTest(TestCase):
    def test_window_crosses_midnight(self):
        for day, hour, minute, resume_day in ((3, 23, 50, 4), (4, 0, 14, 4)):
            with self.subTest(day=day, hour=hour, minute=minute):
                now = datetime(2026, 12, day, hour, minute, tzinfo=KST)
                self.assertEqual(
                    batch_resume_at(MERITZ_BALANCE_JOB, now), datetime(2026, 12, resume_day, 0, 15, tzinfo=KST)
                )
                self.assertIsNone(batch_resume_at("data_aggregate", now))
        self.assertIsNone(batch_resume_at(MERITZ_BALANCE_JOB, datetime(2026, 12, 3, 23, 49, tzinfo=KST)))
        self.assertIsNone(batch_resume_at(MERITZ_BALANCE_JOB, datetime(2026, 12, 4, 0, 15, tzinfo=KST)))

    def test_manual_and_scheduled_requests_do_not_enter_queue(self):
        now = datetime(2026, 12, 4, 0, 8, tzinfo=KST)
        with (
            patch.object(batch_queue, "_now_utc", return_value=now),
            patch.object(batch_queue, "get_db_connection") as db,
        ):
            result = batch_queue.enqueue(MERITZ_BALANCE_JOB, "scripts/broker_balance_sync.py", triggered_by="schedule")
            self.assertFalse(result["enqueued"])
            with self.assertRaises(HTTPException) as raised:
                post_system_action(SystemActionRequest(action=MERITZ_BALANCE_JOB), None)
            self.assertEqual(raised.exception.status_code, 409)
            self.assertIn("00:15", raised.exception.detail)
            db.assert_not_called()

    def test_pending_meritz_does_not_block_other_jobs(self):
        now = datetime(2026, 12, 4, 0, 8, tzinfo=KST)
        meritz = {"_id": 1, "job_name": MERITZ_BALANCE_JOB}
        other = {"_id": 2, "job_name": "data_aggregate"}
        coll = Mock()
        coll.find_one.side_effect = [meritz, other]
        coll.find_one_and_update.return_value = other
        with (
            patch.object(batch_queue, "_now_utc", return_value=now),
            patch.object(batch_queue, "get_db_connection", return_value={batch_queue.BATCH_QUEUE_COLLECTION: coll}),
        ):
            self.assertEqual(batch_queue.claim_next_pending(), other)
        self.assertEqual(coll.find_one.call_args.args[0]["_id"], {"$nin": [1]})
        self.assertEqual(coll.find_one_and_update.call_args.args[0]["_id"], 2)

    def test_cron_and_screen_show_same_allowed_slots(self):
        jobs = [_build_trigger(cron) for cron, job, _, _ in _parse_crontab(CRONTAB_FILE) if job == MERITZ_BALANCE_JOB]
        schedule = next(row["schedule"] for row in SCHEDULE_ROWS if row["key"] == MERITZ_BALANCE_JOB)
        start = datetime(2026, 12, 4, tzinfo=KST)
        end = datetime(2026, 12, 5, tzinfo=KST)
        scheduled = set()
        for trigger in jobs:
            current = trigger.get_next_fire_time(None, start)
            while current is not None and current < end:
                scheduled.add((current.hour, current.minute))
                current = trigger.get_next_fire_time(current, current)
        self.assertEqual(scheduled, {(slot["hour"], slot["minute"]) for slot in schedule["slots"]})
        self.assertEqual(min(scheduled), (0, 18))
        self.assertEqual(max(scheduled), (23, 48))

    def test_sync_limits_accounts_to_meritz(self):
        accounts = [
            {"account_id": "meritz", "broker_api": {"provider": "MERITZ"}},
            {"account_id": "namu", "broker_api": {"provider": "NAMU"}},
        ]
        with (
            patch("utils.account_settings_store.load_live_account_docs", return_value=accounts),
            patch.object(broker_balance_sync, "batch_resume_at", return_value=None),
            patch.object(broker_balance_sync, "_load_failing", return_value=False),
            patch.object(
                broker_balance_sync, "_sync_account", return_value={"account_id": "meritz", "ok": True}
            ) as sync,
        ):
            self.assertEqual(len(broker_balance_sync.sync_all()["accounts"]), 1)
            sync.assert_called_once_with("meritz")
