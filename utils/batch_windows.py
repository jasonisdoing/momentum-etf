"""스케줄러, 수동 실행, 화면이 공유하는 배치 실행 제한 시간."""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

MERITZ_BALANCE_JOB = "broker_balance_sync"
_KST = ZoneInfo("Asia/Seoul")
_MERITZ_BALANCE_OPEN = time(0, 15)
_MERITZ_BALANCE_CLOSE = time(23, 50)


def is_meritz_balance_time(at: time) -> bool:
    return _MERITZ_BALANCE_OPEN <= at < _MERITZ_BALANCE_CLOSE


def batch_resume_at(job_name: str, now: datetime) -> datetime | None:
    if job_name.split(":", 1)[0] != MERITZ_BALANCE_JOB:
        return None
    local = now.astimezone(_KST)
    if is_meritz_balance_time(local.time()):
        return None
    day = local.date() + timedelta(days=int(local.time() >= _MERITZ_BALANCE_CLOSE))
    return datetime.combine(day, _MERITZ_BALANCE_OPEN, tzinfo=_KST)


def batch_pause_message(resume_at: datetime) -> str:
    return f"메리츠 서비스 점검 시간 · {resume_at:%H:%M} KST부터 실행 가능"
