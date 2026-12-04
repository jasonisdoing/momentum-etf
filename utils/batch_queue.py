"""배치 작업 큐 (MongoDB `batch_queue`).

설계 결정:
    - **레인(lane)별 FIFO 직렬 처리** — 레인당 running 1건, 레인끼리는 병렬(2026-09).
      예전에는 전역 1건 직렬이라 무거운 가격 캐시 갱신 동안 가벼운 알림 잡까지
      기다렸다. 순서 의존(가격 캐시 → 지표)과 외부 소스 예절은 같은 레인 안의
      직렬로 지키고, 겹치지 않는 부류는 나란히 돈다. 레인 한도는 서버·로컬 합산
      **전역** 기준이다 — 머신별로 나누면 캐시 갱신과 지표 계산이 서버·로컬에서
      겹쳐 옛 가격으로 지표를 만들 수 있다.
    - 워커는 서버 scheduler 컨테이너 + 로컬(`python run_local_dev.py`) 다중 인스턴스
      가능. MongoDB find_one_and_update 로 동시 claim 안전.
    - 중복 enqueue 무시 (같은 job_name 이 pending/running 이면 추가 안 함)
    - 대기·실행 중 항목은 24시간 TTL — 워커가 꺼져 있는 동안 무한 누적되는 것 방지.
      **끝난 항목은 30일 보관**(`RUN_HISTORY_DAYS`) — 화면의 예상·대기시간 평균(최근 30일)의 이력이다.
    - heartbeat: 워커가 30초마다 last_heartbeat 갱신
    - 워커 시작 시 stale running (heartbeat 5분 이상 끊김) → failed 자동 마킹

상태 흐름:
    pending → running → done
                ↓
              failed (워커 중단 / 스크립트 실패 / TTL)
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pymongo.errors import DuplicateKeyError

from utils.batch_windows import batch_pause_message, batch_resume_at
from utils.db_manager import get_db_connection
from utils.logger import get_app_logger

logger = get_app_logger()

BATCH_QUEUE_COLLECTION = "batch_queue"

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"

_TTL_HOURS = 24
# 끝난(done/failed) 항목의 보관 기간. 평균을 내는 이력이라 하루 한 번 이하로 도는 잡도 표본이 쌓이게 길게 둔다.
RUN_HISTORY_DAYS = 30
_HEARTBEAT_STALE_MINUTES = 5

# 무거운 계산이라 서버(약한 VM)에서 돌리면 안 되고, 로컬 워커(APP_TYPE=Local)만 픽하게 하는 잡들.
# (서버 워커는 이 잡들을 claim 하지 않는다 → 로컬이 꺼져 있으면 pending 으로 대기)
# db_backup: 백업 폴더가 로컬 디스크라 서버 워커가 잡으면 안 된다.
LOCAL_ONLY_JOBS: set[str] = {"db_backup"}

# 잡 → 레인. 레인당 running 1건(서버·로컬 합산), 레인끼리는 병렬.
#   data  — 시세·수집 헤비(KRX·네이버·야후 외부 조회 + 가격 캐시·지표 쓰기). 가격 캐시 →
#           지표처럼 순서 의존이 있고, 같은 소스를 동시에 치면 차단(연결 리셋)당한다.
#   light — 알림·판정·동기화 경량(DB 계산 + 슬랙·증권사 API). data 소스와 겹치지 않아
#           가격 캐시 갱신을 기다릴 이유가 없다(합성 알림이 늦던 원인).
#   local — 로컬 전용(백업, 로컬 디스크).
# 매핑에 없는 새 잡은 가장 보수적인 data(직렬)로 흐른다 — 병렬이 안전한지 확인한 뒤 등록한다.
LANE_LIGHT_JOBS: set[str] = {
    # 일별·주별·월별 집계(실행 9초, 10분마다) — 시세를 수집하지 않고 실시간 시세와 이미 있는 가격 캐시를
    # 읽기만 한다. data 레인에 있으면 가격 캐시 갱신(매시 약 8분) 뒤에서 최대 22분까지 기다렸다.
    # 캐시 문서는 종목 단위로 통째로 바뀌므로 갱신 도중에 읽어도 반쯤 쓴 값은 없다.
    "data_aggregate",
    "broker_balance_sync",
    "strategy_mix_notify_kor",
    "strategy_mix_notify_us",
    "asset_summary",
    "live_24h_slack",
    "leverage_ma_cross",
    "holdings_alarm",
    # 보유 수량·현재가 읽기 + 알림 판정(실행 3초)만 한다 — 시세 수집을 기다릴 이유가 없다.
    "strategy_trade_notify",
    # 슬랙 주문 기록 조회 + 증권사 체결 조회·슬랙 몇 건 — 시세 수집과 겹치지 않는다.
    "slack_mock_order_notify",
    # 지수 일봉 계산 + 슬랙 1건 — 시세 수집(가격 캐시 쓰기)과 겹치지 않는다.
    "market_trend_notify",
}
LANE_LOCAL_JOBS: set[str] = set(LOCAL_ONLY_JOBS)


def lane_of(job_name: str) -> str:
    """잡의 레인 — job_name 은 "잡:접미사" 형태일 수 있어 앞부분으로 판정한다."""
    base = str(job_name or "").split(":")[0]
    if base in LANE_LOCAL_JOBS:
        return "local"
    if base in LANE_LIGHT_JOBS:
        return "light"
    return "data"


# 레인당 running 1건으로 묶는 부분 유니크 인덱스 이름.
_SINGLE_RUNNING_INDEX = "only_one_running_per_lane"
# 전역 1건 시절의 옛 인덱스 — 남아 있으면 레인 병렬을 막으므로 지운다.
_LEGACY_SINGLE_RUNNING_INDEX = "only_one_running"


def _now_utc() -> datetime:
    """MongoDB 큐에서 사용하는 시간대 표기 없는 UTC 시각을 반환한다."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _ensure_single_running_index(coll: Any) -> None:
    """레인당 running 1건 제한 인덱스를 만든다. 같은 레인이 이미 2건 running 이면 만들 수 없다.

    워커가 병렬로 돌던 시점에 걸쳐 있으면 생성이 실패한다 — 그때는 stale 정리 뒤
    다음 워커 시작에서 다시 시도한다(실패해도 워커는 계속 떠야 하므로 예외를 삼킨다).
    """
    try:
        # 전역 1건 시절의 옛 인덱스가 남아 있으면 레인 병렬을 막는다 — 먼저 지운다.
        if _LEGACY_SINGLE_RUNNING_INDEX in coll.index_information():
            coll.drop_index(_LEGACY_SINGLE_RUNNING_INDEX)
    except Exception as exc:
        logger.warning("[배치큐] 옛 직렬화 인덱스 제거 실패: %s", exc)
    try:
        coll.create_index(
            [("status", 1), ("lane", 1)],
            unique=True,
            partialFilterExpression={"status": STATUS_RUNNING},
            name=_SINGLE_RUNNING_INDEX,
        )
    except Exception as exc:
        logger.warning("[배치큐] 레인 직렬화 인덱스 생성 실패 — 병렬 실행이 남을 수 있음: %s", exc)


def ensure_indexes() -> None:
    """배치 큐에 필요한 인덱스를 보장한다."""
    db = get_db_connection()
    if db is None:
        return
    coll = db[BATCH_QUEUE_COLLECTION]
    # FIFO 조회용
    coll.create_index([("status", 1), ("triggered_at", 1)])
    # 중복 enqueue 체크용
    coll.create_index([("job_name", 1), ("status", 1)])
    # 레인별 직렬화 — running 을 (status, lane) 부분 유니크로 레인당 1건으로 제한한다.
    # standalone MongoDB 라 트랜잭션을 못 쓰므로, 부분 유니크 인덱스로 DB 가 직접 막게
    # 한다. 같은 레인을 노린 두 번째 워커의 claim 은 DuplicateKeyError 로 튕긴다.
    _ensure_single_running_index(coll)
    # TTL — expires_at 이 지나면 자동 삭제 (모든 상태에 적용)
    try:
        coll.create_index("expires_at", expireAfterSeconds=0)
    except Exception:
        pass  # 이미 있을 수 있음


def enqueue(
    job_name: str,
    script_path: str,
    triggered_by: str = "manual",
    arguments: list[str] | None = None,
) -> dict[str, Any]:
    """배치 작업을 큐에 추가한다.

    같은 job_name 이 pending/running 이면 추가하지 않고 기존 항목 반환.
    triggered_by: "manual" (사용자 클릭) 또는 "schedule" (스케줄러).
    """
    now = _now_utc()
    resume = batch_resume_at(job_name, now.replace(tzinfo=timezone.utc))
    if resume is not None:
        return {"enqueued": False, "reason": batch_pause_message(resume), "blocked_until": resume}
    db = get_db_connection()
    if db is None:
        raise RuntimeError("DB 연결 실패 — 큐 enqueue 불가")
    coll = db[BATCH_QUEUE_COLLECTION]

    existing = coll.find_one({"job_name": job_name, "status": {"$in": [STATUS_PENDING, STATUS_RUNNING]}})
    if existing:
        return {"enqueued": False, "reason": f"이미 큐에 있음 (status={existing.get('status')})", "item": existing}

    doc = {
        "job_name": job_name,
        "script_path": script_path,
        "triggered_by": triggered_by,
        "triggered_at": now,
        "status": STATUS_PENDING,
        "local_only": job_name.split(":")[0] in LOCAL_ONLY_JOBS,
        "lane": lane_of(job_name),
        "arguments": arguments,
        "started_at": None,
        "ended_at": None,
        "last_heartbeat": None,
        "exit_code": None,
        "error": None,
        "expires_at": now + timedelta(hours=_TTL_HOURS),
    }
    result = coll.insert_one(doc)
    doc["_id"] = result.inserted_id
    return {"enqueued": True, "item": doc}


def claim_next_pending() -> dict[str, Any] | None:
    """레인이 비어 있는 가장 오래된 pending 1건을 원자적으로 running 으로 변경하고 반환.

    레인 안에서는 FIFO 다 — 어떤 레인이 이미 running 이면 그 레인의 pending 은
    건너뛰지 않고(순서 유지) 레인째 제외한 뒤, 다른 레인의 가장 오래된 잡을 본다.
    동시 워커 안전 (find_one_and_update + (status, lane) 부분 유니크 인덱스).
    워커를 실행 중인 인스턴스의 APP_TYPE 도 함께 기록해 시스템 UI 에서
    "어느 인스턴스가 처리 중인지" 식별 가능하게 한다 (락이 만료된 장시간 작업도 인식).
    """
    db = get_db_connection()
    if db is None:
        return None
    coll = db[BATCH_QUEUE_COLLECTION]
    worker_app_type = (os.environ.get("APP_TYPE") or "").strip() or "Server"
    from config import LOCAL_QUEUE_WORKER_ENABLED

    # 로컬 워커가 아니면 local_only 잡(db_backup)은 픽하지 않는다.
    # 로컬 워커라도 LOCAL_QUEUE_WORKER_ENABLED=False 면 local_only 잡만 픽한다.
    claim_filter: dict[str, Any] = {"status": STATUS_PENDING}
    if worker_app_type != "Local":
        claim_filter["local_only"] = {"$ne": True}
    elif not LOCAL_QUEUE_WORKER_ENABLED:
        claim_filter["local_only"] = True

    busy_lanes: set[str] = set()
    skipped_ids: list[Any] = []  # 시간 제한이 있거나 레인 조건으로 제외할 수 없는 옛 문서를 건너뛴다.
    while True:
        candidate_filter = dict(claim_filter)
        if busy_lanes:
            candidate_filter["lane"] = {"$nin": sorted(busy_lanes)}
        if skipped_ids:
            candidate_filter["_id"] = {"$nin": skipped_ids}
        candidate = coll.find_one(candidate_filter, sort=[("triggered_at", 1)])
        if not candidate:
            return None
        now = _now_utc()
        if batch_resume_at(candidate["job_name"], now.replace(tzinfo=timezone.utc)) is not None:
            skipped_ids.append(candidate["_id"])
            continue
        # 배포 전에 쌓인 옛 문서는 lane 이 없다 — claim 시점에 채워야 인덱스가 레인으로 센다.
        lane = str(candidate.get("lane") or lane_of(str(candidate.get("job_name") or "")))
        try:
            claimed = coll.find_one_and_update(
                {"_id": candidate["_id"], "status": STATUS_PENDING},
                {
                    "$set": {
                        "status": STATUS_RUNNING,
                        "lane": lane,
                        "started_at": now,
                        "last_heartbeat": now,
                        "app_type": worker_app_type,
                    }
                },
                return_document=True,  # type: ignore[arg-type]
            )
        except DuplicateKeyError:
            # 그 레인은 이미 1건이 돌고 있다 — 레인째 제외하고 다른 레인의 잡을 찾는다.
            busy_lanes.add(lane)
            skipped_ids.append(candidate["_id"])
            continue
        if claimed is not None:
            return claimed
        # 그 사이 다른 워커가 이 문서를 집어갔다 — 같은 조건으로 다음 후보를 본다.


def requeue_interrupted(item_id: Any) -> None:
    """워커 종료(배포·재시작)로 중단한 항목을 실행 전 상태(pending)로 되돌린다.

    `triggered_at` 을 그대로 둬 그 레인의 FIFO 맨 앞에 서므로, 새 워커가 가장 먼저 다시 실행한다.
    """
    db = get_db_connection()
    if db is None:
        raise RuntimeError("DB 연결에 실패해 중단한 배치를 대기열로 되돌리지 못했습니다.")
    now = _now_utc()
    db[BATCH_QUEUE_COLLECTION].update_one(
        {"_id": item_id, "status": STATUS_RUNNING},
        {
            "$set": {"status": STATUS_PENDING, "started_at": None, "last_heartbeat": None, "interrupted_at": now},
            "$unset": {"app_type": ""},
        },
    )


def record_run_event(item_id: Any, event: str, **details: Any) -> None:
    """실행 진단을 큐에 남긴다. 진단 저장 실패로 주문·배치의 실행 결과를 바꾸지 않는다."""
    logger.info("[배치진단] item=%s event=%s details=%s", item_id, event, details)
    if item_id is None:
        return
    try:
        from bson import ObjectId

        if isinstance(item_id, str):
            item_id = ObjectId(item_id)
        db = get_db_connection()
        if db is None:
            raise RuntimeError("DB 연결 실패")
        at = _now_utc()
        values = {"last_event": event, "last_event_at": at, **details}
        updates = (
            {"diagnostics": values}
            if event == "worker_started"
            else {f"diagnostics.{key}": value for key, value in values.items()}
        )
        result = db[BATCH_QUEUE_COLLECTION].update_one(
            {"_id": item_id},
            {
                "$set": updates,
                "$push": {"diagnostic_events": {"$each": [{"event": event, "at": at, **details}], "$slice": -30}},
            },
        )
        if result.matched_count != 1:
            raise RuntimeError("배치 큐 항목이 없습니다")
    except Exception as exc:
        logger.warning("[배치진단] 저장 실패 item=%s event=%s error=%s", item_id, event, exc)


def update_heartbeat(item_id: Any) -> None:
    """실행 중 워커가 주기적으로 호출. 연결 실패는 호출자가 진단 로그에 남긴다."""
    db = get_db_connection()
    if db is None:
        raise RuntimeError("heartbeat 갱신 실패 — DB 연결 없음")
    db[BATCH_QUEUE_COLLECTION].update_one(
        {"_id": item_id, "status": STATUS_RUNNING},
        {"$set": {"last_heartbeat": _now_utc()}},
    )


def mark_done(item_id: Any, exit_code: int) -> None:
    db = get_db_connection()
    if db is None:
        return
    now = _now_utc()
    db[BATCH_QUEUE_COLLECTION].update_one(
        {"_id": item_id},
        {
            "$set": {
                "status": STATUS_DONE if exit_code == 0 else STATUS_FAILED,
                "ended_at": now,
                "exit_code": int(exit_code),
                # 끝난 항목은 실행 이력으로 오래 보관한다.
                "expires_at": now + timedelta(days=RUN_HISTORY_DAYS),
            }
        },
    )


def mark_failed(item_id: Any, error: str) -> None:
    db = get_db_connection()
    if db is None:
        return
    now = _now_utc()
    db[BATCH_QUEUE_COLLECTION].update_one(
        {"_id": item_id},
        {
            "$set": {
                "status": STATUS_FAILED,
                "ended_at": now,
                "error": str(error)[:500],
                "expires_at": now + timedelta(days=RUN_HISTORY_DAYS),
            }
        },
    )


MAX_ERROR_LOG_CHARS = 64_000
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def save_error_log(item_id: Any, log_text: str, *, slack_url: str | None = None) -> None:
    """실패·중단된 배치의 로그 본문과 슬랙 파일 URL 을 `batch_queue` 문서에 저장한다."""
    if not item_id or (not log_text and not slack_url):
        return
    db = get_db_connection()
    if db is None:
        return
    updates: dict[str, Any] = {}
    if log_text:
        updates["error_log"] = log_text[-MAX_ERROR_LOG_CHARS:] if len(log_text) > MAX_ERROR_LOG_CHARS else log_text
    if slack_url:
        updates["slack_url"] = slack_url
    if updates:
        db[BATCH_QUEUE_COLLECTION].update_one({"_id": item_id}, {"$set": updates})


def _read_unclosed_cron_log(job_name: str) -> str | None:
    """`logs/cron/<job>.log` 에서 END 없이 끊긴 마지막 실행 구간 로그를 읽는다."""
    log_path = _PROJECT_ROOT / "logs" / "cron" / f"{job_name}.log"
    if not log_path.exists():
        return None
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    marker = f"[run_batch] START job={job_name} "
    idx = text.rfind(marker)
    if idx == -1:
        return None
    segment = text[idx:]
    if f"[run_batch] END job={job_name} " in segment:
        return None
    return segment[-MAX_ERROR_LOG_CHARS:] if len(segment) > MAX_ERROR_LOG_CHARS else segment


def _notify_stale_interrupted(doc: dict[str, Any], my_app_type: str | None) -> None:
    """재부팅·워커 중단으로 끊긴 배치의 로그를 DB 저장 후 슬랙 파일로 알린다."""
    from utils.notification import send_slack_message_v2, upload_slack_file

    job_name = str(doc.get("job_name") or "unknown")
    app_label = str(doc.get("app_type") or "Server")
    started_at = doc.get("started_at")
    started_str = (
        started_at.replace(tzinfo=timezone.utc)
        .astimezone(timezone(timedelta(hours=9)))
        .strftime("%Y-%m-%d %H:%M:%S KST")
        if isinstance(started_at, datetime)
        else "-"
    )

    import json

    diagnostic_text = json.dumps(
        {
            "last_heartbeat": doc.get("last_heartbeat"),
            "diagnostics": doc.get("diagnostics"),
            "events": doc.get("diagnostic_events", []),
        },
        ensure_ascii=False,
        default=str,
        indent=2,
    )
    summary = (
        f"• 마지막 heartbeat: {doc.get('last_heartbeat')} UTC\n"
        f"• 워커: {(doc.get('diagnostics') or {}).get('worker_host', '기록 없음')} / "
        f"PID {(doc.get('diagnostics') or {}).get('worker_pid', '기록 없음')}\n"
        f"• 마지막 단계: {(doc.get('diagnostics') or {}).get('last_event', '기록 없음')}\n"
    )
    same_machine = not my_app_type or app_label.lower() == my_app_type.lower()
    log_text = _read_unclosed_cron_log(job_name) if same_machine else None
    if log_text:
        log_text += f"\n[배치 실행 진단]\n{diagnostic_text}\n"
        stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S")
        slack_url = upload_slack_file(
            log_text,
            filename=f"{job_name}_{stamp}_interrupted.txt",
            title=f"[{app_label}] {job_name} 중단 로그",
            initial_comment=(
                f"<!channel>\n"
                f"⚠️ *[{app_label}] 배치 응답 끊김 (원인 미확정)*: `{job_name}`\n"
                f"• 시작: {started_str}\n"
                f"{summary}"
                f"• 중단 전까지 기록된 로그를 첨부합니다."
            ),
        )
        save_error_log(doc["_id"], log_text, slack_url=slack_url)
        if slack_url:
            return

    send_slack_message_v2(
        f"<!channel>\n"
        f"⚠️ *[{app_label}] 배치 응답 끊김 (원인 미확정)*: `{job_name}`\n"
        f"• 시작: {started_str}\n"
        f"{summary}"
        f"• 사유: heartbeat 5분 이상 끊김"
    )


def reap_stale_running(my_app_type: str | None = None) -> int:
    """heartbeat 가 끊긴 running 항목을 failed 로 마킹하고 중단 로그를 알린다.

    워커 시작 시점과 주기적으로 호출. 반환: 처리한 건수.
    """
    db = get_db_connection()
    if db is None:
        return 0
    coll = db[BATCH_QUEUE_COLLECTION]
    now = _now_utc()
    threshold = now - timedelta(minutes=_HEARTBEAT_STALE_MINUTES)
    stale_query = {
        "status": STATUS_RUNNING,
        "$or": [
            {"last_heartbeat": {"$lt": threshold}},
            {"last_heartbeat": None},
        ],
    }
    candidates = list(coll.find(stale_query))
    reaped_count = 0
    for item in candidates:
        claimed = coll.find_one_and_update(
            {**stale_query, "_id": item["_id"]},
            {
                "$set": {
                    "status": STATUS_FAILED,
                    "ended_at": now,
                    "error": "heartbeat 5분 이상 없음 — 프로세스 종료·DB 연결 실패 여부는 실행 진단 확인",
                    "expires_at": now + timedelta(days=RUN_HISTORY_DAYS),
                }
            },
        )
        if claimed is None:
            continue
        reaped_count += 1
        try:
            _notify_stale_interrupted(claimed, my_app_type)
        except Exception:
            logger.exception("중단 배치 알림/로그 처리 실패: %s", claimed.get("job_name"))
    if reaped_count > 0:
        logger.warning("Stale running 항목 %d건 → failed 마킹", reaped_count)
    return reaped_count


def list_queue(limit: int = 50) -> list[dict[str, Any]]:
    """현재 큐 상태 — 최신순 (pending → running → done/failed)."""
    db = get_db_connection()
    if db is None:
        return []
    return list(db[BATCH_QUEUE_COLLECTION].find({}).sort("triggered_at", -1).limit(limit))


def get_pending_count() -> int:
    db = get_db_connection()
    if db is None:
        return 0
    return db[BATCH_QUEUE_COLLECTION].count_documents({"status": STATUS_PENDING})


def get_running_item() -> dict[str, Any] | None:
    db = get_db_connection()
    if db is None:
        return None
    return db[BATCH_QUEUE_COLLECTION].find_one({"status": STATUS_RUNNING})


def get_latest_item(job_name: str) -> dict[str, Any] | None:
    """해당 job_name 의 가장 최근 큐 항목 1건 (상태 조회용)."""
    db = get_db_connection()
    if db is None:
        return None
    return db[BATCH_QUEUE_COLLECTION].find_one(
        {"job_name": job_name},
        sort=[("triggered_at", -1)],
    )


def cancel_pending(item_id: Any) -> bool:
    """pending 항목 취소 (running 은 취소 불가)."""
    db = get_db_connection()
    if db is None:
        return False
    result = db[BATCH_QUEUE_COLLECTION].delete_one({"_id": item_id, "status": STATUS_PENDING})
    return result.deleted_count > 0


def request_cancel_running(job_name: str, requester_app_type: str | None = None) -> dict[str, Any]:
    """현재 running 인 작업에 취소 요청 플래그를 세운다.

    worker 가 polling 으로 이 플래그를 확인하고 자식 프로세스에 SIGTERM 을 보낸다.
    같은 app_type 의 worker 만 자기 작업을 중단할 수 있는 책임은 호출 측에서 검증한다.
    Returns: {"ok": bool, "reason": str, "item": dict | None}
    """
    db = get_db_connection()
    if db is None:
        return {"ok": False, "reason": "DB 연결 실패", "item": None}
    coll = db[BATCH_QUEUE_COLLECTION]
    now = _now_utc()
    doc = coll.find_one_and_update(
        {"job_name": job_name, "status": STATUS_RUNNING},
        {
            "$set": {
                "cancel_requested": True,
                "cancel_requested_at": now,
                "cancel_requested_by": requester_app_type or "unknown",
            }
        },
        return_document=True,  # type: ignore[arg-type]
    )
    if not doc:
        return {"ok": False, "reason": "실행 중인 항목이 없습니다.", "item": None}
    return {"ok": True, "reason": "취소 요청 완료", "item": doc}


def is_cancel_requested(item_id: Any) -> bool:
    """worker 가 자식 프로세스 중단 여부를 빠르게 polling 확인."""
    db = get_db_connection()
    if db is None:
        return False
    doc = db[BATCH_QUEUE_COLLECTION].find_one({"_id": item_id}, {"_id": 0, "cancel_requested": 1})
    return bool(isinstance(doc, dict) and doc.get("cancel_requested"))
