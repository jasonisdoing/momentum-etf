#!/usr/bin/env python3
"""VM cron 배치 래퍼.

사용법:
    python infra/cron/run_batch.py <job_name> <command...>

예시:
    python infra/cron/run_batch.py cache_refresh_kor python scripts/stock_price_cache_updater.py --country kor

동작:
    1) subprocess 로 <command> 를 실행
    2) 실패 시 종료 코드/소요시간/마지막 로그 꼬리(15줄)를 슬랙으로 전송
    3) 프로세스 종료 코드를 그대로 반환

알림 채널:
    utils.notification.send_slack_message_v2() 를 사용하므로
    환경변수 SLACK_BOT_TOKEN 과 config.SLACK_CHANNEL 을 따릅니다.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")

# 배치 실행 절대 상한 — 외부 API hang / 무한 루프로 인한 무한 대기 방지.
# 정상 배치(가격 캐시 / 메타 등)는 가장 큰 것도 최대 10분 안에 끝난다 — 진짜 hang 만
# 잡고 정상 작업은 영향 없는 마진. 작업별 예외는 아래 JOB_TIMEOUT_OVERRIDES 로 등록한다.
BATCH_TIMEOUT_MINUTES = 30
BATCH_TIMEOUT_SECONDS = BATCH_TIMEOUT_MINUTES * 60

# 작업별 타임아웃 override — **정상 소요가 전역 기본에 근접·초과하는 배치**만 등록한다.
# 전역을 늘리면 1~2분짜리 배치의 hang 감지가 함께 무뎌지므로 작업 단위로만 푼다.
JOB_TIMEOUT_OVERRIDES: dict[str, int] = {
    # 전체 히스토리 재수집(--full)은 정상 소요가 ~20분이라 전역 한도에 근접한다. 60분 허용.
    "cache_refresh_full": 3600,
}


def _timeout_for(job_name: str) -> int:
    return JOB_TIMEOUT_OVERRIDES.get(job_name, BATCH_TIMEOUT_SECONDS)


def _format_duration(seconds: float) -> str:
    """초 → 사람이 읽기 쉬운 표시. 예: 1200 → '20분', 75 → '1분 15초', 45 → '45초'."""
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}초"
    if total < 3600:
        m, s = divmod(total, 60)
        return f"{m}분 {s}초" if s else f"{m}분"
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    parts = [f"{h}시간"]
    if m:
        parts.append(f"{m}분")
    if s:
        parts.append(f"{s}초")
    return " ".join(parts)


# 프로젝트 루트를 파이썬 경로에 추가 (컨테이너 WORKDIR=/app)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MAX_TAIL_LINES = 15
MAX_TAIL_CHARS = 3000

LOCK_DIR = PROJECT_ROOT / "logs" / "cron"
EXIT_ALREADY_NOTIFIED = 66


def _append_log_line(job_name: str, text: str) -> None:
    """배치 로그를 logs/cron/<job>.log 에 항상 추가한다."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOCK_DIR / f"{job_name}.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")


def _persist_and_upload_failure(
    job_name: str,
    full_log: str,
    summary_text: str,
    app_label: str,
    started_wall: datetime,
    suffix: str,
) -> None:
    """실패 로그를 슬랙에 파일로 업로드하고 batch_queue DB에 로그와 슬랙 URL 을 저장한다."""
    slack_url: str | None = None
    if full_log:
        try:
            from utils.notification import upload_slack_file

            stamp = started_wall.strftime("%Y%m%d_%H%M%S")
            slack_url = upload_slack_file(
                full_log,
                filename=f"{job_name}_{stamp}_{suffix}.txt",
                title=f"[{app_label}] {job_name} 오류 로그",
                initial_comment=summary_text,
            )
        except Exception:
            slack_url = None

    item_id_raw = os.environ.get("BATCH_QUEUE_ITEM_ID", "").strip()
    if item_id_raw and (full_log or slack_url):
        try:
            from bson import ObjectId

            from utils.batch_queue import save_error_log

            save_error_log(ObjectId(item_id_raw), full_log, slack_url=slack_url)
        except Exception:
            pass

    if not slack_url:
        _notify(summary_text)


def _record_event(event: str, **details: object) -> None:
    """실행 큐 ID가 있는 경우에만 공통 진단 기록을 남긴다."""
    item_id = os.environ.get("BATCH_QUEUE_ITEM_ID")
    if item_id:
        from utils.batch_queue import record_run_event

        record_run_event(item_id, event, **details)


def _run_and_stream(
    job_name: str,
    command: list[str],
    env: dict[str, str],
    timeout_sec: int,
) -> tuple[int, str, bool]:
    """자식 프로세스를 실행하며 출력을 실시간으로 로그 파일과 메모리에 기록한다."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOCK_DIR / f"{job_name}.log"
    collected: list[str] = []
    timed_out = threading.Event()

    proc = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    _record_event("script_started", script_pid=proc.pid, wrapper_pid=os.getpid(), timeout_seconds=timeout_sec)
    last_progress = time.monotonic()

    def _on_timeout() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass
        _record_event("script_timeout", script_pid=proc.pid, timeout_seconds=timeout_sec)

    timer = threading.Timer(timeout_sec, _on_timeout)
    timer.start()
    try:
        with log_path.open("a", encoding="utf-8") as handle:
            if proc.stdout is not None:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    handle.write(line)
                    handle.flush()
                    collected.append(line)
                    if time.monotonic() - last_progress >= 30:
                        _record_event("script_output", last_output=line.strip()[-1000:])
                        last_progress = time.monotonic()
        exit_code = proc.wait()
        _record_event(
            "script_exited",
            script_exit_code=exit_code,
            script_exit_signal=signal.Signals(-exit_code).name if exit_code < 0 else None,
            last_output=collected[-1].strip()[-1000:] if collected else None,
        )
    finally:
        timer.cancel()

    return exit_code, "".join(collected), timed_out.is_set()


def _acquire_db_lock(job_name: str, ttl_seconds: int | None = None) -> tuple[object, str] | None:
    """MongoDB 에 분산 락을 잡는다. 다른 호스트(로컬/서버)에서 동일 작업 중복 실행 방지.

    반환: (db, job_name) 성공 시 / None: 이미 다른 곳에서 실행 중
    """
    from utils.db_manager import get_db_connection  # 지연 임포트

    db = get_db_connection()
    if db is None:
        raise RuntimeError("DB 연결 실패 — 배치 실행 불가")

    # 만료 인덱스 (1회만 호출되어도 idempotent)
    try:
        db.batch_locks.create_index("expires_at", expireAfterSeconds=0)
    except Exception:
        pass  # 이미 있을 수 있음

    if ttl_seconds is None:
        ttl_seconds = BATCH_TIMEOUT_SECONDS

    now = datetime.now(KST)
    expires_at = now + timedelta(seconds=ttl_seconds)
    host = socket.gethostname()
    pid = os.getpid()
    app_type = (os.environ.get("APP_TYPE") or "PROD").strip() or "PROD"

    # 만료된 락은 미리 제거(클럭 차이로 TTL 인덱스 지연이 있을 수 있음)
    db.batch_locks.delete_many({"_id": job_name, "expires_at": {"$lt": now}})

    try:
        db.batch_locks.insert_one(
            {
                "_id": job_name,
                "host": host,
                "pid": pid,
                "app_type": app_type,
                "acquired_at": now,
                "expires_at": expires_at,
            }
        )
        return (db, job_name)
    except Exception:
        existing = db.batch_locks.find_one({"_id": job_name}) or {}
        owner = f"host={existing.get('host')} pid={existing.get('pid')} acquired_at={existing.get('acquired_at')}"
        raise RuntimeError(f"다른 곳에서 이미 실행 중: {owner}")


def _release_db_lock(handle: tuple[object, str] | None) -> None:
    if handle is None:
        return
    db, job_name = handle
    try:
        db.batch_locks.delete_one({"_id": job_name})
    except Exception as exc:  # pragma: no cover
        print(f"[run_batch] DB 락 해제 실패: {exc}", file=sys.stderr)


def _notify(text: str) -> None:
    """슬랙 전송. 실패해도 배치 결과에 영향 없도록 방어적으로 처리."""
    try:
        from utils.notification import send_slack_message_v2  # 지연 임포트

        send_slack_message_v2(text)
    except Exception as exc:  # pragma: no cover - 알림 실패는 로그만
        print(f"[run_batch] 슬랙 전송 실패: {exc}", file=sys.stderr)


def _get_job_display(job_name: str) -> tuple[int | None, str]:
    """시스템 화면의 배치 순서와 작업명을 반환한다."""
    try:
        from utils.system_service import SCHEDULE_ROWS  # 지연 임포트

        for row in SCHEDULE_ROWS:
            if row.get("key") == job_name:
                # 번호는 정의에 박힌 `no` 다 — 목록 순서로 세면 화면 번호와 어긋난다.
                return row.get("no"), str(row.get("job") or job_name)
    except Exception:
        pass
    return None, job_name


def _format_job_display(job_name: str) -> str:
    """Slack 알림에 표시할 배치 번호/작업명."""
    job_no, job_label = _get_job_display(job_name)
    if job_no is None:
        return f"{job_label} (`{job_name}`)"
    return f"{job_no}번 {job_label} (`{job_name}`)"


def _format_tail(stdout: str, stderr: str) -> str:
    combined = (stdout or "") + (stderr or "")
    lines = combined.strip().splitlines()
    if not lines:
        return "(출력 없음)"
    tail = "\n".join(lines[-MAX_TAIL_LINES:])
    if len(tail) > MAX_TAIL_CHARS:
        tail = "…(생략)…\n" + tail[-MAX_TAIL_CHARS:]
    return tail


# 잠자기 판정 여유 — 벽시계 경과가 측정 경과보다 이만큼 더 길면 그 사이 시스템이 잤다고 본다.
# `time.monotonic()` 은 macOS 잠자기 동안 멈추므로 두 값이 벌어진다.
# 노트북에서 밤새 배치를 돌릴 때 잠자기로 끊긴 실패까지 알리면 소음만 된다.
_SLEEP_GAP_SECONDS = 120


def _slept_during_run(started_wall: datetime, elapsed: float) -> bool:
    """실행 도중 시스템이 잠들었는지. 벽시계와 측정 경과의 차이로 본다."""
    wall = (datetime.now(KST) - started_wall).total_seconds()
    return wall - elapsed >= _SLEEP_GAP_SECONDS


def _exit_on_sigterm(signum: int, _frame: object) -> None:
    """SIGTERM(화면의 중단 버튼)을 예외로 바꿔 자식 종료와 락 해제가 돌게 한다.

    기본 처리는 finally 없이 즉사해 batch_locks 기록이 남고 화면이 계속 실행 중으로 보인다.
    """
    _record_event("wrapper_signal_received", wrapper_signal=signal.Signals(signum).name)
    raise SystemExit(128 + signum)


def main(argv: list[str]) -> int:
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    if len(argv) < 3:
        print(
            "usage: run_batch.py <job_name> <command...>",
            file=sys.stderr,
        )
        return 2

    job_name = argv[1]
    command = argv[2:]

    started_wall = datetime.now(KST)
    started_at = started_wall.strftime("%Y-%m-%d %H:%M:%S KST")
    started_monotonic = time.monotonic()

    # 배포 진행 중에도 cron 시도. fastapi_app 재시작 시점엔 실패하지만 다음 슬롯에 자동 재시도.
    # (DB 가 Atlas 로 분리되어 deploy 가 DB 부하에 영향을 안 줌)

    # MongoDB 분산 락: 로컬/서버 어디서든 동일 작업 중복 실행 차단
    db_lock = None
    try:
        db_lock = _acquire_db_lock(job_name, ttl_seconds=_timeout_for(job_name))
    except RuntimeError as exc:
        skip_line = f"[run_batch] SKIP job={job_name} reason={exc} at={started_at}"
        print(skip_line, file=sys.stderr)
        _append_log_line(job_name, skip_line)
        return 0

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env["PYTHONFAULTHANDLER"] = "1"

    start_line = f"[run_batch] START job={job_name} cmd={' '.join(command)} at={started_at}"
    print(start_line)
    _append_log_line(job_name, start_line)

    try:
        exit_code, output_text, was_timed_out = _run_and_stream(job_name, command, env, _timeout_for(job_name))
        if was_timed_out:
            elapsed = time.monotonic() - started_monotonic
            job_display = _format_job_display(job_name)
            timeout_line = (
                f"[run_batch] TIMEOUT job={job_name} elapsed={elapsed:.1f}s "
                f"limit={_timeout_for(job_name)}s — 자식 프로세스 SIGKILL 처리됨"
            )
            _append_log_line(job_name, timeout_line)
            app_label = os.environ.get("APP_TYPE", "VM").strip() or "VM"
            full_log = f"{start_line}\n{output_text}\n{timeout_line}\n"
            _persist_and_upload_failure(
                job_name,
                full_log,
                (
                    f"<!channel>\n"
                    f"⏰ *[{app_label}] 배치 타임아웃*: {job_display}\n"
                    f"• 시작: {started_at}\n"
                    f"• 소요: {_format_duration(elapsed)} (제한 {_format_duration(_timeout_for(job_name))})\n"
                    f"• 자식 프로세스는 SIGKILL 로 강제 종료됨"
                ),
                app_label,
                started_wall,
                "timeout",
            )
            print(timeout_line, file=sys.stderr)
            return 124
    except FileNotFoundError as exc:
        elapsed = time.monotonic() - started_monotonic
        job_display = _format_job_display(job_name)
        fail_line = f"[run_batch] FAIL {exc}"
        _append_log_line(job_name, fail_line)
        app_label = os.environ.get("APP_TYPE", "VM").strip() or "VM"
        _persist_and_upload_failure(
            job_name,
            f"{start_line}\n{fail_line}\n",
            (
                f"<!channel>\n"
                f"❌ *[{app_label}] 배치 실행 불가*: {job_display}\n"
                f"• 시작: {started_at}\n"
                f"• 소요: {elapsed:.1f}s\n"
                f"• 에러: `{exc}`"
            ),
            app_label,
            started_wall,
            "error",
        )
        print(fail_line, file=sys.stderr)
        return 127
    except Exception as exc:
        elapsed = time.monotonic() - started_monotonic
        job_display = _format_job_display(job_name)
        exception_line = f"[run_batch] EXCEPTION {exc}"
        _append_log_line(job_name, exception_line)
        app_label = os.environ.get("APP_TYPE", "VM").strip() or "VM"
        _persist_and_upload_failure(
            job_name,
            f"{start_line}\n{exception_line}\n",
            (
                f"<!channel>\n"
                f"❌ *[{app_label}] 배치 예외*: {job_display}\n"
                f"• 시작: {started_at}\n"
                f"• 소요: {elapsed:.1f}s\n"
                f"• 에러: `{exc}`"
            ),
            app_label,
            started_wall,
            "exception",
        )
        print(exception_line, file=sys.stderr)
        return 1
    finally:
        _release_db_lock(db_lock)

    elapsed = time.monotonic() - started_monotonic
    success = exit_code == 0

    emoji = "✅" if success else "❌"
    status = "성공" if success else "실패"
    tail = _format_tail(output_text, "")
    app_label = os.environ.get("APP_TYPE", "VM").strip() or "VM"

    already_notified_failure = exit_code == EXIT_ALREADY_NOTIFIED
    # 잠자기로 끊긴 실패는 알리지 않는다 — 사용자가 맥을 재운 결과라 조치할 것이 없고,
    # 다음 예약 시각에 정상적으로 다시 돈다. 로그에는 사유를 남긴다.
    slept = (not success) and _slept_during_run(started_wall, elapsed)
    if slept:
        _append_log_line(job_name, "[run_batch] SKIP-NOTIFY 시스템 잠자기로 중단된 실패 — 알림 생략")
    should_notify = (not success) and (not already_notified_failure) and (not slept)

    ended_at = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    end_line = f"[run_batch] END job={job_name} status={status} exit={exit_code} elapsed={elapsed:.1f}s at={ended_at}"
    print(end_line)
    _append_log_line(job_name, end_line)

    if should_notify:
        job_display = _format_job_display(job_name)
        full_log = f"{start_line}\n{output_text}\n{end_line}\n"
        _persist_and_upload_failure(
            job_name,
            full_log,
            (
                f"<!channel>\n"
                f"{emoji} *[{app_label}] 배치 {status}*: {job_display}\n"
                f"• 시작: {started_at}\n"
                f"• 소요: {elapsed:.1f}s\n"
                f"• exit: {exit_code}\n"
                f"```\n{tail}\n```"
            ),
            app_label,
            started_wall,
            "error",
        )
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
