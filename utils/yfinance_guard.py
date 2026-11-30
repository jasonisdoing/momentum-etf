"""yfinance 호출 직렬화 — 프로세스 전역 락 (단일 소스).

왜 필요한가
----------
yfinance 는 프로세스 전역 상태를 공유해서, 여러 스레드가 동시에 받으면 **서로 결과를
덮어쓴다**. FastAPI 는 동기 엔드포인트를 스레드풀에서 돌리므로 한 화면이 지수·시세를
여러 개 한꺼번에 요청하면 이 조건에 그대로 걸린다.

실제로 홈 화면의 '필라델피아 반도체' 카드에 나스닥 100 가격이 그려졌다(2026-08-04).
가격만 남의 것이고 티커별 설정은 제 것이 적용돼, 차트 모양과 배지가 서로 달라
한참 뒤에야 발견됐다. 4개 티커를 동시에 받게 하면 매번 재현된다.

쓰는 법
------
    from utils.yfinance_guard import yfinance_lock

    with yfinance_lock():
        df = yf.download(...)

`RLock` 이라 같은 스레드에서 중첩해 잡아도 안전하다(락 안에서 다른 락 함수를 불러도
교착되지 않는다).

주의
----
락은 **한 프로세스 안**에서만 유효하다. 배치는 각자 별도 프로세스라 서로 간섭하지
않으므로 문제가 없다. 반대로 한 프로세스 안에서 `ThreadPoolExecutor` 로 yfinance 를
병렬 호출하는 코드는 이 락을 쓰면 직렬화되어 느려진다 — 그런 곳은 속도와 정확성을
따져 개별로 판단한다.
"""

from __future__ import annotations

import resource
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pandas as pd

from utils.logger import get_app_logger

logger = get_app_logger()

_YF_LOCK = threading.RLock()

# 대량 yfinance 배치 일봉 조회 공통 쓰로틀 — 속도를 조절하려면 여기만 고친다.
BATCH_CHUNK_SIZE = 50
BATCH_THREADS = 2
BATCH_CHUNK_DELAY = 5.0
BATCH_RATE_LIMIT_WAIT = 60.0
BATCH_RATE_LIMIT_RETRIES = 2
BATCH_RATE_LIMIT_MIN_COUNT = 5
_MIN_NOFILE_LIMIT = 4096


@contextmanager
def yfinance_lock() -> Iterator[None]:
    """yfinance 호출 구간을 감싼다 — 한 번에 한 스레드만 통과한다."""
    with _YF_LOCK:
        yield


def ensure_nofile_limit() -> None:
    """macOS launchd 기본 FD 한도(256)에서 curl/SQLite 가 막히지 않게 소프트 한도를 올린다."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft >= _MIN_NOFILE_LIMIT:
        return
    target = _MIN_NOFILE_LIMIT if hard == resource.RLIM_INFINITY else min(_MIN_NOFILE_LIMIT, hard)
    if target > soft:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        logger.info("[yfinance] FD 한도 상향: %d → %d", soft, target)


def _extract_frames(chunk: list[str], downloaded: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """`yf.download` 반환 프레임에서 유효한 종가가 있는 티커만 분리한다."""
    if downloaded is None or downloaded.empty:
        return {}
    extracted: dict[str, pd.DataFrame] = {}
    for ticker in chunk:
        if isinstance(downloaded.columns, pd.MultiIndex):
            if ticker not in downloaded.columns.get_level_values(0):
                continue
            frame = downloaded[ticker]
        elif len(chunk) == 1:
            frame = downloaded
        else:
            continue
        closes = pd.to_numeric(frame.get("Close"), errors="coerce")
        if closes is None or closes.dropna().empty:
            continue
        normalized = frame.copy()
        normalized.index = pd.to_datetime(normalized.index).tz_localize(None).normalize()
        extracted[ticker] = normalized.sort_index()
    return extracted


def _rate_limited_tickers(yf_mod: Any, tickers: list[str]) -> list[str]:
    """`yf.shared._ERRORS` 중 429(Rate Limit)로 실패한 티커만 추린다 — 상장폐지(404) 등은 제외."""
    errors = getattr(getattr(yf_mod, "shared", None), "_ERRORS", None) or {}
    limited: list[str] = []
    for ticker in tickers:
        message = str(errors.get(ticker) or "")
        if "YFRateLimitError" in message or "Too Many Requests" in message:
            limited.append(ticker)
    return limited


def _get_yf_singleton() -> Any:
    """이미 초기화된 `yfinance.data.YfData` 싱글톤 인스턴스를 돌려준다. 아직 없으면 None."""
    from yfinance.data import YfData

    instances = getattr(type(YfData), "_instances", None)
    return instances.get(YfData) if isinstance(instances, dict) else None


def _restore_yf_singleton_session(closing_session: Any, fallback_session: Any = None) -> None:
    """닫을 세션이 `YfData` 전역 싱글톤에 물려 있으면 닫기 전에 열린 세션으로 교체한다."""
    from curl_cffi import requests as ccr

    with yfinance_lock():
        yf_data = _get_yf_singleton()
        if yf_data is None or getattr(yf_data, "_session", None) is not closing_session:
            return
        replacement = fallback_session
        if replacement is None or getattr(replacement, "_closed", False):
            replacement = ccr.Session(impersonate="chrome")
        yf_data._set_session(replacement)


def download_daily_batched(
    tickers: list[str],
    period: str,
    *,
    auto_adjust: bool = False,
    log_label: str = "yfinance",
    session: Any = None,
) -> dict[str, pd.DataFrame]:
    """yfinance 일봉을 공용 저속 쓰로틀(청크·스레드·대기·429 재시도)로 받아 티커별 프레임을 돌려준다."""
    import yfinance as yf
    from curl_cffi import requests as ccr

    if not tickers:
        return {}
    ensure_nofile_limit()
    yf_singleton = _get_yf_singleton() if session is None else None
    prev_session = getattr(yf_singleton, "_session", None) if yf_singleton is not None else None
    owned_session = ccr.Session(impersonate="chrome") if session is None else None
    active_session = session if session is not None else owned_session

    def _fetch(batch: list[str]) -> tuple[dict[str, pd.DataFrame], list[str]]:
        with yfinance_lock():
            downloaded = yf.download(
                batch,
                period=period,
                interval="1d",
                auto_adjust=auto_adjust,
                progress=False,
                group_by="ticker",
                threads=BATCH_THREADS,
                session=active_session,
            )
            limited = _rate_limited_tickers(yf, batch)
        return _extract_frames(batch, downloaded), limited

    result: dict[str, pd.DataFrame] = {}
    try:
        for start in range(0, len(tickers), BATCH_CHUNK_SIZE):
            chunk = tickers[start : start + BATCH_CHUNK_SIZE]
            frames, limited = _fetch(chunk)
            result.update(frames)
            for attempt in range(1, BATCH_RATE_LIMIT_RETRIES + 1):
                if len(limited) < BATCH_RATE_LIMIT_MIN_COUNT:
                    break
                logger.warning(
                    "[%s] %d건 429 제한 — %.0f초 대기 후 재시도 (%d/%d)",
                    log_label,
                    len(limited),
                    BATCH_RATE_LIMIT_WAIT,
                    attempt,
                    BATCH_RATE_LIMIT_RETRIES,
                )
                time.sleep(BATCH_RATE_LIMIT_WAIT)
                if owned_session is not None:
                    old_session = owned_session
                    owned_session = ccr.Session(impersonate="chrome")
                    active_session = owned_session
                    # 전역 싱글톤이 이전 세션을 물고 있으면 닫기 전에 새 세션으로 먼저 바꾼다.
                    _restore_yf_singleton_session(old_session, owned_session)
                    old_session.close()
                retry_frames, limited = _fetch(limited)
                result.update(retry_frames)
            logger.info(
                "[%s] 일봉 조회 %d/%d (수신 %d)",
                log_label,
                min(start + BATCH_CHUNK_SIZE, len(tickers)),
                len(tickers),
                len(result),
            )
            if start + BATCH_CHUNK_SIZE < len(tickers):
                time.sleep(BATCH_CHUNK_DELAY)
        return result
    finally:
        if owned_session is not None:
            # 후속 yf.Tickers / fast_info 호출이 SessionClosed 로 깨지지 않게 전역 세션을 복원한다.
            _restore_yf_singleton_session(owned_session, prev_session)
            owned_session.close()
