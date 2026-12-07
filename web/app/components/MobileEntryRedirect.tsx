"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

/** 좁은 화면으로 홈에 들어오면 모바일 화면(`/m`)으로 보낸다.
 *
 * 미니앱 설치는 전용 manifest로 `/m`에서 시작한다. 일반 웹 홈 접속만 폭으로 구분한다.
 * `/?desktop=1`로 들어오면 탭이 살아 있는 동안 데스크톱 화면을 유지한다.
 */
const MOBILE_MAX_WIDTH = 1024;
const SKIP_KEY = "momentum-etf:skip-mobile-redirect";

export function MobileEntryRedirect() {
  const router = useRouter();

  useEffect(() => {
    let skip = false;
    try {
      if (new URLSearchParams(window.location.search).has("desktop")) {
        window.sessionStorage.setItem(SKIP_KEY, "1");
      }
      skip = window.sessionStorage.getItem(SKIP_KEY) === "1";
    } catch {
      // 저장소를 못 쓰면 폭 기준만 본다.
    }
    if (skip) return;
    if (window.innerWidth <= MOBILE_MAX_WIDTH) {
      router.replace("/m");
    }
  }, [router]);

  return null;
}
