"use client";

import { useEffect } from "react";

/** 설치용 워커는 공유하되 금융 데이터·앱 코드는 캐시하지 않는다. */
export function ServiceWorkerRegistrar() {
  useEffect(() => {
    if (!("serviceWorker" in navigator) || !window.isSecureContext) return;
    let active = true;
    let registration: ServiceWorkerRegistration | null = null;
    const update = () => {
      if (!document.hidden && navigator.onLine && registration) {
        void registration.update().catch((error) => console.warn("[PWA] 업데이트 확인 실패", error));
      }
    };
    void navigator.serviceWorker.register("/sw.js", { scope: "/", updateViaCache: "none" }).then((value) => {
      if (!active) return;
      registration = value;
      update();
    }).catch((error) => console.error("[PWA] 서비스워커 등록 실패", error));
    document.addEventListener("visibilitychange", update);
    window.addEventListener("online", update);
    return () => {
      active = false;
      document.removeEventListener("visibilitychange", update);
      window.removeEventListener("online", update);
    };
  }, []);
  return null;
}
