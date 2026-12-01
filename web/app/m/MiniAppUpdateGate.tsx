"use client";

import { useEffect, useState } from "react";
import { AppModal } from "../components/AppModal";
import { appVersion, APP_VERSION_CHECK_INTERVAL_MS } from "@/lib/app-version";

/** 열린 화면의 APP_VERSION을 서버의 버전과 비교한다. 통신 실패를 새 버전으로 간주하지 않는다. */
export function MiniAppUpdateGate() {
  const [required, setRequired] = useState(false);
  const [reloading, setReloading] = useState(false);
  useEffect(() => {
    if (process.env.NODE_ENV !== "production") return;
    const currentVersion = appVersion();
    let active = true;
    let controller: AbortController | null = null;
    const check = async () => {
      if (!active || document.hidden || !navigator.onLine || controller) return;
      const request = new AbortController();
      controller = request;
      const timeout = window.setTimeout(() => request.abort(), 10000);
      try {
        const response = await fetch("/api/app-version", { cache: "no-store", signal: request.signal });
        if (!response.ok) throw new Error("앱 버전 조회 실패");
        const result = await response.json();
        if (typeof result.version !== "string" || !result.version.trim()) throw new Error("앱 버전 응답 오류");
        if (active && result.version !== currentVersion) setRequired(true);
      } catch (error) {
        if (active) console.warn("[미니앱] 버전 확인 실패", error);
      } finally {
        window.clearTimeout(timeout);
        if (controller === request) controller = null;
      }
    };
    void check();
    const timer = window.setInterval(() => void check(), APP_VERSION_CHECK_INTERVAL_MS);
    const resume = () => { void check(); };
    document.addEventListener("visibilitychange", resume);
    window.addEventListener("online", resume);
    return () => {
      active = false; controller?.abort(); window.clearInterval(timer);
      document.removeEventListener("visibilitychange", resume);
      window.removeEventListener("online", resume);
    };
  }, []);
  const update = () => { setReloading(true); window.location.reload(); };
  return <AppModal open={required} blocking title="업데이트가 있습니다" onClose={() => {}}
    footer={<button type="button" className="btn btn-primary" disabled={reloading} onClick={update}>{reloading ? "업데이트 중…" : "업데이트"}</button>}>
    <p>새 버전을 사용하려면 업데이트해 주세요.</p>
  </AppModal>;
}
