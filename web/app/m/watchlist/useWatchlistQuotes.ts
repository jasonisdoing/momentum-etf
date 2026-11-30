"use client";

import { useEffect, useState } from "react";

export type WatchQuote = {
  price: number | null; change_pct: number | null;
  regular_change_pct?: number | null; extended_change_pct?: number | null; regular_change_pending?: boolean;
  delay_label?: string | null;
};

type QuoteBatch = {
  key: string; quotes: Record<string, WatchQuote>; showExtended: boolean;
  updatedAt: Date | null; ready: boolean; error: string | null;
};
const PREPARE_TIMEOUT_MS = 60000;

/** 첫 조회는 확인이 끝난 시세를 한 번에 공개하고, 정기 갱신 중에는 기존 표를 유지한다. */
export function useWatchlistQuotes(country: string | null, symbols: string, refreshSeconds: number | null) {
  const [batch, setBatch] = useState<QuoteBatch | null>(null);
  const [attempt, setAttempt] = useState(0);
  const key = JSON.stringify([country, symbols, refreshSeconds, attempt]);
  const enabled = Boolean(country && symbols && refreshSeconds !== null);
  useEffect(() => {
    if (!country || !symbols || refreshSeconds === null) return;
    let active = true;
    let controller: AbortController | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let pendingSince: number | null = null;
    let published = false;
    const names = symbols.split(",");
    const fail = (message: string) => {
      if (!active) return;
      setBatch((previous) => previous?.key === key ? { ...previous, error: message } : {
        key, quotes: {}, showExtended: false, updatedAt: null, ready: false, error: message,
      });
    };
    const load = async () => {
      if (document.hidden || controller !== null) return;
      controller = new AbortController();
      const current = controller;
      const timeout = setTimeout(() => current.abort(), 15000);
      let preparing = false;
      try {
        const query = new URLSearchParams({ country, tickers: symbols, profile: "watchlist" });
        const response = await fetch(`/api/quotes?${query}`, { cache: "no-store", signal: current.signal });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error ?? "시세 조회 실패");
        if (!result.quotes || typeof result.quotes !== "object") throw new Error("시세 응답이 올바르지 않습니다.");
        if (typeof result.show_extended !== "boolean") throw new Error("시세의 거래 세션 정보를 받지 못했습니다.");
        const quotes = result.quotes as Record<string, WatchQuote>;
        if (names.some((symbol) => !quotes[symbol] || quotes[symbol].price == null)) {
          throw new Error("일부 종목의 시세를 받지 못했습니다. 잠시 후 다시 시도하세요.");
        }
        preparing = names.some((symbol) => quotes[symbol].regular_change_pending === true);
        if (preparing) {
          pendingSince ??= Date.now();
          if (Date.now() - pendingSince >= PREPARE_TIMEOUT_MS) {
            preparing = false;
            throw new Error("시세 준비 시간이 초과됐습니다. 잠시 후 다시 시도하세요.");
          }
          return;
        }
        pendingSince = null;
        if (active) {
          published = true;
          const missingRegular = names.some((symbol) => quotes[symbol].regular_change_pending === false && quotes[symbol].regular_change_pct == null);
          setBatch({ key, quotes, showExtended: result.show_extended, updatedAt: new Date(), ready: true,
            error: missingRegular ? "일부 종목의 정규장 등락률을 확인하지 못해 빈 값으로 표시합니다." : null });
        }
      } catch (error) {
        fail(current.signal.aborted ? "시세 요청 시간이 초과됐습니다." : error instanceof Error ? error.message : "시세 조회 실패");
      } finally {
        clearTimeout(timeout);
        if (controller === current) controller = null;
        // 초기 준비 상태만 자주 확인한다. 실제 시세 수집은 공통 10초 캐시를 재사용한다.
        if (active && !document.hidden) timer = setTimeout(() => void load(), preparing && !published ? 1000 : refreshSeconds * 1000);
      }
    };
    void load();
    const visible = () => {
      if (timer !== null) { clearTimeout(timer); timer = null; }
      if (!document.hidden) void load();
    };
    document.addEventListener("visibilitychange", visible);
    return () => { active = false; controller?.abort(); if (timer !== null) clearTimeout(timer); document.removeEventListener("visibilitychange", visible); };
  }, [country, symbols, refreshSeconds, key]);
  const current = batch?.key === key ? batch : null;
  return {
    quotes: enabled ? current?.quotes ?? {} : {}, showExtended: enabled && current?.showExtended === true,
    updatedAt: enabled ? current?.updatedAt ?? null : null, error: enabled ? current?.error ?? null : null,
    loading: enabled && current?.ready !== true && !current?.error,
    ready: !enabled || current?.ready === true,
    retry: () => setAttempt((previous) => previous + 1),
  };
}
