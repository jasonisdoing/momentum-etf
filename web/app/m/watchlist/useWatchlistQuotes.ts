"use client";

import { useEffect, useState } from "react";

export type WatchQuote = {
  price: number | null; change_pct: number | null;
  regular_change_pct?: number | null; extended_change_pct?: number | null; regular_change_pending?: boolean;
};

/** 표시 가격은 기존 공통 시세 API만 사용하며, 보이는 화면만 갱신한다. */
export function useWatchlistQuotes(country: string | null, symbols: string, refreshSeconds: number | null) {
  const [quotes, setQuotes] = useState<Record<string, WatchQuote>>({});
  const [showExtended, setShowExtended] = useState(false);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!country || !symbols || refreshSeconds === null) { setQuotes({}); setShowExtended(false); setUpdatedAt(null); setError(null); return; }
    let active = true;
    let controller: AbortController | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const load = async () => {
      if (document.hidden || controller !== null) return;
      controller = new AbortController();
      const current = controller;
      const timeout = setTimeout(() => current.abort(), 15000);
      try {
        const query = new URLSearchParams({ country, tickers: symbols, profile: "watchlist" });
        const response = await fetch(`/api/quotes?${query}`, { cache: "no-store", signal: current.signal });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error ?? "시세 조회 실패");
        if (!result.quotes || typeof result.quotes !== "object") throw new Error("시세 응답이 올바르지 않습니다.");
        if (typeof result.show_extended !== "boolean") throw new Error("시세의 거래 세션 정보를 받지 못했습니다.");
        if (active) {
          setShowExtended(result.show_extended);
          setQuotes(result.quotes); setUpdatedAt(new Date());
          setError(symbols.split(",").some((symbol) => !result.quotes[symbol]) ? "일부 종목의 시세를 받지 못했습니다." : null);
        }
      } catch (error) {
        if (active) setError(current.signal.aborted ? "시세 요청 시간이 초과됐습니다." : error instanceof Error ? error.message : "시세 조회 실패");
      } finally {
        clearTimeout(timeout);
        if (controller === current) controller = null;
        // 응답 뒤부터 세어 공통 캐시가 갱신되기 직전에 반복 조회하는 일을 피한다.
        if (active && !document.hidden) timer = setTimeout(() => void load(), refreshSeconds * 1000);
      }
    };
    void load();
    const visible = () => {
      if (timer !== null) { clearTimeout(timer); timer = null; }
      if (!document.hidden) void load();
    };
    document.addEventListener("visibilitychange", visible);
    return () => { active = false; controller?.abort(); if (timer !== null) clearTimeout(timer); document.removeEventListener("visibilitychange", visible); };
  }, [country, symbols, refreshSeconds]);
  return { quotes, showExtended, updatedAt, error };
}
