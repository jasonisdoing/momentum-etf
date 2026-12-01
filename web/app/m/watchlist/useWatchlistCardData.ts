"use client";

import { useEffect, useState } from "react";

export type ChartPoint = { time: number; value: number };
export type CardChart = { points: ChartPoint[]; trading_date: string; interval_minutes: number; window: "session" | "24h" };
type ChartState = { key: string; charts: Record<string, CardChart>; errors: Record<string, string>; names: Record<string, string | null>; nameError: string | null };

/** 차트·종목명은 가격과 독립적으로 가져오고, 차트 실패 시 마지막 정상 차트를 유지한다. */
export function useWatchlistCardData(country: string | null, symbols: string, enabled: boolean, refreshSeconds: number | null) {
  const [state, setState] = useState<ChartState | null>(null);
  const key = JSON.stringify([country, symbols]);
  useEffect(() => {
    if (!enabled || !country || !symbols || refreshSeconds === null) return;
    let active = true;
    let running = false;
    const controllers = new Set<AbortController>();
    const update = (change: (previous: ChartState) => ChartState) => {
      if (!active) return;
      setState((previous) => change(previous?.key === key ? previous : { key, charts: {}, errors: {}, names: {}, nameError: null }));
    };
    const request = async (path: string, timeoutMs: number) => {
      const controller = new AbortController();
      controllers.add(controller);
      const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
      try {
        const response = await fetch(path, { cache: "no-store", signal: controller.signal });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error ?? "조회 실패");
        return result;
      } finally { window.clearTimeout(timeout); controllers.delete(controller); }
    };
    let namesLoaded = false;
    let namesLoading = false;
    const loadNames = () => {
      if (country !== "us" || namesLoaded || namesLoading) return;
      namesLoading = true;
      void request(`/api/watchlists/us-names?${new URLSearchParams({ tickers: symbols })}`, 100000).then((data) => {
        if (!data.names || typeof data.names !== "object") throw new Error("종목명 응답 오류");
        namesLoaded = true;
        update((previous) => ({ ...previous, names: data.names, nameError: null }));
      }).catch(() => update((previous) => ({ ...previous, nameError: "미국 종목명을 가져오지 못했습니다." }))).finally(() => { namesLoading = false; });
    }
    const refresh = async () => {
      if (!active || running || document.hidden) return;
      running = true;
      loadNames();
      const queue = symbols.split(",");
      const worker = async () => {
        while (active && !document.hidden && queue.length) {
          const symbol = queue.shift()!;
          try {
            const data = await request(`/api/watchlists/chart?${new URLSearchParams({ country, ticker: symbol })}`, 15000);
            if (!Array.isArray(data.points) || data.points.length === 0 || typeof data.trading_date !== "string" || (data.window !== "session" && data.window !== "24h") || !Number.isInteger(data.interval_minutes)
              || data.points.some((point: ChartPoint) => !Number.isFinite(point.time) || !Number.isFinite(point.value))) throw new Error("차트 응답 오류");
            update((previous) => {
              const errors = { ...previous.errors }; delete errors[symbol];
              return { ...previous, charts: { ...previous.charts, [symbol]: data }, errors };
            });
          } catch {
            update((previous) => ({ ...previous, errors: { ...previous.errors, [symbol]: "차트를 가져오지 못했습니다." } }));
          }
        }
      };
      try { await Promise.all(Array.from({ length: 4 }, worker)); }
      finally { running = false; }
    };
    void refresh();
    const timer = window.setInterval(() => void refresh(), refreshSeconds * 1000);
    const visible = () => { if (!document.hidden) void refresh(); };
    document.addEventListener("visibilitychange", visible);
    return () => {
      active = false; window.clearInterval(timer);
      document.removeEventListener("visibilitychange", visible);
      for (const controller of controllers) controller.abort();
    };
  }, [enabled, country, symbols, refreshSeconds, key]);
  const current = state?.key === key ? state : null;
  return { charts: current?.charts ?? {}, errors: current?.errors ?? {}, names: current?.names ?? {}, nameError: current?.nameError ?? null };
}
