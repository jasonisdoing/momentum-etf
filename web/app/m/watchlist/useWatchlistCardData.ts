"use client";

import { useEffect, useRef, useState } from "react";
import { loadChartCache, saveChartCache, validateCardChart, type CardChart, type SavedChart } from "./chart-cache";
import { createRefreshQueue, requestWatchlistJson, type SymbolPriority } from "./refresh-queue";

type ChartState = { key: string; entries: Record<string, SavedChart>; errors: Record<string, string>; storageError: string | null };

/** 차트는 IndexedDB 저장본을 먼저 복원하고 보이는 종목부터 독립 갱신한다. */
export function useWatchlistCardData(country: string | null, symbols: string, enabled: boolean, refreshSeconds: number | null, priority: SymbolPriority, visibleKey: string) {
  const [state, setState] = useState<ChartState | null>(null);
  const queueRef = useRef<ReturnType<typeof createRefreshQueue> | null>(null);
  const key = JSON.stringify([country, symbols]);
  useEffect(() => {
    if (!enabled || !country || !symbols || refreshSeconds === null) return;
    let active = true;
    const update = (change: (previous: ChartState) => ChartState) => {
      if (active) setState((previous) => change(previous?.key === key ? previous : { key, entries: {}, errors: {}, storageError: null }));
    };
    void loadChartCache(country, symbols.split(",")).then((saved) => update((previous) => {
      const entries = { ...previous.entries };
      for (const [symbol, entry] of Object.entries(saved)) {
        if (!entries[symbol] || entries[symbol].savedAt < entry.savedAt) entries[symbol] = entry;
      }
      return { ...previous, entries };
    })).catch(() => update((previous) => ({ ...previous, storageError: "저장된 차트를 읽지 못했습니다." })));
    const queue = createRefreshQueue({
      symbols: symbols.split(","), intervalMs: refreshSeconds * 1000, priority,
      run: async (symbol, signal) => {
        const chart = await requestWatchlistJson<CardChart>(`/api/watchlists/chart?${new URLSearchParams({ country, ticker: symbol })}`, signal, 15000);
        validateCardChart(chart);
        if (!active) return;
        const saved = { id: `${country}:${symbol}`, chart, savedAt: Date.now() };
        update((previous) => {
          const errors = { ...previous.errors }; delete errors[symbol];
          return { ...previous, entries: { ...previous.entries, [symbol]: saved }, errors };
        });
        void saveChartCache(saved).catch(() => update((previous) => ({ ...previous, storageError: "차트를 이 브라우저에 저장하지 못했습니다." })));
      },
      onError: (symbol) => update((previous) => ({ ...previous, errors: { ...previous.errors, [symbol]: "차트를 가져오지 못했습니다." } })),
    });
    queueRef.current = queue; queue.refresh();
    return () => { active = false; queue.dispose(); if (queueRef.current === queue) queueRef.current = null; };
  }, [enabled, country, symbols, refreshSeconds, key, priority]);
  useEffect(() => { queueRef.current?.prioritize(); }, [visibleKey]);
  const current = state?.key === key ? state : null;
  const charts = Object.fromEntries(Object.entries(current?.entries ?? {}).map(([symbol, entry]) => [symbol, entry.chart]));
  return { charts, errors: current?.errors ?? {}, storageError: current?.storageError ?? null };
}
