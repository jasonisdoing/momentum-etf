"use client";

import { useEffect, useState } from "react";
import { isQuoteStale, loadQuoteCache, mergeWatchQuote, saveQuoteCache, type SavedQuotes, type WatchQuote } from "./quote-cache";

type QuoteState = { country: string; quotes: SavedQuotes; showExtended: boolean; errors: Record<string, string>; storageError: string | null };
const MAX_CONCURRENT_REQUESTS = 4;

/** 저장 시세를 먼저 표시하고 종목별 응답을 즉시 반영한다. 실패한 값은 마지막 성공 시각을 유지한다. */
export function useWatchlistQuotes(country: string | null, symbols: string, refreshSeconds: number | null, staleSeconds: number | null, initialShowExtended: boolean | null) {
  const [state, setState] = useState<QuoteState | null>(null);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!country || !symbols || refreshSeconds === null || staleSeconds === null || initialShowExtended === null) return;
    let active = true;
    let entries: SavedQuotes = {};
    let storageError: string | null = null;
    try { entries = loadQuoteCache(country); }
    catch { storageError = "저장된 시세를 불러오지 못했습니다. 새 시세를 조회합니다."; }
    let showExtended = initialShowExtended;
    const errors: Record<string, string> = {};
    const names = symbols.split(",");
    const queue: string[] = [];
    const queued = new Set<string>();
    const requests = new Map<string, AbortController>();
    const publish = () => {
      if (active) setState({ country, quotes: { ...entries }, showExtended, errors: { ...errors }, storageError });
    };
    publish();
    const load = async (symbol: string, controller: AbortController) => {
      const timeout = window.setTimeout(() => controller.abort(), 15000);
      try {
        const query = new URLSearchParams({ country, tickers: symbol, profile: "watchlist" });
        const response = await fetch(`/api/quotes?${query}`, { cache: "no-store", signal: controller.signal });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error ?? "시세 조회 실패");
        if (typeof result.show_extended !== "boolean") throw new Error("거래 세션 정보 누락");
        const quote = result.quotes?.[symbol] as WatchQuote | undefined;
        if (!quote || typeof quote.price !== "number" || !Number.isFinite(quote.price) || typeof quote.refresh_ok !== "boolean") throw new Error("시세 응답 누락");
        if (!active) return;
        showExtended = result.show_extended;
        entries[symbol] = mergeWatchQuote(entries[symbol], quote, Date.now());
        delete errors[symbol];
        try { saveQuoteCache(country, entries); storageError = null; }
        catch { storageError = "이 브라우저에서 시세를 저장할 수 없습니다."; }
      } catch (error) {
        if (active) errors[symbol] = controller.signal.aborted ? "조회 시간 초과" : error instanceof Error ? error.message : "시세 조회 실패";
      } finally {
        window.clearTimeout(timeout);
        requests.delete(symbol);
        publish();
        pump();
      }
    };
    const pump = () => {
      while (active && !document.hidden && queue.length > 0 && requests.size < MAX_CONCURRENT_REQUESTS) {
        const symbol = queue.shift()!;
        queued.delete(symbol);
        const controller = new AbortController();
        requests.set(symbol, controller);
        void load(symbol, controller);
      }
    };
    const refresh = () => {
      if (!active || document.hidden) return;
      for (const symbol of names) {
        if (!queued.has(symbol) && !requests.has(symbol)) { queue.push(symbol); queued.add(symbol); }
      }
      pump();
    };
    refresh();
    const timer = window.setInterval(refresh, refreshSeconds * 1000);
    const clock = window.setInterval(() => { if (!document.hidden) setNow(Date.now()); }, 1000);
    const visible = () => { if (!document.hidden) { setNow(Date.now()); refresh(); } };
    document.addEventListener("visibilitychange", visible);
    return () => {
      active = false;
      window.clearInterval(timer); window.clearInterval(clock);
      document.removeEventListener("visibilitychange", visible);
      for (const controller of requests.values()) controller.abort();
    };
  }, [country, symbols, refreshSeconds, staleSeconds, initialShowExtended]);
  const current = state?.country === country ? state : null;
  const quotes = current?.quotes ?? {};
  const staleSymbols = new Set(symbols.split(",").filter((symbol) => staleSeconds !== null && isQuoteStale(quotes[symbol], now, staleSeconds)));
  const failed = Object.entries(current?.errors ?? {});
  return { quotes, showExtended: current?.showExtended ?? initialShowExtended === true, staleSymbols,
    error: [current?.storageError, failed.length ? `시세 갱신 실패: ${failed.map(([symbol, message]) => `${symbol} (${message})`).join(", ")}` : null].filter(Boolean).join(" ") || null };
}
