"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { compareAuPrices, recordAuPrice } from "./au-quote-history";
import { isQuoteStale, loadQuoteCache, mergeWatchQuote, saveQuoteCache, type SavedQuotes, type WatchQuote } from "./quote-cache";
import { createRefreshQueue, requestWatchlistJson, type SymbolPriority } from "./refresh-queue";

type QuoteState = { country: string; quotes: SavedQuotes; showExtended: boolean; showHourChange: boolean; auRegular: boolean; errors: Record<string, string>; storageError: string | null };

/** 저장 시세를 즉시 표시하고, 현재 보이는 종목부터 갱신한다. */
export function useWatchlistQuotes(country: string | null, symbols: string, refreshSeconds: number | null, staleSeconds: number | null, initialShowExtended: boolean | null, priority: SymbolPriority, visibleKey: string, isFixedList: boolean, requestHourChange: boolean) {
  const cached = useMemo<{ entries: SavedQuotes; error: string | null }>(() => {
    if (!country) return { entries: {}, error: null };
    try { return { entries: loadQuoteCache(country), error: null }; }
    catch { return { entries: {}, error: "저장된 시세를 읽지 못했습니다." }; }
  }, [country]);
  const [state, setState] = useState<QuoteState | null>(null);
  const latest = useRef<QuoteState | null>(null);
  const queueRef = useRef<ReturnType<typeof createRefreshQueue> | null>(null);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!country || !symbols || refreshSeconds === null || staleSeconds === null || initialShowExtended === null) return;
    let active = true;
    const entries: SavedQuotes = { ...cached.entries, ...(latest.current?.country === country ? latest.current.quotes : {}) };
    let storageError = cached.error;
    let showExtended = initialShowExtended;
    let showHourChange = false;
    let auRegular = false;
    const errors: Record<string, string> = {};
    const publish = () => {
      if (!active) return;
      const next = { country, quotes: { ...entries }, showExtended, showHourChange, auRegular, errors: { ...errors }, storageError };
      latest.current = next; setState(next);
    };
    publish();
    const queue = createRefreshQueue({
      symbols: symbols.split(","), intervalMs: refreshSeconds * 1000, priority,
      run: async (symbol, signal) => {
        const query = new URLSearchParams({ country, tickers: symbol, profile: isFixedList ? "market-cap" : "watchlist" });
        if (requestHourChange) query.set("hour_change", "true");
        const result = await requestWatchlistJson<{ session: string; show_extended: boolean; show_hour_change: boolean; quotes: Record<string, WatchQuote> }>(`/api/quotes?${query}`, signal, 15000);
        if (typeof result.show_extended !== "boolean") throw new Error("거래 세션 정보 누락");
        if (requestHourChange && typeof result.show_hour_change !== "boolean") throw new Error("1시간 변동률의 표시 정보 누락");
        if (!active) return;
        showExtended = result.show_extended;
        showHourChange = result.show_hour_change === true;
        auRegular = country === "au" && result.session === "regular";
        const quote = result.quotes?.[symbol];
        if (!quote || typeof quote.price !== "number" || !Number.isFinite(quote.price) || typeof quote.refresh_ok !== "boolean") throw new Error("시세 응답 누락");
        const receivedAt = Date.now();
        const saved = mergeWatchQuote(entries[symbol], quote, receivedAt);
        if (auRegular && quote.refresh_ok && quote.price > 0) {
          saved.auPriceHistory = recordAuPrice(saved.auPriceHistory, { at: receivedAt, price: quote.price });
        }
        entries[symbol] = saved;
        delete errors[symbol];
        try { saveQuoteCache(country, entries); storageError = null; }
        catch { storageError = "이 브라우저에서 시세를 저장할 수 없습니다."; }
        publish();
      },
      onError: (symbol, error) => {
        errors[symbol] = error instanceof Error ? error.message : "시세 조회 실패";
        publish();
      },
    });
    queueRef.current = queue; queue.refresh();
    const clock = window.setInterval(() => { if (!document.hidden) setNow(Date.now()); }, 1000);
    const visible = () => { if (!document.hidden) setNow(Date.now()); };
    document.addEventListener("visibilitychange", visible);
    return () => {
      active = false; queue.dispose(); window.clearInterval(clock);
      document.removeEventListener("visibilitychange", visible);
      if (queueRef.current === queue) queueRef.current = null;
    };
  }, [country, symbols, refreshSeconds, staleSeconds, initialShowExtended, cached, priority, isFixedList, requestHourChange]);
  useEffect(() => { queueRef.current?.prioritize(); }, [visibleKey]);
  const current = state?.country === country ? state : null;
  const quotes = current?.quotes ?? cached.entries;
  const selectedSymbols = symbols.split(",");
  const staleSymbols = new Set(selectedSymbols.filter((symbol) => staleSeconds !== null && isQuoteStale(quotes[symbol], now, staleSeconds)));
  const auChange = current?.auRegular ? compareAuPrices(selectedSymbols.flatMap((symbol) => {
    const quote = quotes[symbol];
    if (!quote?.auPriceHistory || !quote.refresh_ok || quote.lastSuccessAt == null || quote.price == null || staleSymbols.has(symbol)) return [];
    return [{ symbol, current: { at: quote.lastSuccessAt, price: quote.price }, history: quote.auPriceHistory }];
  })) : null;
  const failed = Object.entries(current?.errors ?? {});
  return { quotes, showExtended: current?.showExtended ?? initialShowExtended === true, showHourChange: requestHourChange && current?.showHourChange === true, auChange, staleSymbols,
    error: [current?.storageError ?? cached.error, failed.length ? `시세 갱신 실패 ${failed.length}개 · ${failed[0][0]}: ${failed[0][1]}` : null].filter(Boolean).join(" ") || null };
}
