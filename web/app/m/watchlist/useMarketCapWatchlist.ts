"use client";

import { useEffect, useMemo, useState } from "react";
import { requestWatchlistJson } from "./refresh-queue";
import {
  isMarketCapCacheFresh,
  loadMarketCapCache,
  saveMarketCapCache,
  validateMarketCapStocks,
  type CachedMarketCapList,
} from "./watchlist-cache";
import type { MarketCapTab, WatchStock } from "./watchlist-storage";

type MarketCapState = { country: string; stocks: WatchStock[]; loading: boolean; error: string | null };

/** 고정 시총 상위 목록을 24시간 로컬 캐시로 유지하고 만료 시에만 서버에서 새로 가져온다. */
export function useMarketCapWatchlist(tab: MarketCapTab | null, cacheSeconds: number | null) {
  const country = tab?.country ?? null;
  const cached = useMemo<{ entry: CachedMarketCapList | null; error: string | null }>(() => {
    if (!country) return { entry: null, error: null };
    try { return { entry: loadMarketCapCache(country), error: null }; }
    catch { return { entry: null, error: "저장된 시총 목록을 읽지 못했습니다." }; }
  }, [country]);
  const [state, setState] = useState<MarketCapState | null>(null);

  useEffect(() => {
    if (!tab || cacheSeconds === null) return;
    if (isMarketCapCacheFresh(cached.entry, Date.now(), cacheSeconds)) {
      setState({ country: tab.country, stocks: cached.entry!.stocks, loading: false, error: cached.error });
      return;
    }

    let active = true;
    const controller = new AbortController();
    setState({ country: tab.country, stocks: cached.entry?.stocks ?? [], loading: true, error: cached.error });
    void (async () => {
      try {
        const query = new URLSearchParams({ country: tab.country });
        const result = await requestWatchlistJson<{ country: string; stocks: WatchStock[] }>(
          `/api/watchlists/market-cap?${query}`,
          controller.signal,
          30000,
        );
        if (result.country !== tab.country) throw new Error("시총 목록 국가가 일치하지 않습니다.");
        const stocks = validateMarketCapStocks(result.stocks);
        if (!active) return;
        let storageError: string | null = null;
        try { saveMarketCapCache({ country: tab.country, cachedAt: Date.now(), stocks }); }
        catch { storageError = "이 브라우저에서 시총 목록을 저장하지 못했습니다."; }
        setState({ country: tab.country, stocks, loading: false, error: storageError });
      } catch (error) {
        if (!active) return;
        setState((previous) => ({
          country: tab.country,
          stocks: previous?.country === tab.country ? previous.stocks : (cached.entry?.stocks ?? []),
          loading: false,
          error: error instanceof Error ? error.message : "시총 상위 목록을 불러오지 못했습니다.",
        }));
      }
    })();
    return () => { active = false; controller.abort(); };
  }, [tab, cacheSeconds, cached]);

  if (!country) return { stocks: [] as WatchStock[], loading: false, error: null as string | null };
  if (state?.country === country) return { stocks: state.stocks, loading: state.loading, error: state.error };
  return { stocks: cached.entry?.stocks ?? [], loading: false, error: cached.error };
}
