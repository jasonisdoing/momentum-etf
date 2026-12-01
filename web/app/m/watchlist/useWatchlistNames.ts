"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { requestWatchlistJson } from "./refresh-queue";
import { loadStockNames, saveStockNames, validateStockNames, type StockNames } from "./watchlist-cache";

/** 목록에서도 이름이 필요하므로 차트·편집 데이터와 분리해 저장본을 즉시 사용한다. */
export function useWatchlistNames(country: string | null, symbols: string) {
  const cached = useMemo<{ names: StockNames; error: string | null }>(() => {
    if (!country) return { names: {}, error: null };
    try { return { names: loadStockNames(country), error: null }; }
    catch { return { names: {}, error: "저장된 종목명을 읽지 못했습니다." }; }
  }, [country]);
  const [state, setState] = useState<{ country: string; names: StockNames; error: string | null } | null>(null);
  const latest = useRef<{ country: string; names: StockNames } | null>(null);
  useEffect(() => {
    if (!country || !symbols) return;
    let active = true;
    const controller = new AbortController();
    void (async () => {
      try {
        const result = await requestWatchlistJson<{ names: StockNames }>(`/api/watchlists/names?${new URLSearchParams({ country, tickers: symbols })}`, controller.signal, 100000);
        validateStockNames(result.names);
        if (!active) return;
        const names = { ...cached.names, ...(latest.current?.country === country ? latest.current.names : {}), ...result.names };
        latest.current = { country, names };
        let error: string | null = null;
        try { saveStockNames(country, names); }
        catch { error = "이 브라우저에서 종목명을 저장하지 못했습니다."; }
        setState({ country, names, error });
      } catch {
        if (active) setState((previous) => ({ country, names: previous?.country === country ? previous.names : cached.names, error: "종목명을 갱신하지 못했습니다." }));
      }
    })();
    return () => { active = false; controller.abort(); };
  }, [country, symbols, cached]);
  return state?.country === country ? state : cached;
}
