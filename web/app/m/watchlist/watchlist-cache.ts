import { validateStoredWatchlists, type StoredWatchlists, type WatchStock } from "./watchlist-storage";

const SNAPSHOT_KEY = "momentum-etf:miniapp:watchlists:v2";
const nameKey = (country: string) => `momentum-etf:miniapp:names:v2:${country}`;
const marketCapKey = (country: string) => `momentum-etf:miniapp:market-cap:${country === "us" ? "v3" : "v2"}:${country}`;
export type StockNames = Record<string, string | null>;
export type CachedMarketCapList = { country: string; cachedAt: number; stocks: WatchStock[] };

/** 표시용 저장본은 서버의 최신 수정본으로 취급하지 않는다. */
export function loadWatchlistSnapshot(): StoredWatchlists | null {
  const raw = window.localStorage.getItem(SNAPSHOT_KEY);
  if (raw === null) return null;
  const data = JSON.parse(raw) as StoredWatchlists;
  validateStoredWatchlists(data);
  return data;
}

export function saveWatchlistSnapshot(data: StoredWatchlists): void {
  window.localStorage.setItem(SNAPSHOT_KEY, JSON.stringify(data));
}

export function validateStockNames(names: StockNames): void {
  if (!names || typeof names !== "object" || Array.isArray(names)
    || Object.values(names).some((name) => name !== null && typeof name !== "string")) throw new Error("종목명 응답 형식이 올바르지 않습니다.");
}

export function loadStockNames(country: string): StockNames {
  const raw = window.localStorage.getItem(nameKey(country));
  if (raw === null) return {};
  const names = JSON.parse(raw) as StockNames;
  validateStockNames(names);
  return names;
}

export function saveStockNames(country: string, names: StockNames): void {
  window.localStorage.setItem(nameKey(country), JSON.stringify(names));
}

export function validateMarketCapStocks(stocks: unknown): WatchStock[] {
  if (!Array.isArray(stocks) || stocks.some((stock) => !stock || typeof stock !== "object"
    || typeof (stock as WatchStock).id !== "string" || typeof (stock as WatchStock).symbol !== "string"
    || ((stock as WatchStock).name != null && typeof (stock as WatchStock).name !== "string"))) {
    throw new Error("시총 상위 목록 응답 형식이 올바르지 않습니다.");
  }
  return stocks as WatchStock[];
}

export function loadMarketCapCache(country: string): CachedMarketCapList | null {
  const raw = window.localStorage.getItem(marketCapKey(country));
  if (raw === null) return null;
  const entry = JSON.parse(raw) as CachedMarketCapList;
  if (!entry || typeof entry !== "object" || entry.country !== country
    || typeof entry.cachedAt !== "number" || !Number.isFinite(entry.cachedAt)) {
    throw new Error("저장된 시총 목록 형식이 올바르지 않습니다.");
  }
  validateMarketCapStocks(entry.stocks);
  return entry;
}

export function saveMarketCapCache(entry: CachedMarketCapList): void {
  window.localStorage.setItem(marketCapKey(entry.country), JSON.stringify(entry));
  if (entry.country === "us") window.localStorage.removeItem("momentum-etf:miniapp:market-cap:v2:us");
}

export function isMarketCapCacheFresh(entry: CachedMarketCapList | null, now: number, ttlSeconds: number): boolean {
  if (!entry || entry.stocks.length === 0) return false;
  return now - entry.cachedAt < ttlSeconds * 1000;
}
