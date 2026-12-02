import { validateStoredWatchlists, type StoredWatchlists } from "./watchlist-storage";

const SNAPSHOT_KEY = "momentum-etf:miniapp:watchlists:v1";
const nameKey = (country: string) => `momentum-etf:miniapp:names:v2:${country}`;
export type StockNames = Record<string, string | null>;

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
