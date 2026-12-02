import type { ReferencePriceUnit } from "@/lib/price-format";

export type WatchStock = { id: string; symbol: string; name?: string | null };
export type WatchGroup = { id: string; name: string; stocks: WatchStock[] };
export type Watchlist = { id: string; name: string; country: string; stocks: WatchStock[]; groups: WatchGroup[] };
export type ReferenceItem = { symbol: string; name: string; price_unit: ReferencePriceUnit; charts_supported: boolean };
export type PoolOption = { ticker: string; name: string };
export type WatchlistCountry = {
  value: string; label: string; emoji: string; input_label: string; placeholder: string;
  show_extended: boolean; charts_supported: boolean; use_pool: boolean;
  quote_refresh_seconds: number; quote_stale_seconds: number;
};
export type MarketCapTab = { id: string; name: string; country: string; limit: number };
export type StoredWatchlists = {
  lists: Watchlist[]; revision: number; country_options: WatchlistCountry[];
  chart_refresh_seconds: number;
  reference_options: ReferenceItem[];
  market_cap_tabs: MarketCapTab[];
  market_cap_cache_seconds: number;
};
type Payload = { lists: Watchlist[]; revision: number } | null;
export type WatchlistRequest = (method: "GET" | "PUT", payload: Payload) => Promise<StoredWatchlists>;

/** 서버 응답과 표시용 스냅샷은 같은 구조 검증을 통과해야 한다. */
export function validateStoredWatchlists(result: StoredWatchlists): void {
  const validStocks = (rows: unknown) => Array.isArray(rows) && rows.every((stock) => stock && typeof stock.id === "string" && typeof stock.symbol === "string");
  if (!result || typeof result !== "object" || !Number.isInteger(result.chart_refresh_seconds) || result.chart_refresh_seconds <= 0 || !Number.isInteger(result.market_cap_cache_seconds) || result.market_cap_cache_seconds <= 0 || !Array.isArray(result.reference_options) || !Array.isArray(result.market_cap_tabs) || !Array.isArray(result.lists) || !Number.isInteger(result.revision) || !Array.isArray(result.country_options) || result.country_options.length === 0 || result.country_options.some((option: WatchlistCountry) => !option || typeof option.value !== "string" || typeof option.show_extended !== "boolean" || typeof option.charts_supported !== "boolean" || typeof option.use_pool !== "boolean" || !Number.isInteger(option.quote_refresh_seconds) || option.quote_refresh_seconds <= 0 || !Number.isInteger(option.quote_stale_seconds) || option.quote_stale_seconds <= 0) || result.market_cap_tabs.some((tab: MarketCapTab) => !tab || typeof tab.id !== "string" || typeof tab.name !== "string" || typeof tab.country !== "string" || !Number.isInteger(tab.limit) || tab.limit <= 0 || !result.country_options.some((option: WatchlistCountry) => option.value === tab.country)) || result.lists.some((list: Watchlist) => !list || typeof list.id !== "string" || typeof list.name !== "string" || !validStocks(list.stocks)
      || !Array.isArray(list.groups) || list.groups.some((group) => !group || typeof group.id !== "string" || typeof group.name !== "string" || !validStocks(group.stocks))
      || !result.country_options.some((option: WatchlistCountry) => option.value === list.country))) {
    throw new Error("관심목록 응답 형식이 올바르지 않습니다.");
  }
}

export async function requestWatchlists(method: "GET" | "PUT", payload: Payload): Promise<StoredWatchlists> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch("/api/watchlists", {
      method, cache: "no-store", signal: controller.signal,
      ...(payload ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) } : {}),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ?? "관심목록 요청에 실패했습니다.");
    validateStoredWatchlists(result);
    return result;
  } catch (error) {
    if (controller.signal.aborted) throw new Error("관심목록 요청 시간이 초과됐습니다. 다시 시도하세요.");
    throw error;
  } finally { clearTimeout(timeout); }
}

function signature(lists: Watchlist[]): string {
  return JSON.stringify(lists.map((list) => [list.id, list.name, list.country, list.stocks.map((stock) => [stock.id, stock.symbol]),
    list.groups.map((group) => [group.id, group.name, group.stocks.map((stock) => [stock.id, stock.symbol])])]));
}

/** 저장 요청은 한 번만 보낸다. 응답을 잃었으면 저장본과 대조한 뒤 성공 여부를 확정한다. */
export async function commitWatchlistChange(
  current: StoredWatchlists,
  update: (lists: Watchlist[]) => Watchlist[],
  request: WatchlistRequest,
): Promise<StoredWatchlists> {
  const lists = update(structuredClone(current.lists));
  try {
    return await request("PUT", { lists, revision: current.revision });
  } catch (saveError) {
    let stored: StoredWatchlists;
    try { stored = await request("GET", null); }
    catch { throw saveError; }
    if (stored.revision === current.revision + 1 && signature(stored.lists) === signature(lists)) return stored;
    throw saveError;
  }
}
