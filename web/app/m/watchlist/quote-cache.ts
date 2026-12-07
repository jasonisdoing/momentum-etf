import type { AuPriceHistory } from "./au-quote-history";

export type WatchQuote = {
  price: number | null; change_pct: number | null;
  regular_change_pct?: number | null; extended_change_pct?: number | null; regular_change_pending?: boolean;
  hour_change_pct?: number | null;
  extended_source?: "futures";
  delay_label?: string | null; refresh_ok: boolean;
};
export type SavedWatchQuote = WatchQuote & { lastSuccessAt: number | null; auPriceHistory?: AuPriceHistory };
export type SavedQuotes = Record<string, SavedWatchQuote>;
const cacheKey = (country: string) => `momentum-etf:miniapp:quotes:v1:${country}`;

/** 이 캐시는 표시 전용이다. 주문과 전략 판단에는 전달하지 않는다. */
export function loadQuoteCache(country: string): SavedQuotes {
  const raw = window.localStorage.getItem(cacheKey(country));
  if (raw === null) return {};
  const entries: unknown = JSON.parse(raw);
  if (!entries || typeof entries !== "object" || Array.isArray(entries)) throw new Error("저장 시세 형식 오류");
  for (const entry of Object.values(entries)) {
    if (!entry || typeof entry !== "object" || typeof entry.price !== "number" || !Number.isFinite(entry.price)
      || typeof entry.refresh_ok !== "boolean" || (entry.lastSuccessAt !== null && (typeof entry.lastSuccessAt !== "number" || !Number.isFinite(entry.lastSuccessAt)))) {
      throw new Error("저장 시세 형식 오류");
    }
    const history = entry.auPriceHistory;
    if (history !== undefined && (!history || typeof history.day !== "string" || !Array.isArray(history.points)
      || history.points.some((point: unknown) => !point || typeof point !== "object"
        || !("at" in point) || typeof point.at !== "number" || !Number.isFinite(point.at)
        || !("price" in point) || typeof point.price !== "number" || !Number.isFinite(point.price) || point.price <= 0))) {
      throw new Error("저장 시세의 비교 기록 형식 오류");
    }
  }
  return entries as SavedQuotes;
}

export function saveQuoteCache(country: string, entries: SavedQuotes): void {
  window.localStorage.setItem(cacheKey(country), JSON.stringify(entries));
}

/** 값이 같아도 정상 응답이면 갱신 성공이다. 서버의 이전 캐시 재사용은 성공 시각을 바꾸지 않는다. */
export function mergeWatchQuote(previous: SavedWatchQuote | undefined, quote: WatchQuote, now: number): SavedWatchQuote {
  if (!quote.refresh_ok && previous) return { ...previous, refresh_ok: false };
  return { ...quote, lastSuccessAt: quote.refresh_ok ? now : null, auPriceHistory: previous?.auPriceHistory };
}

export function isQuoteStale(quote: SavedWatchQuote | undefined, now: number, staleSeconds: number): boolean {
  return quote !== undefined && (quote.lastSuccessAt === null || now - quote.lastSuccessAt > staleSeconds * 1000);
}
