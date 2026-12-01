export type SymbolPriority = { current: readonly string[] };
const MAX_CONCURRENT_REQUESTS = 4;

/** 화면에 보이는 종목을 먼저 처리하되, 진행 중인 요청과 주기 내 요청은 중복시키지 않는다. */
export function createRefreshQueue(options: {
  symbols: string[]; intervalMs: number; priority: SymbolPriority;
  run: (symbol: string, signal: AbortSignal) => Promise<void>;
  onError: (symbol: string, error: unknown) => void;
}) {
  let active = true;
  const queue = new Set<string>();
  const requests = new Map<string, AbortController>();
  const attempted = new Map<string, number>();
  const order = new Map(options.symbols.map((symbol, index) => [symbol, index]));
  const pump = () => {
    if (!active || document.hidden) return;
    const visible = new Map(options.priority.current.map((symbol, index) => [symbol, index]));
    const rank = (symbol: string) => visible.get(symbol) ?? visible.size + order.get(symbol)!;
    const sorted = [...queue].sort((a, b) => rank(a) - rank(b));
    for (const symbol of sorted) {
      if (requests.size >= MAX_CONCURRENT_REQUESTS) break;
      queue.delete(symbol);
      const controller = new AbortController();
      requests.set(symbol, controller); attempted.set(symbol, Date.now());
      void options.run(symbol, controller.signal).catch((error) => {
        if (active) options.onError(symbol, error);
      }).finally(() => { requests.delete(symbol); pump(); });
    }
  };
  const enqueue = (symbols: readonly string[]) => {
    if (!active || document.hidden) return;
    for (const symbol of symbols) {
      const previous = attempted.get(symbol);
      if (order.has(symbol) && !requests.has(symbol) && (previous === undefined || Date.now() - previous >= options.intervalMs)) queue.add(symbol);
    }
    pump();
  };
  const refresh = () => enqueue(options.symbols);
  const prioritize = () => enqueue(options.priority.current);
  const visible = () => { if (!document.hidden) refresh(); };
  const timer = window.setInterval(refresh, options.intervalMs);
  document.addEventListener("visibilitychange", visible);
  return {
    refresh, prioritize,
    dispose: () => {
      active = false; queue.clear(); window.clearInterval(timer);
      document.removeEventListener("visibilitychange", visible);
      for (const controller of requests.values()) controller.abort();
    },
  };
}

/** 읽기 요청의 제한시간·취소·HTTP 오류 처리는 같은 경로를 사용한다. */
export async function requestWatchlistJson<T>(path: string, signal: AbortSignal, timeoutMs: number): Promise<T> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal.addEventListener("abort", abort, { once: true });
  if (signal.aborted) controller.abort();
  const timeout = window.setTimeout(abort, timeoutMs);
  try {
    const response = await fetch(path, { cache: "no-store", signal: controller.signal });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result?.error === "string" ? result.error : "조회 요청에 실패했습니다.");
    return result as T;
  } finally { window.clearTimeout(timeout); signal.removeEventListener("abort", abort); }
}
