export type ChartPoint = { time: number; value: number };
export type CardChart = { points: ChartPoint[]; trading_date: string; interval_minutes: number; window: "session" | "24h" };
export type SavedChart = { id: string; chart: CardChart; savedAt: number };
let database: Promise<IDBDatabase> | null = null;

export function validateCardChart(chart: CardChart): void {
  if (!chart || !Array.isArray(chart.points) || chart.points.length === 0 || typeof chart.trading_date !== "string"
    || (chart.window !== "session" && chart.window !== "24h") || !Number.isInteger(chart.interval_minutes)
    || chart.points.some((point) => !point || !Number.isFinite(point.time) || !Number.isFinite(point.value))) throw new Error("차트 응답 형식이 올바르지 않습니다.");
}

function openDatabase(): Promise<IDBDatabase> {
  if (database) return database;
  database = new Promise((resolve, reject) => {
    const request = window.indexedDB.open("momentum-etf-miniapp", 1);
    request.onupgradeneeded = () => { request.result.createObjectStore("charts", { keyPath: "id" }); };
    request.onerror = () => { database = null; reject(new Error("차트 저장소를 열 수 없습니다.")); };
    request.onblocked = () => { database = null; reject(new Error("차트 저장소가 다른 화면에서 사용 중입니다.")); };
    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => { db.close(); database = null; };
      resolve(db);
    };
  });
  return database;
}

export async function loadChartCache(country: string, symbols: string[]): Promise<Record<string, SavedChart>> {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction("charts", "readonly");
    const entries: Record<string, SavedChart> = {};
    let invalid = false;
    for (const symbol of symbols) {
      const request = transaction.objectStore("charts").get(`${country}:${symbol}`);
      request.onsuccess = () => {
        const saved = request.result as SavedChart | undefined;
        if (saved === undefined) return;
        try {
          validateCardChart(saved.chart);
          if (saved.id !== `${country}:${symbol}` || !Number.isFinite(saved.savedAt)) throw new Error("차트 저장 형식 오류");
          entries[symbol] = saved;
        } catch { invalid = true; }
      };
    }
    transaction.oncomplete = () => invalid ? reject(new Error("저장된 차트 형식이 올바르지 않습니다.")) : resolve(entries);
    transaction.onerror = () => reject(new Error("저장된 차트를 읽지 못했습니다."));
    transaction.onabort = () => reject(new Error("차트 읽기가 중단됐습니다."));
  });
}

export async function saveChartCache(saved: SavedChart): Promise<void> {
  const db = await openDatabase();
  await new Promise<void>((resolve, reject) => {
    const transaction = db.transaction("charts", "readwrite");
    transaction.objectStore("charts").put(saved);
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(new Error("차트를 저장하지 못했습니다."));
    transaction.onabort = () => reject(new Error("차트 저장이 중단됐습니다."));
  });
}
