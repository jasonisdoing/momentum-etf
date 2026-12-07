type PricePoint = { at: number; price: number };
export type AuPriceHistory = { day: string; points: PricePoint[] };
type ChangeInput = { symbol: string; current: PricePoint; history: AuPriceHistory };

const HOUR_MS = 60 * 60 * 1000;
const SAMPLE_MS = 5 * 60 * 1000;
const SYDNEY_DATE = new Intl.DateTimeFormat("en-CA", { timeZone: "Australia/Sydney" });

export function recordAuPrice(previous: AuPriceHistory | undefined, current: PricePoint): AuPriceHistory {
  const day = SYDNEY_DATE.format(current.at);
  if (previous?.day !== day) return { day, points: [current] };
  // 앱을 계속 열어둬도 5분 구간당 첫 관측값 하나만 보관한다.
  const last = previous.points.at(-1);
  if (last && Math.floor(last.at / SAMPLE_MS) >= Math.floor(current.at / SAMPLE_MS)) return previous;
  return { day, points: [...previous.points, current] };
}

/** 행마다 가능한 비교 시간을 먼저 구한 뒤 목록 전체에 적용할 시간 하나만 고른다. */
export function compareAuPrices(rows: ChangeInput[]): { hours: number | null; changes: Map<string, number> } {
  const byDuration = new Map<number, Map<string, number>>();
  for (const { symbol, current, history } of rows) {
    if (history.day !== SYDNEY_DATE.format(current.at)) continue;
    const closestByDuration = new Map<number, { distance: number; change: number }>();
    for (const point of history.points) {
      const elapsed = (current.at - point.at) / HOUR_MS;
      // 0.1시간 단위로 반올림했을 때 최소 1시간인 관측값을 사용한다.
      const tenths = Math.round(elapsed * 10);
      if (tenths < 10) continue;
      const distance = Math.abs(elapsed * 10 - tenths);
      const existing = closestByDuration.get(tenths);
      if (!existing || distance < existing.distance) {
        closestByDuration.set(tenths, { distance, change: (current.price / point.price - 1) * 100 });
      }
    }
    for (const [tenths, { change }] of closestByDuration) {
      const changes = byDuration.get(tenths) ?? new Map<string, number>();
      changes.set(symbol, change);
      byDuration.set(tenths, changes);
    }
  }
  const durations = [...byDuration].sort(([left], [right]) => left - right);
  // 과반이 함께 계산할 수 있으면 1시간에 가까운 쪽을 우선한다.
  const chosen = durations.find(([, changes]) => changes.size > rows.length / 2)
    ?? durations.sort(([, left], [, right]) => right.size - left.size)[0];
  return chosen ? { hours: chosen[0] / 10, changes: chosen[1] } : { hours: null, changes: new Map() };
}
