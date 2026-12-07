type PricePoint = { at: number; price: number };
export type AuPriceHistory = { day: string; points: PricePoint[] };
type ChangeInput = { symbol: string; current: PricePoint; history: AuPriceHistory };

const MINUTE_MS = 60_000;
const SAMPLE_MINUTES = 5;
const HOUR_MINUTES = 60;
const TENTH_HOUR_MINUTES = HOUR_MINUTES / 10;
const SAMPLE_MS = SAMPLE_MINUTES * MINUTE_MS;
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
export function compareAuPrices(rows: ChangeInput[]): { label: string | null; changes: Map<string, number> } {
  const byDuration = new Map<number, Map<string, number>>();
  for (const { symbol, current, history } of rows) {
    if (history.day !== SYDNEY_DATE.format(current.at)) continue;
    const closestByDuration = new Map<number, { distance: number; change: number }>();
    for (const point of history.points) {
      const elapsed = (current.at - point.at) / MINUTE_MS;
      if (elapsed < SAMPLE_MINUTES) continue;
      const hourBucket = Math.round(elapsed / TENTH_HOUR_MINUTES) * TENTH_HOUR_MINUTES;
      const minutes = hourBucket >= HOUR_MINUTES
        ? hourBucket
        : Math.round(elapsed / SAMPLE_MINUTES) * SAMPLE_MINUTES;
      const distance = Math.abs(elapsed - minutes);
      const existing = closestByDuration.get(minutes);
      if (!existing || distance < existing.distance) {
        closestByDuration.set(minutes, { distance, change: (current.price / point.price - 1) * 100 });
      }
    }
    for (const [minutes, { change }] of closestByDuration) {
      const changes = byDuration.get(minutes) ?? new Map<string, number>();
      changes.set(symbol, change);
      byDuration.set(minutes, changes);
    }
  }
  const hourDurations = [...byDuration].filter(([minutes]) => minutes >= HOUR_MINUTES);
  const durations = hourDurations.length
    ? hourDurations.sort(([left], [right]) => left - right)
    : [...byDuration].sort(([left], [right]) => right - left);
  // 시 단위가 없으면 과반이 함께 계산할 수 있는 가장 긴 분 단위를 우선한다.
  const chosen = durations.find(([, changes]) => changes.size > rows.length / 2)
    ?? durations.sort(([, left], [, right]) => right.size - left.size)[0];
  if (!chosen) return { label: null, changes: new Map() };
  const [minutes, changes] = chosen;
  return { label: minutes >= HOUR_MINUTES ? `${minutes / HOUR_MINUTES}시간%` : `${minutes}분%`, changes };
}
