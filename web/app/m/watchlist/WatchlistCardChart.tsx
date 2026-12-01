"use client";

import { useId } from "react";
import type { CardChart, ChartPoint } from "./useWatchlistCardData";
import styles from "./watchlist.module.css";

/** 기존 TrendSparkline은 연도별 막대 전용이므로 장중 시간축 선·면적은 별도로 그린다. */
export function chartGeometry(points: ChartPoint[]) {
  const width = 240, height = 72, padding = 4;
  const min = Math.min(...points.map((point) => point.value));
  const max = Math.max(...points.map((point) => point.value));
  const first = points[0].time, last = points[points.length - 1].time;
  const coordinates = points.map((point) => ({
    x: first === last ? width / 2 : padding + (point.time - first) / (last - first) * (width - padding * 2),
    y: min === max ? height / 2 : padding + (max - point.value) / (max - min) * (height - padding * 2),
  }));
  const line = coordinates.map((point, index) => `${index ? "L" : "M"}${point.x},${point.y}`).join(" ");
  return { coordinates, line, area: `${line} L${coordinates[coordinates.length - 1].x},${height} L${coordinates[0].x},${height} Z` };
}

export function WatchlistCardChart({ chart, error, label }: { chart: CardChart | undefined; error: string | undefined; label: string }) {
  const gradient = `watch-chart-${useId().replace(/:/g, "")}`;
  if (!chart) return <div className={styles.cardChart}><span role={error ? "status" : undefined}>{error ?? "차트 조회 중"}</span></div>;
  const geometry = chartGeometry(chart.points);
  return <div className={styles.cardChart}>
    <svg viewBox="0 0 240 72" preserveAspectRatio="none" role="img" aria-label={`${label} ${chart.trading_date} ${chart.window === "24h" ? "최근 24시간" : "장중"} 가격 흐름`}>
      <defs><linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="currentColor" stopOpacity="0.25" /><stop offset="100%" stopColor="currentColor" stopOpacity="0" /></linearGradient></defs>
      <path d={geometry.area} fill={`url(#${gradient})`} />
      <path d={geometry.line} fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
      {chart.points.length === 1 ? <circle cx={geometry.coordinates[0].x} cy={geometry.coordinates[0].y} r="3" fill="currentColor" /> : null}
    </svg>
    <small>{chart.window === "24h" ? "24시간 · " : ""}{chart.trading_date.slice(5).replace("-", "/")} · {chart.interval_minutes}분봉{error ? " · 갱신 지연" : ""}</small>
  </div>;
}
