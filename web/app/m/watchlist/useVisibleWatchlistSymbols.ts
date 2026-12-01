"use client";

import { useEffect, useRef, useState, type RefObject } from "react";

/** 스크롤 영역 안의 실제 행·카드를 측정해 가격·차트가 같은 우선순위를 공유한다. */
export function useVisibleWatchlistSymbols(container: RefObject<HTMLDivElement | null>, layoutKey: string) {
  const priority = useRef<readonly string[]>([]);
  const [visibleKey, setVisibleKey] = useState("");
  useEffect(() => {
    const element = container.current;
    const root = element?.closest("main");
    if (!element || !root) { priority.current = []; return; }
    const nodes = [...element.querySelectorAll<HTMLElement>("[data-watch-symbol]")];
    const measure = () => {
      const viewport = root.getBoundingClientRect();
      const symbols = nodes.filter((node) => {
        const bounds = node.getBoundingClientRect();
        return bounds.height > 0 && bounds.bottom > viewport.top && bounds.top < viewport.bottom;
      }).map((node) => node.dataset.watchSymbol!);
      priority.current = symbols;
      setVisibleKey(symbols.join(","));
    };
    measure();
    const observer = new IntersectionObserver(measure, { root, threshold: 0 });
    for (const node of nodes) observer.observe(node);
    document.addEventListener("visibilitychange", measure);
    return () => { observer.disconnect(); document.removeEventListener("visibilitychange", measure); };
  }, [container, layoutKey]);
  return { priority, visibleKey };
}
