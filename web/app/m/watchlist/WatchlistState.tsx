"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";

export type WatchStock = { id: string; symbol: string };
export type WatchGroup = { id: string; name: string; stocks: WatchStock[] };
export type Watchlist = { id: string; name: string; stocks: WatchStock[]; groups: WatchGroup[] };
type WatchlistState = {
  lists: Watchlist[];
  setLists: Dispatch<SetStateAction<Watchlist[]>>;
  selectedId: string | null;
  setSelectedId: Dispatch<SetStateAction<string | null>>;
  country: string | null;
  refreshSeconds: number | null;
  loading: boolean;
  ready: boolean;
  saving: boolean;
  dirty: boolean;
  error: string | null;
  save: () => Promise<void>;
  reload: () => Promise<void>;
};

const WatchlistContext = createContext<WatchlistState | null>(null);

type StoredWatchlists = { lists: Watchlist[]; revision: number; country: string; quote_refresh_seconds: number };

async function request(method: "GET" | "PUT", payload: { lists: Watchlist[]; revision: number } | null): Promise<StoredWatchlists> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch("/api/watchlists", {
      method, cache: "no-store", signal: controller.signal,
      ...(payload ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) } : {}),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ?? "관심목록 요청에 실패했습니다.");
    if (!Array.isArray(result.lists) || !Number.isInteger(result.revision) || typeof result.country !== "string" || !Number.isInteger(result.quote_refresh_seconds) || result.quote_refresh_seconds <= 0) {
      throw new Error("관심목록 응답 형식이 올바르지 않습니다.");
    }
    return result;
  } catch (error) {
    if (controller.signal.aborted) throw new Error("관심목록 요청 시간이 초과됐습니다. 다시 시도하세요.");
    throw error;
  } finally { clearTimeout(timeout); }
}

/** DB 저장본과 편집본을 구분하고 동시 편집 시 이전 버전을 덮어쓰지 않는다. */
export function WatchlistProvider({ children }: { children: ReactNode }) {
  const [lists, setLists] = useState<Watchlist[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [country, setCountry] = useState<string | null>(null);
  const [refreshSeconds, setRefreshSeconds] = useState<number | null>(null);
  const [revision, setRevision] = useState<number | null>(null);
  const [saved, setSaved] = useState("[]");
  const [loading, setLoading] = useState(true);
  const [ready, setReady] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const loadSequence = useRef(0);
  const reload = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true); setError(null);
    try {
      const data = await request("GET", null);
      if (sequence !== loadSequence.current) return;
      setLists(data.lists); setRevision(data.revision); setCountry(data.country); setRefreshSeconds(data.quote_refresh_seconds);
      setSaved(JSON.stringify(data.lists));
      setSelectedId((current) => data.lists.some((list) => list.id === current) ? current : (data.lists[0]?.id ?? null));
      setReady(true);
    } catch (error) { if (sequence === loadSequence.current) setError(error instanceof Error ? error.message : "관심목록 조회 실패"); }
    finally { if (sequence === loadSequence.current) setLoading(false); }
  }, []);
  useEffect(() => { void reload(); return () => { loadSequence.current += 1; }; }, [reload]);
  const save = async () => {
    if (revision === null || saving) return;
    setSaving(true); setError(null);
    try {
      const data = await request("PUT", { lists, revision });
      setLists(data.lists); setRevision(data.revision); setSaved(JSON.stringify(data.lists));
    } catch (error) { setError(error instanceof Error ? error.message : "관심목록 저장 실패"); }
    finally { setSaving(false); }
  };
  return <WatchlistContext.Provider value={{ lists, setLists, selectedId, setSelectedId, country, refreshSeconds, loading, ready, saving,
    dirty: JSON.stringify(lists) !== saved, error, save, reload }}>{children}</WatchlistContext.Provider>;
}

export function useWatchlists() {
  const value = useContext(WatchlistContext);
  if (!value) throw new Error("관심목록 상태는 미니앱 안에서만 사용할 수 있습니다.");
  return value;
}

/** 목록·그룹·종목의 순서를 같은 방식으로 이동한다. */
export function moveItem<T>(items: T[], index: number, direction: -1 | 1): T[] {
  const destination = index + direction;
  if (index < 0 || index >= items.length || destination < 0 || destination >= items.length) return items;
  const result = [...items];
  [result[index], result[destination]] = [result[destination], result[index]];
  return result;
}

export function updateStocks(list: Watchlist, groupId: string | null, update: (stocks: WatchStock[]) => WatchStock[]): Watchlist {
  if (groupId === null) return { ...list, stocks: update(list.stocks) };
  if (!list.groups.some((group) => group.id === groupId)) throw new Error("선택한 소그룹이 없습니다.");
  return { ...list, groups: list.groups.map((group) => group.id === groupId ? { ...group, stocks: update(group.stocks) } : group) };
}
