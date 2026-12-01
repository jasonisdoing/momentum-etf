"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";

import { commitWatchlistChange, requestWatchlists, type PoolOption, type ReferenceItem, type WatchlistCountry, type StoredWatchlists, type Watchlist, type WatchStock } from "./watchlist-storage";
export type { WatchStock, WatchGroup, Watchlist } from "./watchlist-storage";

type WatchlistState = {
  lists: Watchlist[];
  changeLists: (update: (lists: Watchlist[]) => Watchlist[]) => Promise<boolean>;
  selectedId: string | null;
  setSelectedId: Dispatch<SetStateAction<string | null>>;
  countryOptions: WatchlistCountry[];
  refreshSeconds: number | null;
  staleSeconds: number | null;
  chartRefreshSeconds: number | null;
  referenceOptions: ReferenceItem[];
  poolOptions: Record<string, PoolOption[]>;
  loading: boolean;
  ready: boolean;
  saving: boolean;
  error: string | null;
  reload: () => Promise<void>;
};

const SELECTED_LIST_STORAGE_KEY = "momentum-etf:miniapp:selected-watchlist";

const WatchlistContext = createContext<WatchlistState | null>(null);

/** 모든 변경을 DB에 확정한 뒤 반영한다. 화면 메모리를 저장본으로 취급하지 않는다. */
export function WatchlistProvider({ children }: { children: ReactNode }) {
  const [lists, setLists] = useState<Watchlist[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [countryOptions, setCountryOptions] = useState<WatchlistCountry[]>([]);
  const [referenceOptions, setReferenceOptions] = useState<ReferenceItem[]>([]);
  const [poolOptions, setPoolOptions] = useState<Record<string, PoolOption[]>>({});
  const [chartRefreshSeconds, setChartRefreshSeconds] = useState<number | null>(null);
  const [staleSeconds, setStaleSeconds] = useState<number | null>(null);
  const [refreshSeconds, setRefreshSeconds] = useState<number | null>(null);
  const stored = useRef<StoredWatchlists | null>(null);
  const savingRef = useRef(false);
  const [loading, setLoading] = useState(true);
  const [ready, setReady] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const loadSequence = useRef(0);
  const reload = useCallback(async () => {
    const sequence = ++loadSequence.current;
    setLoading(true); setError(null);
    try {
      const data = await requestWatchlists("GET", null);
      if (sequence !== loadSequence.current) return;
      stored.current = data;
      setLists(data.lists); setCountryOptions(data.country_options); setRefreshSeconds(data.quote_refresh_seconds); setStaleSeconds(data.quote_stale_seconds); setChartRefreshSeconds(data.chart_refresh_seconds); setReferenceOptions(data.reference_options); setPoolOptions(data.pool_options);
      let savedId: string | null = null;
      try { savedId = window.localStorage.getItem(SELECTED_LIST_STORAGE_KEY); }
      catch { setError("이 브라우저에서 마지막 선택 목록을 불러올 수 없습니다."); }
      // 현재 선택을 우선하고, 재접속 때는 저장된 선택을 복원한다. 삭제된 목록은 첫 목록으로 이동한다.
      setSelectedId((current) => {
        const candidate = current ?? savedId;
        return data.lists.some((list) => list.id === candidate) ? candidate : (data.lists[0]?.id ?? null);
      });
      setReady(true);
    } catch (error) { if (sequence === loadSequence.current) setError(error instanceof Error ? error.message : "관심목록 조회 실패"); }
    finally { if (sequence === loadSequence.current) setLoading(false); }
  }, []);
  useEffect(() => { void reload(); return () => { loadSequence.current += 1; }; }, [reload]);
  useEffect(() => {
    if (!ready || loading || (selectedId !== null && !lists.some((list) => list.id === selectedId))) return;
    try {
      if (selectedId === null) window.localStorage.removeItem(SELECTED_LIST_STORAGE_KEY);
      else window.localStorage.setItem(SELECTED_LIST_STORAGE_KEY, selectedId);
    } catch { setError("이 브라우저에서 마지막 선택 목록을 저장할 수 없습니다."); }
  }, [selectedId, lists, ready, loading]);
  const changeLists = async (update: (lists: Watchlist[]) => Watchlist[]): Promise<boolean> => {
    if (stored.current === null || savingRef.current) {
      setError("목록을 읽거나 저장 중입니다. 잠시 후 다시 시도하세요.");
      return false;
    }
    savingRef.current = true;
    setSaving(true); setError(null);
    try {
      const data = await commitWatchlistChange(stored.current, update, requestWatchlists);
      stored.current = data;
      setLists(data.lists); setPoolOptions(data.pool_options);
      return true;
    } catch (error) {
      setError(error instanceof Error ? error.message : "관심목록 저장 실패");
      return false;
    } finally { savingRef.current = false; setSaving(false); }
  };
  useEffect(() => {
    const warn = (event: BeforeUnloadEvent) => { if (savingRef.current) { event.preventDefault(); event.returnValue = ""; } };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);
  return <WatchlistContext.Provider value={{ lists, changeLists, selectedId, setSelectedId, countryOptions, refreshSeconds, staleSeconds, chartRefreshSeconds, referenceOptions, poolOptions, loading, ready, saving, error, reload }}>{children}</WatchlistContext.Provider>;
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
