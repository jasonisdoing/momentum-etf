"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";

import { commitWatchlistChange, requestWatchlists, type ReferenceItem, type WatchlistCountry, type StoredWatchlists, type Watchlist, type WatchStock } from "./watchlist-storage";
export type { WatchStock, WatchGroup, Watchlist } from "./watchlist-storage";

type WatchlistState = {
  lists: Watchlist[];
  changeLists: (update: (lists: Watchlist[]) => Watchlist[]) => Promise<boolean>;
  selectedId: string | null;
  setSelectedId: Dispatch<SetStateAction<string | null>>;
  countryOptions: WatchlistCountry[];
  refreshSeconds: number | null;
  referenceOptions: ReferenceItem[];
  loading: boolean;
  ready: boolean;
  saving: boolean;
  error: string | null;
  reload: () => Promise<void>;
};

const WatchlistContext = createContext<WatchlistState | null>(null);

/** 모든 변경을 DB에 확정한 뒤 반영한다. 화면 메모리를 저장본으로 취급하지 않는다. */
export function WatchlistProvider({ children }: { children: ReactNode }) {
  const [lists, setLists] = useState<Watchlist[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [countryOptions, setCountryOptions] = useState<WatchlistCountry[]>([]);
  const [referenceOptions, setReferenceOptions] = useState<ReferenceItem[]>([]);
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
      setLists(data.lists); setCountryOptions(data.country_options); setRefreshSeconds(data.quote_refresh_seconds); setReferenceOptions(data.reference_options);
      setSelectedId((current) => current === null ? (data.lists[0]?.id ?? null) : data.lists.some((list) => list.id === current) ? current : null);
      setReady(true);
    } catch (error) { if (sequence === loadSequence.current) setError(error instanceof Error ? error.message : "관심목록 조회 실패"); }
    finally { if (sequence === loadSequence.current) setLoading(false); }
  }, []);
  useEffect(() => { void reload(); return () => { loadSequence.current += 1; }; }, [reload]);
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
      setLists(data.lists);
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
  return <WatchlistContext.Provider value={{ lists, changeLists, selectedId, setSelectedId, countryOptions, refreshSeconds, referenceOptions, loading, ready, saving, error, reload }}>{children}</WatchlistContext.Provider>;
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
