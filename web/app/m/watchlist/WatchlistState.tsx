"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";

import { commitWatchlistChange, requestWatchlists, type MarketCapTab, type PoolOption, type ReferenceItem, type WatchlistCountry, type StoredWatchlists, type Watchlist, type WatchStock } from "./watchlist-storage";
import { requestWatchlistJson } from "./refresh-queue";
import { loadWatchlistSnapshot, saveWatchlistSnapshot } from "./watchlist-cache";
export type { WatchStock, WatchGroup, Watchlist } from "./watchlist-storage";

type WatchlistState = {
  lists: Watchlist[];
  marketCapTabs: MarketCapTab[];
  marketCapCacheSeconds: number | null;
  changeLists: (update: (lists: Watchlist[]) => Watchlist[]) => Promise<boolean>;
  selectedId: string | null;
  setSelectedId: Dispatch<SetStateAction<string | null>>;
  countryOptions: WatchlistCountry[];
  chartRefreshSeconds: number | null;
  referenceOptions: ReferenceItem[];
  poolOptions: Record<string, PoolOption[]>;
  verified: boolean;
  editorLoading: boolean;
  editorError: string | null;
  loadEditorOptions: (country: string) => Promise<void>;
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
  const [data, setData] = useState<StoredWatchlists | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [poolOptions, setPoolOptions] = useState<Record<string, PoolOption[]>>({});
  const [editorLoading, setEditorLoading] = useState(false);
  const [editorError, setEditorError] = useState<string | null>(null);
  const pendingPools = useRef(new Set<string>());
  const stored = useRef<StoredWatchlists | null>(null);
  const savingRef = useRef(false);
  const [verified, setVerified] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const loadSequence = useRef(0);
  const selectSavedList = (lists: Watchlist[], marketCapTabs: MarketCapTab[]) => {
    let savedId: string | null = null;
    try { savedId = window.localStorage.getItem(SELECTED_LIST_STORAGE_KEY); }
    catch { setError("마지막 선택 목록을 불러올 수 없습니다."); }
    setSelectedId((current) => {
      const candidate = current ?? savedId;
      const validIds = new Set([...lists.map((list) => list.id), ...marketCapTabs.map((tab) => tab.id)]);
      return candidate !== null && validIds.has(candidate) ? candidate : (lists[0]?.id ?? marketCapTabs[0]?.id ?? null);
    });
  };
  const cacheSnapshot = (snapshot: StoredWatchlists) => {
    try { saveWatchlistSnapshot(snapshot); }
    catch { setError("관심목록은 서버에 저장됐지만 이 브라우저에 표시용 복사본을 저장하지 못했습니다."); }
  };
  const reload = useCallback(async () => {
    const sequence = ++loadSequence.current;
    stored.current = null;
    setLoading(true); setVerified(false); setError(null);
    try {
      const fresh = await requestWatchlists("GET", null);
      if (sequence !== loadSequence.current) return;
      stored.current = fresh;
      setData(fresh); selectSavedList(fresh.lists, fresh.market_cap_tabs); cacheSnapshot(fresh);
      setVerified(true);
    } catch (error) {
      if (sequence === loadSequence.current) setError(error instanceof Error ? error.message : "서버 목록 확인 실패");
    } finally { if (sequence === loadSequence.current) setLoading(false); }
  }, []);
  useEffect(() => {
    try {
      const cached = loadWatchlistSnapshot();
      if (cached) { setData(cached); selectSavedList(cached.lists, cached.market_cap_tabs); }
    } catch (error) { console.warn("[미니앱] 저장 목록 복원 실패", error); }
    void reload();
    const resume = () => { if (!document.hidden && !savingRef.current) void reload(); };
    document.addEventListener("visibilitychange", resume);
    window.addEventListener("online", resume);
    return () => {
      loadSequence.current += 1;
      document.removeEventListener("visibilitychange", resume); window.removeEventListener("online", resume);
    };
  }, [reload]);
  useEffect(() => {
    if (!data) return;
    const validIds = new Set([...data.lists.map((list) => list.id), ...data.market_cap_tabs.map((tab) => tab.id)]);
    if (selectedId !== null && !validIds.has(selectedId)) return;
    try {
      if (selectedId === null) window.localStorage.removeItem(SELECTED_LIST_STORAGE_KEY);
      else window.localStorage.setItem(SELECTED_LIST_STORAGE_KEY, selectedId);
    } catch { setError("이 브라우저에서 마지막 선택 목록을 저장할 수 없습니다."); }
  }, [selectedId, data]);
  const changeLists = async (update: (lists: Watchlist[]) => Watchlist[]): Promise<boolean> => {
    if (stored.current === null || savingRef.current) {
      setError("서버의 최신 목록을 확인한 뒤 편집할 수 있습니다.");
      return false;
    }
    savingRef.current = true; setSaving(true); setError(null);
    try {
      const fresh = await commitWatchlistChange(stored.current, update, requestWatchlists);
      stored.current = fresh; setData(fresh); cacheSnapshot(fresh);
      return true;
    } catch (error) {
      setError(error instanceof Error ? error.message : "관심목록 저장 실패");
      return false;
    } finally { savingRef.current = false; setSaving(false); }
  };
  const loadEditorOptions = useCallback(async (country: string) => {
    if (poolOptions[country] || pendingPools.current.has(country)) return;
    pendingPools.current.add(country); setEditorLoading(true); setEditorError(null);
    const controller = new AbortController();
    try {
      const result = await requestWatchlistJson<{ country: string; pool_options: PoolOption[] }>(`/api/watchlists/editor-options?${new URLSearchParams({ country })}`, controller.signal, 15000);
      if (result.country !== country || !Array.isArray(result.pool_options)
        || result.pool_options.some((item: PoolOption) => typeof item.ticker !== "string" || typeof item.name !== "string")) throw new Error("종목풀 응답 오류");
      setPoolOptions((current) => ({ ...current, [country]: result.pool_options }));
    } catch (error) { setEditorError(error instanceof Error ? error.message : "편집용 종목풀 조회 실패"); }
    finally { pendingPools.current.delete(country); setEditorLoading(false); }
  }, [poolOptions]);
  useEffect(() => {
    const warn = (event: BeforeUnloadEvent) => { if (savingRef.current) { event.preventDefault(); event.returnValue = ""; } };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);
  return <WatchlistContext.Provider value={{
    lists: data?.lists ?? [], marketCapTabs: data?.market_cap_tabs ?? [],
    marketCapCacheSeconds: data?.market_cap_cache_seconds ?? null,
    changeLists, selectedId, setSelectedId,
    countryOptions: data?.country_options ?? [], chartRefreshSeconds: data?.chart_refresh_seconds ?? null,
    referenceOptions: data?.reference_options ?? [], poolOptions, loading, ready: data !== null,
    verified, editorLoading, editorError, loadEditorOptions, saving, error, reload,
  }}>{children}</WatchlistContext.Provider>;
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
