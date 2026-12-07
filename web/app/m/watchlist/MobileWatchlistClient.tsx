"use client";

import { useEffect, useRef, useState, type FormEvent, type CSSProperties } from "react";
import { IconArrowDown, IconArrowUp, IconPencil, IconPlus, IconTrash } from "@tabler/icons-react";
import { EmojiNameInput, splitName } from "./EmojiNameInput";
import { AppModal } from "../../components/AppModal";
import { formatCurrencyPrice, formatPrice, formatReferenceNumber, formatReferencePrice } from "@/lib/price-format";
import { formatSignedPct, signColor } from "@/lib/grid-cells";
import { WatchlistCardChart } from "./WatchlistCardChart";
import { useMarketCapWatchlist } from "./useMarketCapWatchlist";
import { useVisibleWatchlistSymbols } from "./useVisibleWatchlistSymbols";
import { useWatchlistNames } from "./useWatchlistNames";
import { useWatchlistCardData } from "./useWatchlistCardData";
import { useWatchlistQuotes } from "./useWatchlistQuotes";
import { PwaInstallButton } from "../PwaInstallButton";
import { MobileFrame } from "../MobileFrame";
import { MobileThemeSelect, useMobileTheme } from "../MobileTheme";
import { moveItem, updateStocks, useWatchlists, type Watchlist, type WatchStock } from "./WatchlistState";
import styles from "./watchlist.module.css";

type ViewMode = "list" | "cards";
const VIEW_MODE_STORAGE_KEY = "momentum-etf:miniapp:watchlist-view-mode";

type NameDraft = { id: string | null; name: string } & ({ kind: "list"; country: string } | { kind: "group" });
type StockDraft = { kind: "stock" | "reference"; stock: WatchStock; originalGroupId: string | null; groupId: string | null; existing: boolean };
type Removal = { title: string; description: string; remove: () => Promise<boolean> };

/** 변동 있음만 인라인 등락색을 쓰고, 보합·결측은 CSS 기본 색(리스트 모드에서는 muted)을 따른다. */
const pctColorStyle = (value: number | null | undefined): CSSProperties | undefined => {
  const color = signColor(value);
  return color === "inherit" ? undefined : { color };
};

/** 새로 만드는 모바일 편집 컨트롤은 목록·그룹·종목에서 같은 모양과 순서를 쓴다. */
function OrderControls({ label, index, count, onMove, onDelete }: {
  label: string; index: number; count: number; onMove: (direction: -1 | 1) => void; onDelete: () => void;
}) {
  return <span className={styles.orderControls}>
    <button type="button" className={styles.iconButton} aria-label={`${label} 위로 이동`} disabled={index === 0} onClick={() => onMove(-1)}><IconArrowUp size={17} /></button>
    <button type="button" className={styles.iconButton} aria-label={`${label} 아래로 이동`} disabled={index === count - 1} onClick={() => onMove(1)}><IconArrowDown size={17} /></button>
    <button type="button" className={`${styles.iconButton} ${styles.deleteButton}`} aria-label={`${label} 삭제`} onClick={onDelete}><IconTrash size={17} /></button>
  </span>;
}

export function MobileWatchlistClient() {
  const { error: themeError } = useMobileTheme();
  const { lists, marketCapTabs, marketCapCacheSeconds, changeLists, selectedId, setSelectedId, countryOptions, chartRefreshSeconds, referenceOptions, poolOptions, verified, editorLoading, editorError, loadEditorOptions, loading, ready, saving, error, reload } = useWatchlists();
  const [editing, setEditing] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>("list");
  const [viewError, setViewError] = useState<string | null>(null);
  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(VIEW_MODE_STORAGE_KEY);
      if (saved === null) return;
      if (saved !== "list" && saved !== "cards") throw new Error("잘못된 보기 모드");
      setViewMode(saved);
    } catch { setViewError("저장된 보기 모드를 불러오지 못했습니다."); }
  }, []);
  const changeViewMode = (value: string) => {
    if (value !== "list" && value !== "cards") return;
    setViewMode(value);
    try { window.localStorage.setItem(VIEW_MODE_STORAGE_KEY, value); setViewError(null); }
    catch { setViewError("이 브라우저에서 보기 모드를 저장할 수 없습니다."); }
  };
  const [nameDraft, setNameDraft] = useState<NameDraft | null>(null);
  const [stockDraft, setStockDraft] = useState<StockDraft | null>(null);
  const [poolQuery, setPoolQuery] = useState("");
  const [removal, setRemoval] = useState<Removal | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [resolving, setResolving] = useState(false);
  const resolveRequest = useRef<AbortController | null>(null);
  const selectedUserList = lists.find((list) => list.id === selectedId) ?? null;
  const selectedMarketCapTab = marketCapTabs.find((tab) => tab.id === selectedId) ?? null;
  const isFixedList = selectedMarketCapTab !== null;
  const editingList = editing && !isFixedList;
  const marketCap = useMarketCapWatchlist(selectedMarketCapTab, marketCapCacheSeconds);
  const selected: Watchlist | null = selectedUserList ?? (selectedMarketCapTab
    ? { id: selectedMarketCapTab.id, name: selectedMarketCapTab.name, country: selectedMarketCapTab.country, stocks: marketCap.stocks, groups: [] }
    : null);

  const country = selected?.country ?? null;
  const countryOption = countryOptions.find((option) => option.value === country);
  const refreshSeconds = countryOption?.quote_refresh_seconds ?? null;
  const staleSeconds = countryOption?.quote_stale_seconds ?? null;
  const listLabel = (list: Watchlist) => {
    const { emoji, text } = splitName(list.name);
    const option = countryOptions.find((item) => item.value === list.country);
    return <><span>{emoji || option?.emoji}</span><span>{text}</span></>;
  };

  const watchlistRef = useRef<HTMLDivElement | null>(null);
  const allListStocks = selected ? [...selected.stocks, ...selected.groups.flatMap((group) => group.stocks)] : [];
  const stockCount = allListStocks.length;
  const symbols = selected ? [...new Set(allListStocks.map((stock) => stock.symbol))].sort().join(",") : "";
  const { priority, visibleKey } = useVisibleWatchlistSymbols(watchlistRef, JSON.stringify([country, symbols, viewMode]));
  const requestHourChange = viewMode === "list" && countryOption?.charts_supported === true;
  const { quotes, showExtended, showHourChange, auChange, staleSymbols, error: quoteError } = useWatchlistQuotes(country, symbols, refreshSeconds, staleSeconds, countryOption?.show_extended ?? null, priority, visibleKey, isFixedList, requestHourChange);
  const showAuChange = viewMode === "list" && auChange !== null;
  const auChangeLabel = auChange?.label ?? "최근 변동%";
  const extraChangeLabel = showExtended ? "확장%" : showHourChange ? "1시간%" : showAuChange ? auChangeLabel : null;
  const nameSymbols = isFixedList ? "" : allListStocks.filter((stock) => !referenceOptions.some((item) => item.symbol === stock.symbol)).map((stock) => stock.symbol).sort().join(",");
  const stockNames = useWatchlistNames(country, nameSymbols);
  useEffect(() => {
    if (editingList && verified && country && countryOption?.use_pool) void loadEditorOptions(country);
  }, [editingList, verified, country, countryOption?.use_pool, loadEditorOptions]);
  useEffect(() => { if (!verified) setEditing(false); }, [verified]);

  const supportsChart = (stock: WatchStock) => {
    const reference = referenceOptions.find((item) => item.symbol === stock.symbol);
    return reference ? reference.charts_supported : countryOption?.charts_supported === true;
  };
  const chartSymbols = allListStocks.filter(supportsChart).map((stock) => stock.symbol).sort().join(",");
  const cardData = useWatchlistCardData(country, chartSymbols, viewMode === "cards" && chartSymbols.length > 0, chartRefreshSeconds, priority, visibleKey);

  const countryPool = country ? (poolOptions[country] ?? []) : [];
  const normalizedPoolQuery = poolQuery.trim().toLowerCase();
  const filteredPool = countryPool.filter((item) => {
    if (!normalizedPoolQuery) return true;
    const shortTicker = item.ticker.replace(/^ASX:/, "").toLowerCase();
    return (
      shortTicker.includes(normalizedPoolQuery)
      || item.ticker.toLowerCase().includes(normalizedPoolQuery)
      || item.name.toLowerCase().includes(normalizedPoolQuery)
    );
  });
  const registeredElsewhere = new Set(
    allListStocks.filter((item) => item.id !== stockDraft?.stock.id).map((item) => item.symbol),
  );

  const updateList = (update: (list: Watchlist) => Watchlist) => {
    return changeLists((current) => {
      if (!current.some((list) => list.id === selectedId)) throw new Error("선택한 관심목록이 없습니다.");
      return current.map((list) => list.id === selectedId ? update(list) : list);
    });
  };
  const close = () => { if (saving) return; resolveRequest.current?.abort(); resolveRequest.current = null; setResolving(false); setNameDraft(null); setStockDraft(null); setPoolQuery(""); setFormError(null); };
  const addStock = (groupId: string | null) => {
    setFormError(null);
    setPoolQuery("");
    setStockDraft({ kind: "stock", stock: { id: crypto.randomUUID(), symbol: "" }, groupId, originalGroupId: groupId, existing: false });
  };
  const saveName = async (event: FormEvent) => {
    event.preventDefault();
    if (!nameDraft || !nameDraft.name.trim() || (nameDraft.kind === "list" && !nameDraft.country)) return;
    const name = nameDraft.name.trim();
    const peers = nameDraft.kind === "list" ? lists : selected?.groups;
    if (peers?.some((item) => item.id !== nameDraft.id && item.name === name)) {
      setFormError("같은 이름이 이미 있습니다."); return;
    }
    let committed: boolean;
    if (nameDraft.kind === "list") {
      if (nameDraft.id === null) {
        const id = crypto.randomUUID();
        committed = await changeLists((current) => [...current, { id, name, country: nameDraft.country, stocks: [], groups: [] }]);
        if (committed) setSelectedId(id);
      } else {
        committed = await changeLists((current) => {
          if (!current.some((list) => list.id === nameDraft.id)) throw new Error("수정할 관심목록이 없습니다.");
          return current.map((list) => list.id === nameDraft.id ? { ...list, name, country: nameDraft.country } : list);
        });
      }
    } else {
      const id = nameDraft.id ?? crypto.randomUUID();
      committed = await updateList((list) => {
        if (nameDraft.id !== null && !list.groups.some((group) => group.id === id)) throw new Error("수정할 소그룹이 없습니다.");
        return { ...list, groups: nameDraft.id === null
          ? [...list.groups, { id, name, stocks: [] }]
          : list.groups.map((group) => group.id === id ? { ...group, name } : group) };
      });
    }
    if (committed) close();
  };
  const saveStock = async (event: FormEvent) => {
    event.preventDefault();
    if (!selected || !stockDraft) return;
    const stock = { ...stockDraft.stock, symbol: stockDraft.stock.symbol.trim().toUpperCase() };
    if (!stock.symbol || !country || resolving) return;
    const allStocks = [...selected.stocks, ...selected.groups.flatMap((group) => group.stocks)];
    if (allStocks.some((item) => item.id !== stock.id && item.symbol === stock.symbol)) {
      setFormError("이 관심목록에 이미 등록된 항목입니다."); return;
    }
    const controller = new AbortController();
    resolveRequest.current = controller;
    const timeout = setTimeout(() => controller.abort(), 15000);
    setResolving(true); setFormError(null);
    try {
      if (stockDraft.kind === "stock") {
      const query = new URLSearchParams({ ticker: stock.symbol, country });
      const response = await fetch(`/api/watchlists/resolve?${query}`, { signal: controller.signal, cache: "no-store" });
      const meta = await response.json();
      if (!response.ok) throw new Error(meta.error ?? "종목코드를 확인하지 못했습니다.");
      if (meta.country_code !== country || typeof meta.ticker !== "string" || !meta.ticker) throw new Error("선택한 국가의 종목만 등록할 수 있습니다.");
      stock.symbol = meta.ticker;
      if (allStocks.some((item) => item.id !== stock.id && item.symbol === stock.symbol)) {
        throw new Error("이 관심목록에 이미 등록된 항목입니다.");
      }
      } else if (!referenceOptions.some((item) => item.symbol === stock.symbol)) {
        throw new Error("지원하지 않는 고정 항목입니다.");
      }
      if (resolveRequest.current !== controller) return;
    clearTimeout(timeout);
    const committed = await updateList((list) => {
      const original = stockDraft.originalGroupId === null ? list.stocks : list.groups.find((group) => group.id === stockDraft.originalGroupId)?.stocks;
      if (stockDraft.existing && !original?.some((item) => item.id === stock.id)) throw new Error("수정할 종목이 없습니다.");
      if (stockDraft.existing && stockDraft.originalGroupId === stockDraft.groupId) {
        return updateStocks(list, stockDraft.groupId, (stocks) => stocks.map((item) => item.id === stock.id ? stock : item));
      }
      const removed = stockDraft.existing
        ? updateStocks(list, stockDraft.originalGroupId, (stocks) => stocks.filter((item) => item.id !== stock.id)) : list;
      return updateStocks(removed, stockDraft.groupId, (stocks) => [...stocks, stock]);
    });
    if (committed) close();
    } catch (error) {
      if (resolveRequest.current === controller) setFormError(controller.signal.aborted ? "티커 확인 시간이 초과됐습니다." : error instanceof Error ? error.message : "티커 확인 실패");
    } finally {
      clearTimeout(timeout);
      if (resolveRequest.current === controller) { resolveRequest.current = null; setResolving(false); }
    }
  };
  const removeList = () => {
    if (!selected) return;
    const index = lists.findIndex((list) => list.id === selected.id);
    const next = lists[index + 1] ?? lists[index - 1];
    setRemoval({ title: "관심목록 삭제", description: `${selected.name} 목록과 그 안의 소그룹·종목을 모두 삭제합니다.`, remove: async () => {
      const committed = await changeLists((current) => current.filter((list) => list.id !== selected.id));
      if (committed) setSelectedId(next?.id ?? null);
      return committed;
    } });
  };

  const renderStocks = (stocks: WatchStock[], groupId: string | null) => <div className={viewMode === "cards" ? styles.cardGrid : undefined}>{stocks.map((stock, index) => {
    const reference = referenceOptions.find((item) => item.symbol === stock.symbol);
    const stockName = stockNames.names[stock.symbol] ?? stock.name;
    const label = reference
      ? reference.name
      : country === "kor"
        ? (stockName ?? "종목명 확인 불가")
        : country === "au"
          ? stock.symbol.replace(/^ASX:/, "")
          : stock.symbol;
    const auMemo = country === "au" && !reference ? stockNames.names[stock.symbol]?.trim() : undefined;
    const title = auMemo ? `${label} (${auMemo})` : reference ? `${reference.name} (${stock.symbol})` : stockName ? `${stockName} (${stock.symbol})` : stock.symbol;
    const quote = quotes[stock.symbol];
    const change = reference ? quote?.change_pct : quote?.regular_change_pct;
    const hasFutures = isFixedList && quote?.extended_source === "futures";
    const extended = hasFutures && staleSymbols.has(stock.symbol) ? null : quote?.extended_change_pct;
    const hourChange = quote?.refresh_ok && !staleSymbols.has(stock.symbol) ? quote.hour_change_pct : null;
    const recentChange = showAuChange ? auChange?.changes.get(stock.symbol) : hourChange;
    const refreshDelay = staleSymbols.has(stock.symbol) ? <span className={styles.refreshDelay} role="img" aria-label="시세 갱신 지연" title={`${staleSeconds}초 넘게 시세를 갱신하지 못했습니다.`}>❌</span> : null;
    const cardTitleOnly = reference !== undefined || country === "kor";
    const identity = viewMode === "cards" ? <span className={styles.cardHeading}>
      <strong className={cardTitleOnly ? styles.cardNameTitle : styles.cardTicker}>{label}</strong>
      {!cardTitleOnly ? <small className={styles.cardName}>{stockName ?? "—"}</small> : null}
      {quote?.delay_label ? <small className={styles.delayLabel}>({quote.delay_label})</small> : null}
    </span> : <>
      <strong className={auMemo ? styles.tickerWithMemo : undefined}>{label}</strong>
      {auMemo ? <small className={styles.stockMemo}>({auMemo})</small> : null}
      {quote?.delay_label ? <small className={styles.delayLabel}>({quote.delay_label})</small> : null}
    </>;
    return (
    <div key={stock.id} data-watch-symbol={stock.symbol} className={viewMode === "cards" ? styles.stockCard : styles.stockRow} style={viewMode === "cards" ? { "--card-color": signColor(change) } as CSSProperties : undefined}>
      {editingList ? <button type="button" className={styles.stockIdentity} aria-label={`${label} 수정`} title={title} onClick={() => {
        setFormError(null); setPoolQuery(""); setStockDraft({ kind: reference ? "reference" : "stock", stock: { ...stock }, groupId, originalGroupId: groupId, existing: true });
      }}>{identity}</button>
        : <div className={styles.stockIdentity} title={title}>{identity}</div>}
      <span className={styles.price}>{quote?.price == null ? "—" : viewMode === "list"
        ? (reference ? formatReferenceNumber(quote.price, reference.price_unit) : formatPrice(quote.price, selected!.country))
        : (reference ? formatReferencePrice(quote.price, reference.price_unit) : formatCurrencyPrice(quote.price, selected!.country))}{refreshDelay}</span>
      <span className={styles.change} style={pctColorStyle(change)}
        title={!reference && quote?.regular_change_pending ? "정규장 등락률 확인 중" : undefined}>
        {viewMode === "cards" && showExtended && !reference ? <small className={styles.cardValueLabel}>정규장</small> : null}{change == null ? "—" : formatSignedPct(change)}{refreshDelay}
      </span>
      {showExtended && (viewMode === "list" || !reference || hasFutures) ? <span className={styles.change} style={pctColorStyle(extended)}>
        {hasFutures ? extended == null ? "—" : <span className={styles.futuresChange} title="선물 기준가 대비 등락률">
          <small>선물</small><span>{formatSignedPct(extended)}</span>
        </span> : reference ? "" : <>{viewMode === "cards" ? <small className={styles.cardValueLabel}>확장</small> : null}{formatSignedPct(extended)}{refreshDelay}</>}
      </span> : null}
      {showHourChange || showAuChange ? <span className={styles.change} style={pctColorStyle(recentChange)}>
        {recentChange == null ? "—" : formatSignedPct(recentChange)}
      </span> : null}
      {viewMode === "cards" && supportsChart(stock) ? <WatchlistCardChart chart={cardData.charts[stock.symbol]} error={cardData.errors[stock.symbol]} label={label} /> : null}
      {editingList ? <OrderControls label={label} index={index} count={stocks.length}
        onMove={(direction) => updateList((list) => updateStocks(list, groupId, (items) => moveItem(items, index, direction)))}
        onDelete={() => setRemoval({ title: "항목 삭제", description: `${label}을 관심목록에서 삭제합니다.`, remove: () => {
          return updateList((list) => updateStocks(list, groupId, (items) => items.filter((item) => item.id !== stock.id)));
        } })} /> : null}
    </div>
  ); })}</div>;

  return <MobileFrame title="종목" showHeader={false} showMaskToggle={false}>
    {saving ? <p role="status" className={styles.notice}>저장 중…</p> : null}
    {loading && !ready ? <p className={styles.notice}>관심목록을 불러오는 중…</p> : null}
    {error ? <p role="alert" className={styles.formError}>{error} {!verified ? <button type="button" onClick={() => void reload()}>다시 시도</button> : null}</p> : null}
    {stockNames.error ? <p role="status" className={styles.notice}>{stockNames.error}</p> : null}
    {isFixedList && marketCap.error ? <p role="status" className={styles.notice}>{marketCap.error}</p> : null}
    {viewMode === "cards" && cardData.storageError ? <p role="status" className={styles.notice}>{cardData.storageError}</p> : null}
    {viewError ? <p role="status" className={styles.notice}>{viewError}</p> : null}
    {themeError ? <p role="status" className={styles.notice}>{themeError}</p> : null}
    {quoteError ? <p role="status" className={styles.notice}>{quoteError}</p> : null}
    <fieldset hidden={!ready} disabled={saving || !ready} className={styles.editor}>
    <div ref={watchlistRef} className={`${styles.watchlist} ${viewMode === "list" ? styles.listMode : ""} ${country === "kor" ? styles.korean : ""} ${editingList ? styles.editing : ""} ${extraChangeLabel ? styles.hasExtraQuoteColumn : ""}`}>
      <div className={styles.stickyHeader}>
        <div className={styles.toolbar}>
          <nav className={styles.listSelector} aria-label="관심목록 선택">
            {lists.map((list) => <button key={list.id} type="button" aria-pressed={list.id === selectedId} className={styles.listChip}
              onClick={() => setSelectedId(list.id)}>{listLabel(list)}</button>)}
            {marketCapTabs.map((tab) => {
              const { emoji, text } = splitName(tab.name);
              return <button key={tab.id} type="button" aria-pressed={tab.id === selectedId} className={styles.listChip}
                onClick={() => setSelectedId(tab.id)}><span>{emoji}</span><span>{text}</span></button>;
            })}
          </nav>
          <button type="button" className={styles.editButton} disabled={!verified} aria-label="관심목록 설정" title="관심목록 설정" aria-pressed={editing} aria-expanded={editing} aria-controls="watchlist-settings" onClick={() => setEditing((current) => !current)}><span aria-hidden="true">⚙️</span></button>
        </div>
        {selected && viewMode === "list" ? <div className={styles.columnHeader}>
          <span>{country === "kor" ? "종목" : "티커"}</span>
          <span>현재가</span>
          <span>{showExtended ? "정규장%" : "변동%"}</span>
          {extraChangeLabel ? <span>{extraChangeLabel}</span> : null}
          {editingList ? <span>순서·삭제</span> : null}
        </div> : null}
      </div>
      {/* 설치 이벤트는 처음부터 수신하고 설정을 열 때만 컨트롤을 표시한다. */}
      <div id="watchlist-settings" hidden={!editing}>
        {editorLoading ? <p role="status" className={styles.notice}>편집용 종목풀 조회 중…</p> : null}
        {editorError ? <p role="alert" className={styles.formError}>{editorError} <button type="button" onClick={() => { if (country) void loadEditorOptions(country); }}>다시 시도</button></p> : null}
        <div className={styles.actions} aria-label="미니앱 설정">
          <PwaInstallButton />
          <select className={styles.viewSelect} aria-label="종목 표시 모드" value={viewMode} onChange={(event) => changeViewMode(event.target.value)}>
            <option value="list">목록</option><option value="cards">카드</option>
          </select>
          <label className={styles.themeField}>테마 <MobileThemeSelect className={styles.viewSelect} /></label>
          <button type="button" className={styles.iconButton} aria-label="관심목록 추가" onClick={() => { setFormError(null); setNameDraft({ kind: "list", id: null, name: "", country: "" }); }}><IconPlus size={21} /></button>
        </div>
        {isFixedList ? <p className={styles.notice}>시총 상위 고정 목록은 편집할 수 없습니다.</p> : null}
      </div>
      {!selected ? <div className={styles.emptyState}>
        <p>자주 보는 종목을 관심목록으로 모아보세요.</p>
        <button type="button" className="btn btn-primary" disabled={!verified} onClick={() => { setFormError(null); setNameDraft({ kind: "list", id: null, name: "", country: "" }); }}>관심목록 추가</button>
      </div> : <>
        {editingList ? <div className={styles.actions}>
          <button type="button" onClick={() => addStock(null)}><IconPlus size={16} /> 항목</button>
          <button type="button" onClick={() => { setFormError(null); setNameDraft({ kind: "group", id: null, name: "" }); }}><IconPlus size={16} /> 소그룹</button>
          <span className={styles.count}>{stockCount}종목</span>
        </div> : null}
        {isFixedList && marketCap.loading && marketCap.stocks.length === 0 ? <p className={styles.notice}>시총 상위 종목을 불러오는 중…</p> : null}
        {editingList ? <div className={styles.groupHeader}>
          <button type="button" className={styles.renameButton} onClick={() => { setFormError(null); setNameDraft({ kind: "list", id: selected.id, name: selected.name, country: selected.country }); }}><IconPencil size={15} /> {selected.name}</button>
          <OrderControls label={selected.name} index={lists.findIndex((list) => list.id === selected.id)} count={lists.length} onMove={(direction) => changeLists((current) => moveItem(current, current.findIndex((list) => list.id === selected.id), direction))} onDelete={removeList} />
        </div> : null}
        {renderStocks(selected.stocks, null)}
        {selected.groups.map((group, index) => <section key={group.id} aria-label={group.name}>
          <div className={styles.groupHeader}>
            {editingList ? <button type="button" className={styles.renameButton} onClick={() => { setFormError(null); setNameDraft({ kind: "group", id: group.id, name: group.name }); }}><IconPencil size={15} /> {group.name}</button>
              : <h2>{group.name} <span>{group.stocks.length}</span></h2>}
            {editingList ? <OrderControls label={group.name} index={index} count={selected.groups.length}
              onMove={(direction) => updateList((list) => ({ ...list, groups: moveItem(list.groups, index, direction) }))}
              onDelete={() => setRemoval({ title: "소그룹 삭제", description: `${group.name} 그룹과 그 안의 종목 ${group.stocks.length}개를 삭제합니다.`, remove: () => updateList((list) => ({ ...list, groups: list.groups.filter((item) => item.id !== group.id) })) })} /> : null}
            {editingList ? <button type="button" className={styles.iconButton} aria-label={`${group.name}에 종목 추가`} onClick={() => addStock(group.id)}><IconPlus size={18} /></button> : null}
          </div>
          {renderStocks(group.stocks, group.id)}
          {group.stocks.length === 0 ? <p className={styles.groupEmpty}>종목을 추가하세요.</p> : null}
        </section>)}
        {!isFixedList && selected.stocks.length === 0 && selected.groups.length === 0 ? <p className={styles.groupEmpty}>종목이나 소그룹을 추가하세요.</p> : null}
      </>}
    </div>
    <AppModal open={nameDraft !== null} title={`${nameDraft?.kind === "group" ? "소그룹" : "관심목록"} ${nameDraft?.id ? "이름 수정" : "추가"}`} onClose={close}
      footer={<><button type="button" className="btn btn-outline-secondary" onClick={close}>취소</button><button type="submit" form="watchlist-name-form" className="btn btn-primary" disabled={!nameDraft?.name.trim() || (nameDraft.kind === "list" && !nameDraft.country) || saving}>{saving ? "저장 중…" : "저장"}</button></>}>
      <form id="watchlist-name-form" className={styles.form} onSubmit={(event) => void saveName(event)}>
        {nameDraft?.kind === "list" ? <label className={styles.field}>국가<select required className="form-select" value={nameDraft.country}
          disabled={nameDraft.id !== null && stockCount > 0} onChange={(event) => setNameDraft({ ...nameDraft, country: event.target.value })}>
          <option value="" disabled>국가 선택</option>{countryOptions.map((option) => <option key={option.value} value={option.value}>{option.emoji} {option.label}</option>)}
        </select>{nameDraft.id !== null && stockCount > 0 ? <small>종목이 있는 목록은 국가를 변경할 수 없습니다.</small> : null}</label> : null}
        <EmojiNameInput value={nameDraft?.name ?? ""} onChange={(name) => { if (nameDraft) setNameDraft({ ...nameDraft, name }); setFormError(null); }} />
        {formError || error ? <p role="alert" className={styles.formError}>{formError || error}</p> : null}
        {error ? <button type="button" className="btn btn-outline-secondary" onClick={() => void reload()}>최신 목록 불러오기</button> : null}
      </form>
    </AppModal>
    <AppModal open={stockDraft !== null} title={`항목 ${stockDraft?.existing ? "수정" : "추가"}`} onClose={close}
      footer={<><button type="button" className="btn btn-outline-secondary" onClick={close}>취소</button><button type="submit" form="watchlist-stock-form" className="btn btn-primary" disabled={!stockDraft?.stock.symbol.trim() || resolving}>{saving ? "저장 중…" : resolving ? "확인 중…" : "저장"}</button></>}>
      <form id="watchlist-stock-form" onSubmit={(event) => void saveStock(event)} className={styles.form}>
        <label className={styles.field}>등록 항목<select disabled={resolving} className="form-select" value={stockDraft?.kind === "reference" ? stockDraft.stock.symbol : "stock"} onChange={(event) => {
          if (!stockDraft) return;
          setPoolQuery("");
          setStockDraft({ ...stockDraft, kind: event.target.value === "stock" ? "stock" : "reference", stock: { ...stockDraft.stock, symbol: event.target.value === "stock" ? "" : event.target.value } });
          setFormError(null);
        }}><option value="stock">{countryOption?.input_label}</option>{referenceOptions.map((item) => <option key={item.symbol} value={item.symbol}>{item.name}</option>)}</select></label>
        {stockDraft?.kind === "stock" ? (countryOption?.use_pool ? <>
          <label className={styles.field}>종목풀 검색<input type="search" disabled={resolving} autoFocus className="form-control" autoCapitalize="characters" autoCorrect="off" spellCheck={false} placeholder={countryOption.placeholder} value={poolQuery} onChange={(event) => {
            const nextQuery = event.target.value;
            setPoolQuery(nextQuery);
            setFormError(null);
            if (!stockDraft) return;
            const trimmed = nextQuery.trim().toUpperCase();
            const exact = countryPool.find((item) => item.ticker === trimmed || item.ticker.replace(/^ASX:/, "") === trimmed);
            if (exact) setStockDraft({ ...stockDraft, stock: { ...stockDraft.stock, symbol: exact.ticker } });
          }} /></label>
          <label className={styles.field}>{countryOption.input_label}<select required disabled={resolving || editorLoading || !!editorError} className="form-select" value={stockDraft.stock.symbol} onChange={(event) => {
            if (stockDraft) setStockDraft({ ...stockDraft, stock: { ...stockDraft.stock, symbol: event.target.value } });
            setFormError(null);
          }}>
            <option value="" disabled>{editorLoading ? "종목풀 조회 중…" : editorError ? "종목풀 조회 실패" : filteredPool.length === 0 ? "검색 결과 없음" : `종목 선택 (${filteredPool.length}개)`}</option>
            {filteredPool.map((item) => (
              <option key={item.ticker} value={item.ticker}>
                {item.ticker.replace(/^ASX:/, "")} · {item.name}{registeredElsewhere.has(item.ticker) ? " (등록됨)" : ""}
              </option>
            ))}
          </select></label>
        </> : <label className={styles.field}>{countryOption?.input_label}<input disabled={resolving} autoFocus required className="form-control" autoCapitalize="characters" autoCorrect="off" spellCheck={false} placeholder={countryOption?.placeholder} value={stockDraft?.stock.symbol ?? ""} onChange={(event) => { if (stockDraft) setStockDraft({ ...stockDraft, stock: { ...stockDraft.stock, symbol: event.target.value } }); setFormError(null); }} /></label>) : null}

        {stockDraft?.kind === "reference" ? <p className={styles.notice}>환율은 원화 기준이며 원유·금은 선물 가격입니다. 시세는 지연될 수 있습니다.</p> : null}
        <label className={styles.field}>소그룹<select disabled={resolving} className="form-select" value={stockDraft?.groupId ?? ""} onChange={(event) => { if (stockDraft) setStockDraft({ ...stockDraft, groupId: event.target.value || null }); }}>
          <option value="">그룹 없음</option>{selected?.groups.map((group) => <option key={group.id} value={group.id}>{group.name}</option>)}
        </select></label>
        {formError || error ? <p role="alert" className={styles.formError}>{formError || error}</p> : null}
        {error ? <button type="button" className="btn btn-outline-secondary" onClick={() => void reload()}>최신 목록 불러오기</button> : null}
      </form>
    </AppModal>
    <AppModal open={removal !== null} title={removal?.title ?? "삭제"} onClose={() => { if (!saving) setRemoval(null); }}
      footer={<><button type="button" className="btn btn-outline-secondary" onClick={() => setRemoval(null)}>취소</button><button type="button" className="btn btn-danger" onClick={() => { void (async () => { if (removal && await removal.remove()) setRemoval(null); })(); }}>삭제</button></>}>
      <p>{removal?.description}</p>
      {error ? <p role="alert" className={styles.formError}>{error}</p> : null}
    </AppModal>
    </fieldset>
  </MobileFrame>;
}
