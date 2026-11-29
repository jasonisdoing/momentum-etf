"use client";

import { useRef, useState, type FormEvent } from "react";
import { IconArrowDown, IconArrowUp, IconPencil, IconPlus, IconTrash } from "@tabler/icons-react";
import { AppModal } from "../../components/AppModal";
import { formatCurrencyPrice } from "@/lib/price-format";
import { formatSignedPct, signColor } from "@/lib/grid-cells";
import { useWatchlistQuotes } from "./useWatchlistQuotes";
import { MobileFrame } from "../MobileFrame";
import { moveItem, updateStocks, useWatchlists, type Watchlist, type WatchStock } from "./WatchlistState";
import styles from "./watchlist.module.css";

type NameDraft = { kind: "list" | "group"; id: string | null; name: string };
type StockDraft = { stock: WatchStock; originalGroupId: string | null; groupId: string | null; existing: boolean };
type Removal = { title: string; description: string; remove: () => void };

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
  const { lists, setLists, selectedId, setSelectedId, country, refreshSeconds, loading, ready, saving, dirty, error, save, reload } = useWatchlists();
  const [editing, setEditing] = useState(false);
  const [nameDraft, setNameDraft] = useState<NameDraft | null>(null);
  const [stockDraft, setStockDraft] = useState<StockDraft | null>(null);
  const [removal, setRemoval] = useState<Removal | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [resolving, setResolving] = useState(false);
  const resolveRequest = useRef<AbortController | null>(null);
  const selected = lists.find((list) => list.id === selectedId) ?? null;

  const stockCount = selected ? selected.stocks.length + selected.groups.reduce((sum, group) => sum + group.stocks.length, 0) : 0;
  const symbols = selected ? [...new Set([...selected.stocks, ...selected.groups.flatMap((group) => group.stocks)].map((stock) => stock.symbol))].sort().join(",") : "";
  const { quotes, updatedAt, error: quoteError } = useWatchlistQuotes(country, symbols, refreshSeconds);

  const updateList = (update: (list: Watchlist) => Watchlist) => {
    setLists((current) => current.map((list) => list.id === selectedId ? update(list) : list));
  };
  const close = () => { resolveRequest.current?.abort(); resolveRequest.current = null; setResolving(false); setNameDraft(null); setStockDraft(null); setFormError(null); };
  const addStock = (groupId: string | null) => {
    setFormError(null);
    setStockDraft({ stock: { id: crypto.randomUUID(), symbol: "" }, groupId, originalGroupId: groupId, existing: false });
  };
  const saveName = (event: FormEvent) => {
    event.preventDefault();
    if (!nameDraft || !nameDraft.name.trim()) return;
    const name = nameDraft.name.trim();
    const peers = nameDraft.kind === "list" ? lists : selected?.groups;
    if (peers?.some((item) => item.id !== nameDraft.id && item.name === name)) {
      setFormError("같은 이름이 이미 있습니다."); return;
    }
    if (nameDraft.kind === "list") {
      if (nameDraft.id === null) {
        const id = crypto.randomUUID();
        setLists((current) => [...current, { id, name, stocks: [], groups: [] }]);
        setSelectedId(id);
      } else {
        setLists((current) => current.map((list) => list.id === nameDraft.id ? { ...list, name } : list));
      }
    } else {
      const id = nameDraft.id ?? crypto.randomUUID();
      updateList((list) => ({ ...list, groups: nameDraft.id === null
        ? [...list.groups, { id, name, stocks: [] }]
        : list.groups.map((group) => group.id === id ? { ...group, name } : group) }));
    }
    close();
  };
  const saveStock = async (event: FormEvent) => {
    event.preventDefault();
    if (!selected || !stockDraft) return;
    const stock = { ...stockDraft.stock, symbol: stockDraft.stock.symbol.trim().toUpperCase() };
    if (!stock.symbol || !country || resolving) return;
    const allStocks = [...selected.stocks, ...selected.groups.flatMap((group) => group.stocks)];
    if (allStocks.some((item) => item.id !== stock.id && item.symbol === stock.symbol)) {
      setFormError("이 관심목록에 이미 등록된 종목입니다."); return;
    }
    const controller = new AbortController();
    resolveRequest.current = controller;
    const timeout = setTimeout(() => controller.abort(), 15000);
    setResolving(true); setFormError(null);
    try {
      const query = new URLSearchParams({ ticker: stock.symbol });
      const response = await fetch(`/api/watchlists/resolve?${query}`, { signal: controller.signal, cache: "no-store" });
      const meta = await response.json();
      if (!response.ok) throw new Error(meta.error ?? "미국 티커를 확인하지 못했습니다.");
      if (meta.country_code !== country || meta.ticker !== stock.symbol) throw new Error("미국 종목만 등록할 수 있습니다.");
      if (resolveRequest.current !== controller) return;
    updateList((list) => {
      if (stockDraft.existing && stockDraft.originalGroupId === stockDraft.groupId) {
        return updateStocks(list, stockDraft.groupId, (stocks) => stocks.map((item) => item.id === stock.id ? stock : item));
      }
      const removed = stockDraft.existing
        ? updateStocks(list, stockDraft.originalGroupId, (stocks) => stocks.filter((item) => item.id !== stock.id)) : list;
      return updateStocks(removed, stockDraft.groupId, (stocks) => [...stocks, stock]);
    });
    close();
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
    setRemoval({ title: "관심목록 삭제", description: `${selected.name} 목록과 그 안의 소그룹·종목을 모두 삭제합니다.`, remove: () => {
      setLists((current) => current.filter((list) => list.id !== selected.id));
      setSelectedId(next?.id ?? null);
    } });
  };

  const renderStocks = (stocks: WatchStock[], groupId: string | null) => stocks.map((stock, index) => (
    <div key={stock.id} className={styles.stockRow}>
      {editing ? <button type="button" className={styles.stockIdentity} aria-label={`${stock.symbol} 수정`} title={stock.symbol} onClick={() => {
        setFormError(null); setStockDraft({ stock: { ...stock }, groupId, originalGroupId: groupId, existing: true });
      }}><strong>{stock.symbol}</strong></button>
        : <div className={styles.stockIdentity} title={stock.symbol}><strong>{stock.symbol}</strong></div>}
      <span className={styles.price}>{formatCurrencyPrice(quotes[stock.symbol]?.price, "USD")}</span>
      <span className={styles.change} style={{ color: signColor(quotes[stock.symbol]?.change_pct) }}>{formatSignedPct(quotes[stock.symbol]?.change_pct)}</span>
      {editing ? <OrderControls label={stock.symbol} index={index} count={stocks.length}
        onMove={(direction) => updateList((list) => updateStocks(list, groupId, (items) => moveItem(items, index, direction)))}
        onDelete={() => setRemoval({ title: "종목 삭제", description: `${stock.symbol}을 관심목록에서 삭제합니다.`, remove: () => {
          updateList((list) => updateStocks(list, groupId, (items) => items.filter((item) => item.id !== stock.id)));
        } })} /> : null}
    </div>
  ));

  return <MobileFrame title="종목" showHeader={false} showMaskToggle={false}>
    {loading ? <p className={styles.notice}>관심목록 불러오는 중…</p> : null}
    {error ? <p role="alert" className={styles.formError}>{error} {!ready ? <button type="button" onClick={() => void reload()}>다시 시도</button> : null}</p> : null}
    {quoteError ? <p role="status" className={styles.notice}>{quoteError} {updatedAt ? "마지막 조회 가격을 표시합니다." : ""}</p> : null}
    <fieldset disabled={loading || saving || !ready} className={styles.editor}>
    <div className={`${styles.watchlist} ${editing ? styles.editing : ""}`}>
      <div className={styles.toolbar}>
        <nav className={styles.listSelector} aria-label="관심목록 선택">
          {lists.map((list) => <button key={list.id} type="button" aria-pressed={list.id === selectedId} className={styles.listChip}
            onClick={() => setSelectedId(list.id)}>{list.name}</button>)}
        </nav>
        <button type="button" className={styles.iconButton} aria-label="관심목록 추가" onClick={() => { setFormError(null); setNameDraft({ kind: "list", id: null, name: "" }); }}><IconPlus size={21} /></button>
        {dirty ? <button type="button" className={styles.editButton} onClick={() => void save()}>{saving ? "저장 중…" : "저장"}</button> : null}
        {selected ? <button type="button" className={styles.editButton} aria-pressed={editing} onClick={() => setEditing((current) => !current)}>{editing ? "완료" : "편집"}</button> : null}
      </div>
      {!selected ? <div className={styles.emptyState}>
        <p>자주 보는 종목을 관심목록으로 모아보세요.</p>
        <button type="button" className="btn btn-primary" onClick={() => { setFormError(null); setNameDraft({ kind: "list", id: null, name: "" }); }}>관심목록 추가</button>
      </div> : <>
        {editing || stockCount === 0 ? <div className={styles.actions}>
          <button type="button" onClick={() => addStock(null)}><IconPlus size={16} /> 종목</button>
          <button type="button" onClick={() => { setFormError(null); setNameDraft({ kind: "group", id: null, name: "" }); }}><IconPlus size={16} /> 소그룹</button>
          <span className={styles.count}>{stockCount}종목</span>
        </div> : null}
        {updatedAt ? <span className={styles.updatedAt}>{updatedAt.toLocaleTimeString("ko-KR")} 기준</span> : null}
        <div className={styles.columnHeader}><span>티커</span><span>현재가</span><span>변동%</span>{editing ? <span>순서·삭제</span> : null}</div>
        {editing ? <div className={styles.groupHeader}>
          <button type="button" className={styles.renameButton} onClick={() => { setFormError(null); setNameDraft({ kind: "list", id: selected.id, name: selected.name }); }}><IconPencil size={15} /> {selected.name}</button>
          <OrderControls label={selected.name} index={lists.findIndex((list) => list.id === selected.id)} count={lists.length} onMove={(direction) => setLists((current) => moveItem(current, current.findIndex((list) => list.id === selected.id), direction))} onDelete={removeList} />
        </div> : null}
        {renderStocks(selected.stocks, null)}
        {selected.groups.map((group, index) => <section key={group.id} aria-label={group.name}>
          <div className={styles.groupHeader}>
            {editing ? <button type="button" className={styles.renameButton} onClick={() => { setFormError(null); setNameDraft({ kind: "group", id: group.id, name: group.name }); }}><IconPencil size={15} /> {group.name}</button>
              : <h2>{group.name} <span>{group.stocks.length}</span></h2>}
            {editing ? <OrderControls label={group.name} index={index} count={selected.groups.length}
              onMove={(direction) => updateList((list) => ({ ...list, groups: moveItem(list.groups, index, direction) }))}
              onDelete={() => setRemoval({ title: "소그룹 삭제", description: `${group.name} 그룹과 그 안의 종목 ${group.stocks.length}개를 삭제합니다.`, remove: () => updateList((list) => ({ ...list, groups: list.groups.filter((item) => item.id !== group.id) })) })} /> : null}
            <button type="button" className={styles.iconButton} aria-label={`${group.name}에 종목 추가`} onClick={() => addStock(group.id)}><IconPlus size={18} /></button>
          </div>
          {renderStocks(group.stocks, group.id)}
          {group.stocks.length === 0 ? <p className={styles.groupEmpty}>종목을 추가하세요.</p> : null}
        </section>)}
        {selected.stocks.length === 0 && selected.groups.length === 0 ? <p className={styles.groupEmpty}>종목이나 소그룹을 추가하세요.</p> : null}
      </>}
    </div>
    <AppModal open={nameDraft !== null} title={`${nameDraft?.kind === "group" ? "소그룹" : "관심목록"} ${nameDraft?.id ? "이름 수정" : "추가"}`} onClose={close}
      footer={<><button type="button" className="btn btn-outline-secondary" onClick={close}>취소</button><button type="submit" form="watchlist-name-form" className="btn btn-primary" disabled={!nameDraft?.name.trim()}>적용</button></>}>
      <form id="watchlist-name-form" onSubmit={saveName}>
        <label className={styles.field}>이름<input autoFocus required className="form-control" value={nameDraft?.name ?? ""} onChange={(event) => { if (nameDraft) setNameDraft({ ...nameDraft, name: event.target.value }); setFormError(null); }} /></label>
        {formError ? <p role="alert" className={styles.formError}>{formError}</p> : null}
      </form>
    </AppModal>
    <AppModal open={stockDraft !== null} title={`종목 ${stockDraft?.existing ? "수정" : "추가"}`} onClose={close}
      footer={<><button type="button" className="btn btn-outline-secondary" onClick={close}>취소</button><button type="submit" form="watchlist-stock-form" className="btn btn-primary" disabled={!stockDraft?.stock.symbol.trim() || resolving}>{resolving ? "확인 중…" : "적용"}</button></>}>
      <form id="watchlist-stock-form" onSubmit={(event) => void saveStock(event)} className={styles.form}>
        <label className={styles.field}>미국 티커<input disabled={resolving} autoFocus required className="form-control" autoCapitalize="characters" autoCorrect="off" spellCheck={false} placeholder="LITE / QQQM" value={stockDraft?.stock.symbol ?? ""} onChange={(event) => { if (stockDraft) setStockDraft({ ...stockDraft, stock: { ...stockDraft.stock, symbol: event.target.value } }); setFormError(null); }} /></label>

        <label className={styles.field}>소그룹<select disabled={resolving} className="form-select" value={stockDraft?.groupId ?? ""} onChange={(event) => { if (stockDraft) setStockDraft({ ...stockDraft, groupId: event.target.value || null }); }}>
          <option value="">그룹 없음</option>{selected?.groups.map((group) => <option key={group.id} value={group.id}>{group.name}</option>)}
        </select></label>
        {formError ? <p role="alert" className={styles.formError}>{formError}</p> : null}
      </form>
    </AppModal>
    <AppModal open={removal !== null} title={removal?.title ?? "삭제"} onClose={() => setRemoval(null)}
      footer={<><button type="button" className="btn btn-outline-secondary" onClick={() => setRemoval(null)}>취소</button><button type="button" className="btn btn-danger" onClick={() => { removal?.remove(); setRemoval(null); }}>삭제</button></>}>
      <p>{removal?.description}</p>
    </AppModal>
    </fieldset>
  </MobileFrame>;
}
