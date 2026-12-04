"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ColDef } from "ag-grid-community";

import { stockNameColumn, tickerColumn } from "@/lib/grid-cells";
import { formatPoolLabel, type PoolLabelSource } from "@/lib/pool-label";
import { formatCurrencyPrice } from "@/lib/price-format";

import { holdingMetricColumns } from "../assets/holding-metric-columns";
import AccountSelect, { type AccountOptionBase } from "../components/AccountSelect";
import { readRememberedMomentumEtfAccountId, writeRememberedMomentumEtfAccountId } from "../components/account-selection";
import { AppAgGrid } from "../components/AppAgGrid";
import { createAppGridTheme } from "../components/app-grid-theme";
import { PageFrame } from "../components/PageFrame";
import { useToast } from "../components/ToastProvider";
import {
  CURRENCY_BY_COUNTRY,
  TradeDetailModal,
  TradeSignalCell,
  buildTradeSignal,
  useTradeSignalModals,
  type TradeSignal,
  type View as TradeView,
} from "../strategy-trade/StrategyTradeClient";

// 코어 사고팔기 — 코어(포트폴리오 전략)는 계속 보유하고, 계좌의 사고팔기 종목은 사고팔기 설정대로 굴린다.
// 적립·보충 판정은 백엔드(`core/strategy/core_trade.py`)가 정하고, 주문은 증권사 앱에서 직접 낸다.

const gridTheme = createAppGridTheme();

type PoolOption = PoolLabelSource & { country_code?: string | null };
type UniverseRow = { ticker: string; name: string; daily_change_pct: number | null };

type CoreSettings = { pool: string | null; principal: number | null; floor_pct: number | null };
type CoreView = {
  /** 계좌 설정에서 코어 사고팔기를 켠 계좌. */
  account_options: Array<AccountOptionBase & { country_code: string }>;
  account_id: string | null;
  /** 고른 계좌의 저장된 코어 설정 — 계좌가 없으면 null. */
  settings: CoreSettings | null;
  /** 코어 계산을 못 한 이유(사고팔기 회차 확인 실패 등) — 화면에 그대로 보여 준다. */
  error?: string;
  summary: {
    total_value: number;
    core_value: number;
    trade_value: number;
    cash: number;
    reserve: number;
    realized_excess: number;
    spare_cash: number;
    sellable_core: number;
    action: "accumulate" | "replenish" | null;
    amount: number;
    /** 매수선에 닿았는데 현금이 모자라 못 산 사고팔기 회차 — 보충 매도와 짝. */
    blocked_buys: Array<{ ticker: string; name: string; round: number; quantity: number; amount: number }>;
  } | null;
  core: Array<{ ticker: string; weight_pct: number; price: number; quantity: number; value: number; trade_quantity: number }>;
};

type CoreRow = {
  ticker: string;
  name: string;
  currency: string;
  daily_change_pct?: number;
  current_price_num?: number;
  weight_pct: number;
  core_weight_pct: number | null;
  quantity?: number;
  value: number | null;
  trade_quantity: number | null;
};

type TradeRow = {
  ticker: string;
  name: string;
  currency: string;
  strategy_id: string;
  daily_change_pct?: number;
  current_price_num?: number;
  held_label: string;
  value: number | null;
  tradeSignal?: TradeSignal;
};

const { dailyChange, currentPrice, quantity } = holdingMetricColumns<CoreRow>(true);
const tradeMetrics = holdingMetricColumns<TradeRow>(true);

/** 계좌 통화 금액 컬럼 — 코어·사고팔기 표가 같이 쓴다. */
function amountColumn<T extends { value: number | null; currency: string }>(): ColDef<T> {
  return {
    colId: "value", headerName: "평가 금액", width: 124, type: "rightAligned",
    valueGetter: ({ data }) => data?.value,
    valueFormatter: ({ value, data }) => (value == null || !data ? "-" : formatCurrencyPrice(Number(value), data.currency)),
  };
}

function SummaryItem({ label, value, title }: { label: string; value: string; title: string }) {
  return (
    <div className="appLabeledField" title={title}>
      <span className="appLabeledFieldLabel">{label}</span>
      <span style={{ fontWeight: 700, whiteSpace: "nowrap" }}>{value}</span>
    </div>
  );
}

const ACTION_WORDS = { accumulate: "이익 적립", replenish: "현금 보충" } as const;

export function CoreTradeClient() {
  const toast = useToast();
  const [view, setView] = useState<TradeView | null>(null);
  const [loading, setLoading] = useState(true);
  const requestSeqRef = useRef(0);
  const [poolOptions, setPoolOptions] = useState<PoolOption[]>([]);
  const [coreView, setCoreView] = useState<CoreView | null>(null);
  // 코어 설정 입력 — 저장 전까지 화면 안에서만 바뀐다.
  const [corePool, setCorePool] = useState("");
  const [principal, setPrincipal] = useState("");
  const [floorPct, setFloorPct] = useState("");
  const [saving, setSaving] = useState(false);
  const [universe, setUniverse] = useState<UniverseRow[]>([]);
  const [portfolioWeights, setPortfolioWeights] = useState<{ ticker: string; weight_pct: number }[]>([]);
  const [detail, setDetail] = useState<{ strategyId: string; ticker: string } | null>(null);

  const applyCoreView = useCallback((next: CoreView) => {
    setCoreView(next);
    setCorePool(next.settings?.pool ?? "");
    setPrincipal(next.settings?.principal == null ? "" : String(next.settings.principal));
    setFloorPct(next.settings?.floor_pct == null ? "" : String(next.settings.floor_pct));
  }, []);

  const load = useCallback(
    async (accountId: string | null, remembered = false) => {
      const seq = ++requestSeqRef.current;
      setLoading(true);
      try {
        const query = accountId ? `?account_id=${encodeURIComponent(accountId)}` : "";
        const resp = await fetch(`/api/strategy-core-trade${query}`, { cache: "no-store" });
        const payload = await resp.json();
        if (seq !== requestSeqRef.current) return;
        // 기억해 둔 계좌가 코어 사고팔기 계좌가 아니면 첫 계좌로 연다(다른 화면과 같은 방식).
        if (!resp.ok && remembered) return await load(null);
        if (!resp.ok) throw new Error(payload?.error ?? "코어 사고팔기 현황을 불러오지 못했습니다.");
        const next = payload as CoreView;
        applyCoreView(next);
        if (next.account_id === null) return;
        writeRememberedMomentumEtfAccountId(next.account_id);
        // 사고팔기 표·상세 모달은 사고팔기 화면과 같은 데이터를 쓴다.
        const tradeResp = await fetch(`/api/strategy-trade?account_id=${encodeURIComponent(next.account_id)}`, { cache: "no-store" });
        const tradePayload = await tradeResp.json();
        if (seq !== requestSeqRef.current) return;
        if (!tradeResp.ok) throw new Error(tradePayload?.error ?? "사고팔기 현황을 불러오지 못했습니다.");
        setView(tradePayload as TradeView);
      } catch (error) {
        if (seq === requestSeqRef.current) toast.error(error instanceof Error ? error.message : "코어 사고팔기 현황을 불러오지 못했습니다.");
      } finally {
        if (seq === requestSeqRef.current) setLoading(false);
      }
    },
    [toast, applyCoreView],
  );
  const signalModals = useTradeSignalModals(view, () => load(view?.account_id ?? null));

  useEffect(() => {
    void load(readRememberedMomentumEtfAccountId(), true);
  }, [load]);

  // 코어로 고를 종목풀 — 합성 슬리브와 같은 목록(국가 포함)을 쓴다.
  useEffect(() => {
    let alive = true;
    void (async () => {
      try {
        const resp = await fetch("/api/strategy-mix/meta", { cache: "no-store" });
        const payload = await resp.json();
        if (!resp.ok || payload.error) throw new Error(payload.error ?? "종목풀 목록을 불러오지 못했습니다.");
        if (alive) setPoolOptions(payload.pool_options as PoolOption[]);
      } catch (error) {
        if (alive) toast.error(error instanceof Error ? error.message : "종목풀 목록을 불러오지 못했습니다.");
      }
    })();
    return () => {
      alive = false;
    };
  }, [toast]);

  // 고른 풀의 포트폴리오 전략 — 종목명·일간과, 저장 전 미리보기용 종목·비중. 편집은 포트폴리오 전략 화면에서 한다.
  useEffect(() => {
    if (!corePool) {
      setUniverse([]);
      setPortfolioWeights([]);
      return;
    }
    let alive = true;
    void (async () => {
      try {
        const resp = await fetch(`/api/strategy-portfolio?pool=${encodeURIComponent(corePool)}`, { cache: "no-store" });
        const payload = await resp.json();
        if (!resp.ok || payload.error) throw new Error(payload.error ?? "포트폴리오 전략을 불러오지 못했습니다.");
        if (!alive) return;
        setUniverse(payload.universe as UniverseRow[]);
        setPortfolioWeights(payload.settings.weights);
      } catch (error) {
        if (alive) toast.error(error instanceof Error ? error.message : "포트폴리오 전략을 불러오지 못했습니다.");
      }
    })();
    return () => {
      alive = false;
    };
  }, [corePool, toast]);

  const currency = view?.country_code ? CURRENCY_BY_COUNTRY[view.country_code] : undefined;
  const countryPools = useMemo(
    () => poolOptions.filter((option) => (option.country_code ?? "") === (view?.country_code ?? "")),
    [poolOptions, view?.country_code],
  );
  const savedSettings = coreView?.settings;
  const dirty =
    corePool !== (savedSettings?.pool ?? "") ||
    principal !== (savedSettings?.principal == null ? "" : String(savedSettings.principal)) ||
    floorPct !== (savedSettings?.floor_pct == null ? "" : String(savedSettings.floor_pct));

  const save = async () => {
    if (!view?.account_id) return;
    setSaving(true);
    try {
      const resp = await fetch("/api/strategy-core-trade", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          account_id: view.account_id,
          core_trade_pool: corePool,
          core_trade_principal: principal,
          core_trade_floor_pct: floorPct,
        }),
      });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload?.error ?? "코어 설정을 저장하지 못했습니다.");
      applyCoreView(payload as CoreView);
      toast.success("코어 설정을 저장했습니다.");
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "코어 설정을 저장하지 못했습니다.");
    } finally {
      setSaving(false);
    }
  };

  const coreRows = useMemo((): CoreRow[] => {
    if (!currency) return [];
    const names = new Map(universe.map((row) => [row.ticker, row]));
    // 저장된 풀이면 백엔드 계산값, 저장 전 다른 풀을 고른 중이면 그 풀의 종목·비중만 보여 준다.
    const computed = coreView?.summary && coreView.settings?.pool === corePool ? coreView : null;
    if (computed?.summary) {
      const coreValue = computed.summary.core_value;
      return computed.core.map((row) => ({
        ticker: row.ticker,
        name: names.get(row.ticker)?.name ?? "",
        currency,
        daily_change_pct: names.get(row.ticker)?.daily_change_pct ?? undefined,
        current_price_num: row.price,
        weight_pct: row.weight_pct,
        core_weight_pct: coreValue > 0 ? (row.value / coreValue) * 100 : null,
        quantity: row.quantity,
        value: row.value,
        trade_quantity: row.trade_quantity,
      }));
    }
    return portfolioWeights.map((row) => ({
      ticker: row.ticker,
      name: names.get(row.ticker)?.name ?? "",
      currency,
      daily_change_pct: names.get(row.ticker)?.daily_change_pct ?? undefined,
      weight_pct: row.weight_pct,
      core_weight_pct: null,
      value: null,
      trade_quantity: null,
    }));
  }, [coreView, corePool, universe, portfolioWeights, currency]);

  const tradeRows = useMemo((): TradeRow[] => {
    if (!view || !currency) return [];
    const strategies = new Map(view.strategies.map((strategy) => [strategy.strategy_id, strategy]));
    return view.configs.map((config) => {
      const strategy = strategies.get(config.strategy_id);
      const status = strategy && "status" in strategy ? strategy.status : undefined;
      return {
        ticker: config.ticker,
        name: config.name,
        currency,
        strategy_id: config.strategy_id,
        daily_change_pct: config.change_pct ?? undefined,
        current_price_num: config.price ?? undefined,
        held_label: status ? `${status.held_count} / ${config.rounds}` : "-",
        value: status && config.price != null ? status.held_quantity * config.price : null,
        tradeSignal: buildTradeSignal(config.mode === "disabled" ? undefined : status),
      };
    });
  }, [view, currency]);

  const coreColumns = useMemo(
    (): ColDef<CoreRow>[] => [
      tickerColumn<CoreRow>(),
      stockNameColumn<CoreRow>(),
      dailyChange,
      currentPrice,
      {
        colId: "weight_pct", headerName: "설정 비중", headerTooltip: "포트폴리오 전략에 저장된 코어 안 비중",
        width: 90, type: "rightAligned",
        valueGetter: ({ data }) => data?.weight_pct,
        valueFormatter: ({ value }) => (value == null ? "-" : `${Number(value).toFixed(2)}%`),
      },
      {
        colId: "core_weight_pct", headerName: "현재 비중", headerTooltip: "지금 코어 평가액 안에서 이 종목의 비중",
        width: 90, type: "rightAligned",
        valueGetter: ({ data }) => data?.core_weight_pct,
        valueFormatter: ({ value }) => (value == null ? "-" : `${Number(value).toFixed(2)}%`),
      },
      { ...quantity, headerName: "보유수량", width: 88 },
      amountColumn<CoreRow>(),
      {
        colId: "trade_quantity", headerName: "오늘의 액션", headerTooltip: "매수 = 사고팔기 이익 적립, 매도 = 사고팔기 현금 보충",
        width: 150, type: "rightAligned",
        valueGetter: ({ data }) => data?.trade_quantity,
        cellRenderer: ({ value }: { value?: number | null }) => {
          if (value == null) return "-";
          if (value === 0) return <span style={{ color: "var(--text-muted)" }}>-</span>;
          const buy = value > 0;
          return (
            <span style={{ color: buy ? "var(--up-color, #d64545)" : "var(--down-color, #2f6fd0)", fontWeight: 700 }}>
              {buy ? "매수" : "매도"} {Math.abs(value).toLocaleString("ko-KR")}주
            </span>
          );
        },
      },
    ],
    [],
  );

  const tradeColumns = useMemo(
    (): ColDef<TradeRow>[] => [
      tickerColumn<TradeRow>(),
      stockNameColumn<TradeRow>(),
      tradeMetrics.dailyChange,
      tradeMetrics.currentPrice,
      { field: "held_label", headerName: "보유", headerTooltip: "보유 회차 / 저장된 전체 회차", width: 70, type: "rightAligned" },
      amountColumn<TradeRow>(),
      {
        colId: "tradeSignal", headerName: "신호",
        headerTooltip: "다음 판정(아침·마감 전, 구간마다 한 번)에 나갈 신호 — 사고팔기 화면과 같은 값",
        width: 200, minWidth: 160, cellStyle: { display: "flex", alignItems: "center" },
        valueGetter: ({ data }) => data?.tradeSignal?.sortKey ?? null,
        tooltipValueGetter: ({ data }) => data?.tradeSignal?.tooltip,
        cellRenderer: ({ data }: { data?: TradeRow }) =>
          data ? (
            <TradeSignalCell
              item={data.tradeSignal}
              ticker={data.ticker}
              onOpen={() => setDetail({ strategyId: data.strategy_id, ticker: data.ticker })}
            />
          ) : null,
      },
    ],
    [],
  );

  if (coreView?.account_id === null) {
    return (
      <PageFrame title="코어 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>
          코어 사고팔기를 켠 계좌가 없습니다 — 계좌 설정에서 사고팔기를 켠 계좌에 코어 사고팔기를 켜세요.
        </div>
      </PageFrame>
    );
  }
  if (!coreView || !view || view.account_id === null) {
    return (
      <PageFrame title="코어 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>불러오는 중…</div>
      </PageFrame>
    );
  }
  if (!currency) {
    return (
      <PageFrame title="코어 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>지원하지 않는 계좌 국가입니다: {view.country_code ?? "-"}</div>
      </PageFrame>
    );
  }

  const summary = coreView?.summary ?? null;
  const money = (value: number | null | undefined) => (value == null ? "-" : formatCurrencyPrice(value, currency));
  const corePctText =
    summary && summary.total_value > 0 ? ` (${((summary.core_value / summary.total_value) * 100).toFixed(1)}%)` : "";
  const actionText = summary?.action ? `${ACTION_WORDS[summary.action]} ${money(summary.amount)}` : "없음";

  return (
    <PageFrame title="코어 사고팔기" fullWidth>
      <div className="appPageStack">
        <section className="appSection">
          <div className="card appCard">
            <div className="card-body appCardBodyTight">
              <div className="appMainHeader">
                <div className="appMainHeaderLeft" style={{ flexWrap: "wrap", gap: 12 }}>
                  <AccountSelect
                    accounts={coreView.account_options}
                    value={view.account_id}
                    onChange={(next) => void load(next)}
                    disabled={loading || saving}
                  />
                  <label className="appLabeledField">
                    <span className="appLabeledFieldLabel">코어 (포트폴리오 전략)</span>
                    <select
                      className="form-select form-select-sm"
                      style={{ width: "auto" }}
                      value={corePool}
                      disabled={saving}
                      onChange={(event) => setCorePool(event.target.value)}
                    >
                      {/* 저장 전(미설정)에만 빈 자리를 둔다 — 없으면 첫 풀이 고른 것처럼 보인다. */}
                      {corePool === "" ? <option value="" disabled>선택</option> : null}
                      {countryPools.map((option) => (
                        <option key={option.ticker_type} value={option.ticker_type}>
                          {formatPoolLabel(option)}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="appLabeledField" title="사고팔기에 쓰는 돈의 기준 — 현금 + 사고팔기 매입원가가 이 금액을 넘는 실현이익을 코어로 옮긴다.">
                    <span className="appLabeledFieldLabel">사고팔기 원금(만원)</span>
                    <input
                      className="form-control form-control-sm"
                      type="number" min={0} step="any" style={{ width: "9rem" }}
                      value={principal}
                      disabled={saving}
                      onChange={(event) => setPrincipal(event.target.value)}
                    />
                  </label>
                  <label className="appLabeledField" title="사고팔기 현금을 보충할 때도 코어를 이 비중 아래로는 팔지 않는다.">
                    <span className="appLabeledFieldLabel">코어 최소 비중(%)</span>
                    <input
                      className="form-control form-control-sm"
                      type="number" min={0} max={100} step="any" style={{ width: "6rem" }}
                      value={floorPct}
                      disabled={saving}
                      onChange={(event) => setFloorPct(event.target.value)}
                    />
                  </label>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={!dirty || saving}
                    onClick={() => void save()}
                    style={{ alignSelf: "flex-end" }}
                  >
                    {saving ? "저장 중…" : "저장"}
                  </button>
                </div>
              </div>
              {coreView.error ? (
                <div style={{ color: "var(--up-color, #d64545)", fontWeight: 600, marginTop: 12 }}>{coreView.error}</div>
              ) : null}
              <div className="d-flex flex-wrap" style={{ gap: 24, marginTop: 12 }}>
                <SummaryItem label="합계 평가액" value={money(summary?.total_value)} title="코어 + 사고팔기 보유 + 현금(계좌 통화)" />
                <SummaryItem label="코어 평가액" value={`${money(summary?.core_value)}${corePctText}`} title="코어 종목 평가액과 합계 대비 비중" />
                <SummaryItem label="사고팔기 평가액" value={money(summary?.trade_value)} title="계좌 사고팔기 종목의 보유 평가액" />
                <SummaryItem label="현금" value={money(summary?.cash)} title="계좌 통화 예수금" />
                <SummaryItem label="다음 회차 몫" value={money(summary?.reserve)} title="사고팔기 종목들의 다음 회차 매수 금액 합 — 이만큼은 현금으로 남겨 둔다" />
                <SummaryItem label="실현 초과분" value={money(summary?.realized_excess)} title="현금 + 사고팔기 매입원가 − 사고팔기 원금" />
                <SummaryItem label="보충 가능 코어" value={money(summary?.sellable_core)} title="코어 최소 비중까지 팔 수 있는 금액" />
                <SummaryItem label="오늘의 코어 액션" value={summary ? actionText : "-"} title="이익 적립 = min(실현 초과분, 현금 − 다음 회차 몫), 현금 보충 = 못 산 회차 금액 − 현금(최소 비중까지)" />
                {summary && summary.blocked_buys.length > 0 ? (
                  <SummaryItem
                    label="보충 뒤 매수"
                    value={summary.blocked_buys.map((buy) => `${buy.name} ${buy.round}호 ${buy.quantity}주`).join(", ")}
                    title="매수선에 닿았는데 현금이 모자라 못 산 사고팔기 회차 — 코어를 판 뒤 산다"
                  />
                ) : null}
              </div>
            </div>
          </div>
        </section>

        <section className="appSection">
          <div className="card appCard">
            <div className="card-body appCardBodyTight">
              <h2 style={{ fontSize: "var(--fs-lg)", fontWeight: 800, margin: "0 0 8px" }}>코어</h2>
              {corePool ? (
                <AppAgGrid<CoreRow>
                  rowData={coreRows}
                  columnDefs={coreColumns}
                  theme={gridTheme}
                  minHeight={0}
                  height="auto"
                  gridOptions={{ domLayout: "autoHeight" }}
                  getRowId={({ data }) => data.ticker}
                />
              ) : (
                <div className="tableMuted">코어로 쓸 포트폴리오 전략의 종목풀을 고르세요.</div>
              )}
            </div>
          </div>
        </section>

        <section className="appSection">
          <div className="card appCard">
            <div className="card-body appCardBodyTight">
              <h2 style={{ fontSize: "var(--fs-lg)", fontWeight: 800, margin: "0 0 8px" }}>사고팔기</h2>
              {tradeRows.length ? (
                <AppAgGrid<TradeRow>
                  rowData={tradeRows}
                  columnDefs={tradeColumns}
                  theme={gridTheme}
                  minHeight={0}
                  height="auto"
                  gridOptions={{ domLayout: "autoHeight" }}
                  getRowId={({ data }) => data.strategy_id}
                />
              ) : (
                <div className="tableMuted">이 계좌에 등록된 사고팔기 종목이 없습니다 — 사고팔기 화면에서 등록하세요.</div>
              )}
            </div>
          </div>
        </section>
      </div>

      <TradeDetailModal
        view={view}
        strategyId={detail?.strategyId}
        ticker={detail?.ticker}
        open={detail !== null}
        onClose={() => setDetail(null)}
        onOpenSignal={signalModals.openSignal}
        onOpenFailure={signalModals.openFailure}
        onSignalSent={() => load(view.account_id)}
      />
      {signalModals.modals}
    </PageFrame>
  );
}
