"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ColDef } from "ag-grid-community";

import { stockNameColumn, tickerColumn } from "@/lib/grid-cells";
import { formatPoolLabel, type PoolLabelSource } from "@/lib/pool-label";

import { holdingMetricColumns } from "../assets/holding-metric-columns";
import AccountSelect from "../components/AccountSelect";
import { readRememberedTradeAccountId, writeRememberedTradeAccountId } from "../components/account-selection";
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

// 코어 사고팔기 — 코어(포트폴리오 전략)는 계속 보유하고, 나머지로 계좌의 사고팔기 종목을 굴린다.
// 1단계: 화면만. 코어 설정 저장·코어 보유·오늘의 액션은 백엔드 연결 단계에서 채운다.

const gridTheme = createAppGridTheme();

type PoolOption = PoolLabelSource & { country_code?: string | null };
type PortfolioSettings = { pool: string; weights: { ticker: string; weight_pct: number }[] };
type UniverseRow = { ticker: string; name: string; current_price: number | null; daily_change_pct: number | null };

type CoreRow = {
  ticker: string;
  name: string;
  currency: string;
  daily_change_pct?: number;
  current_price_num?: number;
  /** 계좌 기준 목표 비중(%) — 포트폴리오 설정 비중 × 코어 비중. */
  target_weight_pct: number | null;
  quantity?: number;
  valuation_krw?: number;
  weight_pct?: number;
  action: string | null;
};

type TradeRow = {
  ticker: string;
  name: string;
  currency: string;
  strategy_id: string;
  daily_change_pct?: number;
  current_price_num?: number;
  held_label: string;
  valuation_krw?: number;
  tradeSignal?: TradeSignal;
};

const { dailyChange, currentPrice, quantity, valuation, weight } = holdingMetricColumns<CoreRow>(true);
const tradeMetrics = holdingMetricColumns<TradeRow>(true);

function SummaryItem({ label, value, title }: { label: string; value: string; title: string }) {
  return (
    <div className="appLabeledField" title={title}>
      <span className="appLabeledFieldLabel">{label}</span>
      <span style={{ fontWeight: 700, whiteSpace: "nowrap" }}>{value}</span>
    </div>
  );
}

function formatKrwAmount(value: number | null): string {
  return value == null ? "-" : `${Math.round(value).toLocaleString("ko-KR")}원`;
}

export function CoreTradeClient() {
  const toast = useToast();
  const [view, setView] = useState<TradeView | null>(null);
  const [loading, setLoading] = useState(true);
  const requestSeqRef = useRef(0);
  const [poolOptions, setPoolOptions] = useState<PoolOption[]>([]);
  // 코어 설정 — 백엔드 연결 전이라 화면 안에서만 바뀐다.
  const [corePool, setCorePool] = useState("");
  const [corePct, setCorePct] = useState("");
  const [coreFloorPct, setCoreFloorPct] = useState("");
  const [portfolio, setPortfolio] = useState<{ settings: PortfolioSettings; universe: UniverseRow[] } | null>(null);
  const [detail, setDetail] = useState<{ strategyId: string; ticker: string } | null>(null);

  const load = useCallback(
    async (accountId: string | null, remembered = false) => {
      const seq = ++requestSeqRef.current;
      setLoading(true);
      try {
        const query = accountId ? `?account_id=${encodeURIComponent(accountId)}` : "";
        const resp = await fetch(`/api/strategy-trade${query}`, { cache: "no-store" });
        const payload = await resp.json();
        if (seq !== requestSeqRef.current) return;
        // 기억해 둔 계좌가 더는 운영 가능한 계좌가 아니면 첫 계좌로 연다(사고팔기 화면과 같은 방식).
        if (!resp.ok && remembered) return await load(null);
        if (!resp.ok) throw new Error(payload?.error ?? "운용 현황을 불러오지 못했습니다.");
        setView(payload as TradeView);
        writeRememberedTradeAccountId((payload as TradeView).account_id);
      } catch (error) {
        if (seq === requestSeqRef.current) toast.error(error instanceof Error ? error.message : "운용 현황을 불러오지 못했습니다.");
      } finally {
        if (seq === requestSeqRef.current) setLoading(false);
      }
    },
    [toast],
  );
  const signalModals = useTradeSignalModals(view, () => load(view?.account_id ?? null));

  useEffect(() => {
    void load(readRememberedTradeAccountId(), true);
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

  // 고른 풀의 포트폴리오 전략 설정(종목·비중) — 편집은 포트폴리오 전략 화면에서 한다.
  useEffect(() => {
    if (!corePool) {
      setPortfolio(null);
      return;
    }
    let alive = true;
    void (async () => {
      try {
        const resp = await fetch(`/api/strategy-portfolio?pool=${encodeURIComponent(corePool)}`, { cache: "no-store" });
        const payload = await resp.json();
        if (!resp.ok || payload.error) throw new Error(payload.error ?? "포트폴리오 전략을 불러오지 못했습니다.");
        if (alive) setPortfolio({ settings: payload.settings, universe: payload.universe });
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
  const corePctValue = corePct === "" ? null : Number(corePct);

  const coreRows = useMemo((): CoreRow[] => {
    if (!portfolio || !currency) return [];
    const universe = new Map(portfolio.universe.map((row) => [row.ticker, row]));
    return portfolio.settings.weights.map((row) => {
      const meta = universe.get(row.ticker);
      return {
        ticker: row.ticker,
        name: meta?.name ?? "",
        currency,
        daily_change_pct: meta?.daily_change_pct ?? undefined,
        current_price_num: meta?.current_price ?? undefined,
        target_weight_pct: corePctValue == null ? null : (row.weight_pct * corePctValue) / 100,
        action: null,
      };
    });
  }, [portfolio, currency, corePctValue]);

  const tradeRows = useMemo((): TradeRow[] => {
    if (!view || !currency) return [];
    const strategies = new Map(view.strategies.map((strategy) => [strategy.strategy_id, strategy]));
    return view.configs.map((config) => {
      const strategy = strategies.get(config.strategy_id);
      const status = strategy && "status" in strategy ? strategy.status : undefined;
      const valuationKrw =
        status && config.price != null && view.krw_rate != null ? status.held_quantity * config.price * view.krw_rate : undefined;
      return {
        ticker: config.ticker,
        name: config.name,
        currency,
        strategy_id: config.strategy_id,
        daily_change_pct: config.change_pct ?? undefined,
        current_price_num: config.price ?? undefined,
        held_label: status ? `${status.held_count} / ${config.rounds}` : "-",
        valuation_krw: valuationKrw,
        tradeSignal: buildTradeSignal(config.mode === "disabled" ? undefined : status),
      };
    });
  }, [view, currency]);
  const tradeValuationKrw = tradeRows.every((row) => row.valuation_krw != null)
    ? tradeRows.reduce((sum, row) => sum + (row.valuation_krw ?? 0), 0)
    : null;

  const coreColumns = useMemo(
    (): ColDef<CoreRow>[] => [
      tickerColumn<CoreRow>(),
      stockNameColumn<CoreRow>(),
      dailyChange,
      currentPrice,
      {
        colId: "target_weight_pct", headerName: "목표 비중", headerTooltip: "포트폴리오 전략 비중 × 코어 비중(계좌 기준)",
        width: 90, type: "rightAligned",
        valueGetter: ({ data }) => data?.target_weight_pct,
        valueFormatter: ({ value }) => (value == null ? "-" : `${Number(value).toFixed(2)}%`),
      },
      { ...weight, headerName: "현재 비중" },
      { ...quantity, headerName: "보유수량", width: 88 },
      valuation,
      {
        colId: "action", headerName: "오늘의 액션", headerTooltip: "매수 = 사고팔기 이익 적립, 매도 = 사고팔기 현금 보충",
        width: 160, valueGetter: ({ data }) => data?.action ?? "-",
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
      tradeMetrics.valuation,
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

  if (loading && !view) {
    return (
      <PageFrame title="코어 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>불러오는 중…</div>
      </PageFrame>
    );
  }
  if (!view || view.account_id === null) {
    return (
      <PageFrame title="코어 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>
          코어 사고팔기를 운영할 계좌가 없습니다 — 계좌 설정에서 운영 계좌에 증권사 API(나무·메리츠)를 연동하세요.
        </div>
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

  return (
    <PageFrame title="코어 사고팔기" fullWidth>
      <div className="appPageStack">
        <section className="appSection">
          <div className="card appCard">
            <div className="card-body appCardBodyTight">
              <div className="appMainHeader">
                <div className="appMainHeaderLeft" style={{ flexWrap: "wrap", gap: 12 }}>
                  <AccountSelect
                    accounts={view.account_options}
                    value={view.account_id}
                    onChange={(next) => void load(next)}
                    disabled={loading}
                  />
                  <label className="appLabeledField">
                    <span className="appLabeledFieldLabel">코어 (포트폴리오 전략)</span>
                    <select
                      className="form-select form-select-sm"
                      style={{ width: "auto" }}
                      value={corePool}
                      onChange={(event) => setCorePool(event.target.value)}
                    >
                      <option value="">종목풀</option>
                      {countryPools.map((option) => (
                        <option key={option.ticker_type} value={option.ticker_type}>
                          {formatPoolLabel(option)}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="appLabeledField" title="계좌 평가액 중 코어 몫 — 나머지는 현금과 사고팔기 몫이다.">
                    <span className="appLabeledFieldLabel">코어 비중(%)</span>
                    <input
                      className="form-control form-control-sm"
                      type="number" min={0} max={100} step="any" style={{ width: "6rem" }}
                      value={corePct}
                      onChange={(event) => setCorePct(event.target.value)}
                    />
                  </label>
                  <label className="appLabeledField" title="사고팔기 현금을 보충할 때도 코어를 이 비중 아래로는 팔지 않는다.">
                    <span className="appLabeledFieldLabel">코어 최소 비중(%)</span>
                    <input
                      className="form-control form-control-sm"
                      type="number" min={0} max={100} step="any" style={{ width: "6rem" }}
                      value={coreFloorPct}
                      onChange={(event) => setCoreFloorPct(event.target.value)}
                    />
                  </label>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled
                    title="저장은 백엔드 연결 단계에서 붙인다."
                    style={{ alignSelf: "flex-end" }}
                  >
                    저장
                  </button>
                </div>
              </div>
              <div className="d-flex flex-wrap" style={{ gap: 24, marginTop: 12 }}>
                <SummaryItem label="계좌 평가액" value="-" title="현금 포함 계좌 평가액" />
                <SummaryItem label="코어 평가액" value="-" title="코어 종목 평가액과 계좌 비중" />
                <SummaryItem label="사고팔기 평가액" value={formatKrwAmount(tradeValuationKrw)} title="계좌 사고팔기 종목의 보유 평가액(원화)" />
                <SummaryItem label="현금" value="-" title="계좌 예수금" />
                <SummaryItem label="적립 대기 이익" value="-" title="코어로 옮길 사고팔기 실현이익" />
                <SummaryItem label="보충 가능 코어" value="-" title="코어 최소 비중까지 팔 수 있는 금액" />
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
