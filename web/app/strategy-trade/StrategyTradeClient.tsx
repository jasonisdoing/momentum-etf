"use client";

import React, { createContext, useCallback, useContext, useEffect, useId, useMemo, useRef, useState } from "react";
import type { ColDef, GridApi, GridOptions, RowClassParams, RowDragEndEvent } from "ag-grid-community";

import {
  averageDailyMoveColumn,
  gridRowDragColumn,
  gridSelectionColumn,
  highDrawdownColumn,
  mddColumn,
  stockMemoColumn,
  stockNameColumn,
  stockRowClass,
  tickerColumn,
} from "@/lib/grid-cells";
import type { HoldingsGroup } from "@/lib/holdings-store";
import { formatSlashDateCommaWeekday } from "@/lib/datetime";
import { formatPoolLabel, type PoolLabelSource } from "@/lib/pool-label";
import { useFitDensity } from "@/lib/use-fit-one-line";
import { formatCurrencyPrice, formatPrice } from "@/lib/price-format";
import { renderStockNameCell } from "@/lib/name-highlight";

import { CASH_ROW_TICKER, type AccountSummary, type HoldingsResponse, type HoldingsRow } from "../assets/assets-helpers";
import { holdingMetricColumns } from "../assets/holding-metric-columns";
import AccountSelect, { type AccountOptionBase } from "../components/AccountSelect";
import { SlackAlarmField } from "../components/SlackAlarmField";
import { readRememberedTradeAccountId, writeRememberedTradeAccountId } from "../components/account-selection";
import { AppAgGrid } from "../components/AppAgGrid";
import { createAppGridTheme } from "../components/app-grid-theme";
import { GridToolbarButton } from "../components/GridToolbarButton";
import { HoldingsGroupButton, HoldingsGroupDialog, HoldingsGroupName, type HoldingsGroupDraft } from "../components/HoldingsGroupControls";
import { AppModal } from "../components/AppModal";
import { StatusBadge } from "../components/StatusBadge";
import { OrderAmountLimitNotice, SlackSignalActionModal, SlackSignalBadge, type OrderAmountLimit, type SlackSignalActionTarget } from "../components/SlackSignalControls";
import { PageFrame } from "../components/PageFrame";
import { useToast } from "../components/ToastProvider";
import { useStockMemoSave } from "../components/useStockMemoSave";
import { UnsavedChangesBadge } from "../components/UnsavedChangesBadge";
import summaryStyles from "./account-status-summary.module.css";

type StrategyConfig = {
  // 매매 간격(%) 하나로 진입·추가·매도를 모두 관리한다.
  trigger_pct: number;
  round_size: number;
  rounds: number;
  index_name: string;
  allowed_sides: TradeSide[];
};

type IndexStatus = {
  name: string;
  close: number;
  // 최근 지수 저점(라벨은 서버가 정한다) — 회차 지정가가 어느 층에 걸리는지 가늠하는 기준선.
  recent_low: number;
  recent_low_date: string;
  recent_low_label: string;
  recent_high: number;
  recent_high_date: string;
  recent_high_label: string;
};

type Status = {
  held_count: number;
  waiting_first_entry: boolean;
  // 보유 0 일 때 다음 1호 매수 시각(한국시간 "HH:MM")과 ISO 시각·구간 진입 여부.
  first_entry_time: string;
  first_entry_at?: string | null;
  first_entry_open?: boolean;
  held_quantity: number;
  // 증권사 계좌 평균단가(이동평균)와 현재가 대비 수익률(%) — 보유가 없으면 null.
  average_price: number | null;
  average_profit_pct: number | null;
  realized_today?: number;
  today_trades?: SessionTrade[];
  today_buy_count?: number;
  today_sell_count?: number;
  recent_buy_count?: number;
  recent_sell_count?: number;
  // 다음 회차를 살 계좌 현금이 없어 매수를 멈췄다(한도 소진).
  cash_short: boolean;
  budget_short: boolean;
  next_round: number | null;
  next_ticker: string | null;
  next_name: string | null;
  last_buy_price: number | null;
  next_buy_drop_pct?: number | null;
  next_sell_round?: number | null;
  next_sell_rise_pct?: number | null;
  sell_pending?: boolean;
};

type TradeSide = "buy" | "sell";
type SessionTrade = { side: TradeSide; price: number; shares: number };
/** 회차 표의 체결 뱃지 — 짝 번호(`pairs`)는 매수는 자기 번호, 매도는 판 매수의 번호다(최근 30일 안 매수만). */
/** 체결 출처 — 백엔드 `strategy_trade_ledger.SOURCE_*`. */
type FillSource = "auto" | "confirmed" | "manual_order" | "api" | "hts";
type TradeBadge = { side: TradeSide; pairs: number[]; source: FillSource; seq?: number; price?: number; shares?: number };

const FILL_LABELS = {
  buy: "매수",
  sell: "매도",
} as const;

export type RoundRow = {
  /** 사다리 위치(표시용) — 1호 체결가 기준 간격 칸. 건너뛴 칸은 회차 없이 빈 행으로 보인다. */
  position: number;
  round: number;
  fixed_round: number;
  ticker: string;
  name: string;
  held: boolean;
  quantity: number;
  // 실제 체결가·산 날짜·출처 — 사다리 선(buy_index)과 별개다. 안 산 회차는 null.
  fill_price: number | null;
  bought_on: string | null;
  source: FillSource | null;
  close: number | null;
  profit_pct: number | null;
  buy_limit: number | null;
  buy_index: number | null;
  sell_limit: number | null;
  sell_index: number | null;
  buy_reached: boolean;
  // 정해진 구간에 사는 1호 — 현재가로 산다.
  close_entry: boolean;
  // 다음 회차를 살 계좌 현금이 없다 — 한도 소진, 이 회차는 사지 않는다.
  cash_short: boolean;
  budget_short: boolean;
  // 이 회차를 팔면 다음 매수선이 매도가 이상이라 바로 다시 사게 된다 — 신호를 '매도 후 재매수'로 낸다.
  rebuy_after_sell: boolean;
  sell_reached: boolean;
  // 활성 슬랙 신호와 아직 끝나지 않은 주문·원장 반영 대기 주문·당일 주문 실패.
  slack_signals: SlackSignal[];
  order_sides: Array<"buy" | "sell">;
  pending_sync_sides?: Array<"buy" | "sell">;
  order_failures?: OrderFailure[];
  // 활성 API 기록에 없는 증권사 미체결 주문도 새 슬랙 주문을 막는다.
  manual_orders: Array<{ side: "buy" | "sell"; price: number; quantity: number; source?: "api" | "hts" }>;
  is_next: boolean;
};

export type OrderFailure = {
  side: "buy" | "sell";
  reason: string;
  at: string;
};

export type SlackSignal = {
  side: "buy" | "sell";
  key: string;
  thread_ts?: string | null;
  can_withdraw: boolean;
  manual: boolean;
};

export type StrategyView = {
  strategy_id: string;
  label: string;
  /** 이 전략이 속한 종목풀. */
  pool: string;
  /** 운용 계좌 — 전략마다 고른다. */
  account_id: string;
  account_name: string;
  /** 전략의 국가(kor·us) — 호가 단위·통화·시간표가 이 값으로 정해진다. */
  country: string;
  ticker: string;
  config: StrategyConfig;
  index: IndexStatus;
  status: Status;
  /** 사다리 위치별 · 날짜별 매수·매도(체결 순서) — 최근 30일(및 진행 중 사이클). */
  trades_by_position: Record<string, Record<string, TradeBadge[]>>;
  /** 요약 표에 표시할 최근 30일 거래일 목록(오래된 순). */
  summary_days: string[];
  /** 사다리 위치별 가격 — 지금 1호 체결가 × (1 − 간격%)^(위치−1)을 호가로 맞춘 값. 보유가 없으면 비어 있다. */
  position_prices: Record<string, number>;
  /** 회차 표 범위(최근 30일)의 손익 요약(종목 통화) — 실현손익은 30일 안에서 사고판 몫만. */
  history_summary: { market_value: number; realized: number; unrealized: number; total: number };
  /** 보유가 모두 빈 날짜(사이클 종료) — 표의 날짜 칸 오른쪽에 경계선을 긋는다. */
  cycle_end_days: string[];
  /** 체결 날짜별 그 종목의 일간 등락률(%) — 오늘은 현재가 등락률, 직전 종가가 없으면 null. */
  trade_day_change_pcts: Record<string, number | null>;
  // 체결 이력(회차 원장)을 계산한 시각 — 사고팔기 알림 배치가 갱신한다(KST ISO).
  ledger_at: string;
  rounds: RoundRow[];
};

/** 증권사 체결 이력으로 회차를 맞출 수 없는 전략 — 이유만 보여 준다(평균단가로 짐작하지 않는다). */
export type FailedStrategy = {
  strategy_id: string;
  label: string;
  pool: string;
  account_id: string;
  account_name: string;
  ticker: string;
  error: string;
};

type TradeMode = "auto" | "buy_auto" | "sell_auto" | "manual" | "buy_manual" | "sell_manual" | "disabled";

/** 저장된 전략 설정 한 줄 — 편집 표의 행. */
type StrategyConfigRow = {
  strategy_id: string;
  ticker: string;
  name: string;
  trigger_pct: number;
  round_size: number;
  rounds: number;
  /** 활성화 모드 — 선택한 방향만 자동 주문하거나 사용자 확인을 받는다. */
  mode: TradeMode;
  /** 현재가·일간(%) — 공통 시세 경로 값. 못 받으면 null. */
  price: number | null;
  change_pct: number | null;
  /** 종목풀 순위(`/pools-rank`)와 같은 12개월 MDD(%, 음수). */
  mdd_pct: number | null;
  /** 종목풀 순위(`/pools-rank`)와 같은 최근 12개월 고점 대비 현재가(%). */
  high_drawdown_pct: number | null;
  average_daily_move_pct: number | null;
  /** MDD 기준 기간(12개월) 미만 여부. */
  mdd_partial: boolean | null;
};

type TickerOption = { ticker: string; name: string; pools: string[]; kind: "stock" | "etf" };

type View = {
  /** 사고팔기를 운영할 수 있는 계좌 — 증권사 API 가 연동된 운영 계좌. */
  account_options: Array<AccountOptionBase & { country_code: string }>;
  /** 지금 보는 계좌. 운영할 수 있는 계좌가 없으면 null. */
  account_id: string | null;
  /** 지금 보는 계좌의 국가(kor·us) — 통화·금액 단위·가격 표기가 이 값으로 정해진다. */
  country_code: string | null;
  /** 현재 시장의 거래 세션 날짜(YYYY-MM-DD) — 당일 거래 건수 컬럼 헤더에 쓴다. */
  market_date: string | null;
  /** 이 계좌의 사고팔기 슬랙 스위치(합성 슬랙과 별개). */
  slack_enabled: boolean;
  groups: HoldingsGroup[];
  pool_options: PoolLabelSource[];
  default_round_size: number;
  mode_options: Array<{ value: TradeMode; label: string }>;
  pct_min: number;
  pct_max: number;
  rounds_min: number;
  rounds_max: number;
  /** 종목 통화→원 환율(국장 1) — 회차수량 컬럼용. 못 받았으면 null. */
  krw_rate: number | null;
  ticker_options: TickerOption[];
  /** 저장된 전략 설정 — 이 계좌의 전략 전부. */
  configs: StrategyConfigRow[];
  strategies: Array<StrategyView | FailedStrategy>;
  /** 종목 메모(티커 → 메모) — 메모가 없는 종목은 빠진다. */
  memos: Record<string, string>;
  /** 오늘 API 주문 한도와 사용량(건수·금액 모두 순매수) — 계좌가 없으면 null. 한도를 비운 칸은 null. */
  order_limit: {
    enabled: boolean;
    max_count: number | null;
    used_count: number;
    total_count: number;
    max_total_count: number | null;
    amounts: Record<"long" | "short", { max_amount: number | null; used_amount: number }>;
  } | null;
};

/** 접으면 핵심 지표를 한 줄에, 펼치면 계좌 지표 전체를 세로로 표시한다. */
function AccountStatusSummary({
  limit,
  realizedTodayKrw,
  totalTodayKrw,
  realizedRecentKrw,
  totalRecentKrw,
  tradeValuationKrw,
  summary,
}: {
  limit: View["order_limit"];
  realizedTodayKrw: number | undefined;
  totalTodayKrw: number | undefined;
  realizedRecentKrw: number | undefined;
  totalRecentKrw: number | undefined;
  tradeValuationKrw: number | undefined;
  summary: AccountSummary | null;
}) {
  const [expanded, setExpanded] = useState(false);
  const metricsId = useId();
  const cashKrw = summary?.cash_balance_krw;
  const totalKrw = summary?.total_assets_krw;
  const ratioPct = cashKrw != null && totalKrw != null && totalKrw > 0 ? (cashKrw / totalKrw) * 100 : null;
  const full = (used: number, max: number | null) => (max != null && used >= max ? summaryStyles.limitReached : undefined);
  const won = (value: number | null | undefined) => (value == null ? "-" : formatCurrencyPrice(value, "KRW"));
  const signed = (value: number | undefined) =>
    value == null ? "-" : <span style={{ color: signColor(value) }}>{formatSignedAmount(value, "KRW")}</span>;
  const moneyLimit = (bucket: "long" | "short") => {
    if (!limit) return "-";
    const { used_amount, max_amount } = limit.amounts[bucket];
    return (
      <span className={full(used_amount, max_amount)}>
        <b>{won(used_amount)}</b> / {max_amount == null ? "미설정" : won(max_amount)}
      </span>
    );
  };
  const primaryMetrics = [
    {
      label: "오늘 주문 한도",
      title: "계좌의 하루 순매수 건수 한도(매수 − 매도)",
      value: limit ? (
        <>
          <span className={full(limit.used_count, limit.max_count)}>
            <b>{limit.used_count}</b> / {limit.max_count == null ? "미설정" : `${limit.max_count}건`}
          </span>
          {!limit.enabled ? <b className={summaryStyles.limitReached}> · API 주문 꺼짐</b> : null}
        </>
      ) : "-",
    },
    { label: "롱 한도 금액", title: "일반 종목의 하루 순매수 금액(사용액 / 한도)", value: moneyLimit("long") },
    { label: "숏 한도 금액", title: "인버스 종목의 하루 순매수 금액(사용액 / 한도)", value: moneyLimit("short") },
    {
      label: "오늘 실현손익",
      title: "오늘 매도 체결된 사고팔기 전략의 원화 기준 실현손익 합계",
      value: <b>{signed(realizedTodayKrw)}</b>,
    },
    {
      label: "오늘 합계손익",
      title: "전일 자산 스냅샷 대비 오늘 계좌 전체 순손익 (실현 + 평가변동 + 입출금 보정)",
      value: <b>{signed(totalTodayKrw)}</b>,
    },
    {
      label: "최근 30일 실현손익",
      title: "최근 30일 안에서 사고판 사고팔기 전략의 원화 기준 실현손익 합계",
      value: <b>{signed(realizedRecentKrw)}</b>,
    },
  ];
  const detailMetrics = [
    {
      label: "최근 30일 합계손익",
      title: "30일 전 자산 스냅샷 대비 최근 30일 계좌 전체 순손익 (실현 + 평가변동 + 입출금 보정)",
      value: <b>{signed(totalRecentKrw)}</b>,
    },
    {
      label: "사고팔기 금액",
      title: "사고팔기 전략에 등록된 보유 종목의 원화 기준 평가금액 합계",
      value: <b>{won(tradeValuationKrw)}</b>,
    },
    {
      label: "계좌 잔액",
      title: "계좌 총자산 (남은 현금 + 보유 주식 평가금액)",
      value: <b>{won(totalKrw)}</b>,
    },
    {
      label: "남은 현금",
      title: "계좌 총자산 대비 원화 기준 남은 현금 금액과 비율",
      value: cashKrw == null ? "-" : (
        <span>
          <b>{won(cashKrw)}</b> {ratioPct == null ? "(-)" : `(${ratioPct.toFixed(2)}%)`}
        </span>
      ),
    },
  ];
  return (
    <div className={summaryStyles.summary}>
      <div id={metricsId} className={summaryStyles.metrics}>
        <dl className={expanded ? summaryStyles.expanded : summaryStyles.collapsed}>
          {(expanded ? [...primaryMetrics, ...detailMetrics] : primaryMetrics).map(({ label, title, value }) => (
            <div className={summaryStyles.metric} key={label}>
              <dt title={title}>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
        {expanded ? (
          <div className={summaryStyles.note}>
            1호 매수는 회차 금액의 2배를 사용합니다.{" "}
            {limit?.max_total_count != null
              ? `· 폭주 방지용 일일 총 주문 상한은 ${limit.max_total_count}건(매수+매도, 현재 ${limit.total_count}건)입니다.`
              : "· 폭주 방지용 일일 총 주문 상한(건수 한도의 4배, 매수+매도)이 별도로 적용됩니다."}
          </div>
        ) : null}
      </div>
      <button
        type="button"
        className="btn btn-sm btn-ghost-secondary"
        aria-label={expanded ? "계좌 요약 접기" : "계좌 요약 펼치기"}
        aria-controls={metricsId}
        aria-expanded={expanded}
        onClick={() => setExpanded((value) => !value)}
      >
        <span aria-hidden="true">{expanded ? "▴" : "▾"}</span>
        {expanded ? "접기" : "펼치기"}
      </button>
    </div>
  );
}

const cardStyle: React.CSSProperties = {
  padding: 10,
  display: "flex",
  flexDirection: "column",
  gap: 6,
};

// 매수·매도 행동 배지 — 이 화면에서 가장 중요한 정보라 테두리로 강조한다.
// 내리면 매수 = 파란색(하락), 오르면 매도 = 빨간색(상승).
function actionBadgeStyle(color: string): React.CSSProperties {
  return {
    fontWeight: 800,
    padding: "1px 8px",
    borderRadius: 6,
    border: `1.5px solid ${color}`,
    color,
  };
}
const BUY_BADGE_COLOR = "var(--down-color, #2f6fd0)";
const SELL_BADGE_COLOR = "var(--up-color, #d64545)";

const thStyle: React.CSSProperties = { padding: "4px var(--trade-table-cell-padding, 8px)", textAlign: "right" };
// 회차 표 고정 열(위치~손익)의 폭 — 날짜 열이 몇 개든 같은 폭이고, 날짜가 적으면 오른쪽이 비어 보인다.
// 상태 열은 `도달 매수슬랙 매수주문` 세 뱃지가 한 줄에 들어가는 폭이다(뱃지는 줄바꿈하지 않는다).
// 순서: 위치·회차·상태·위치 가격·체결가·수량·금액·평가손익·손익.
const ROUND_TABLE_FIXED_WIDTHS = [56, 80, 210, 100, 150, 72, 110, 100, 84] as const;
// 날짜 열의 최소 폭 — 그날 매매가 많으면 배지만큼 넓어진다.
const WEEKDAY_NAMES = ["일", "월", "화", "수", "목", "금", "토"] as const;
// 오늘 날짜 열 강조색 — 날짜는 한국 시각 기준이다.
const TODAY_COLOR = "var(--tblr-green, #16a34a)";
const tdStyle: React.CSSProperties = { padding: "clamp(3px, calc(1dvh - 6px), 7px) var(--trade-table-cell-padding, 8px)", textAlign: "right" };

/** 계좌 국가별 거래 통화 — 가격 표기(원 0자리·달러 2자리)와 금액 단위를 한 곳에서 정한다. */
export const CURRENCY_BY_COUNTRY: Record<string, string> = { kor: "KRW", us: "USD" };
const TradeCurrencyContext = createContext<string>("KRW");
const useTradeCurrency = () => useContext(TradeCurrencyContext);

function formatNumber(value: number | null | undefined, digits = 0): string {
  if (value == null || !Number.isFinite(value)) return "-";
  return value.toLocaleString("ko-KR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function formatSigned(value: number | null | undefined, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return "-";
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}%`;
}

/** 금액 — 통화 표기(원은 `1,234원`, 달러는 `$1,234.56`). 값이 없으면 `-`. */
function formatAmount(value: number | null, currency: string): string {
  if (value == null || !Number.isFinite(value)) return "-";
  return formatCurrencyPrice(value, currency);
}

/** 부호 붙은 금액 — 부호를 통화 기호 앞에 둔다(`-$3.84`, `+1,234원`). */
function formatSignedAmount(value: number | null, currency: string): string {
  if (value == null || !Number.isFinite(value)) return "-";
  return `${value > 0 ? "+" : value < 0 ? "-" : ""}${formatCurrencyPrice(Math.abs(value), currency)}`;
}

/** 보유 회차의 금액(체결가 × 수량)·평가손익((현재가 − 체결가) × 수량) — 안 산 회차는 null. */
function heldRoundAmounts(row: RoundRow): { cost: number | null; pnl: number | null } {
  if (!row.held || row.fill_price == null) return { cost: null, pnl: null };
  return {
    cost: row.fill_price * row.quantity,
    pnl: row.close == null ? null : (row.close - row.fill_price) * row.quantity,
  };
}

function signColor(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value) || value === 0) return "inherit";
  return value > 0 ? "var(--up-color, #d64545)" : "var(--down-color, #2f6fd0)";
}

const SIDE_WORDS = { buy: "매수", sell: "매도" } as const;

/** 회차 상태 칸에 보일 것이 있는지 — 설정 표의 상태 요약도 같은 기준을 쓴다. */
function hasRoundStatus(row: RoundRow): boolean {
  return (
    row.buy_reached
    || row.sell_reached
    || row.slack_signals.length > 0
    || row.order_sides.length > 0
    || (row.pending_sync_sides?.length ?? 0) > 0
    || (row.order_failures?.length ?? 0) > 0
    || row.manual_orders.length > 0
  );
}

/** 상태 칸 — 지정가에 닿았으면 도달(빨강), 슬랙 신호·주문이 나갔으면 방향을 붙여 매도슬랙·매수주문처럼(녹색),
 *  체결 후 원장 반영 전이면 반영중(청록), 최근 주문 실패가 있으면 실패(주황)로 사유를 보여준다.
 *  회수할 수 있는 신호에만 버튼을 표시한다.
 *  `compact` 는 좁은 칸용(패딩·간격 축소), `showRound` 는 상단 목록처럼 회차 번호를 앞에 붙일 때 켠다. */
function RoundStatus({
  row,
  compact,
  showRound,
  onOpenSignal,
  onOpenFailure,
}: {
  row: RoundRow;
  compact: boolean;
  showRound: boolean;
  onOpenSignal: (row: RoundRow, signal: SlackSignal, label: string) => void;
  onOpenFailure: (row: RoundRow, failure: OrderFailure) => void;
}) {
  const currency = useTradeCurrency();
  const badges = [
    ...(row.buy_reached || row.sell_reached
      ? [<StatusBadge key="reached" color="var(--up-color, #d64545)" compact={compact}>도달</StatusBadge>]
      : []),
    ...row.slack_signals.map((signal) => {
      const label = signal.manual
        ? "수동주문"
        : signal.side === "sell" && row.rebuy_after_sell
          ? "매도후재매수 슬랙"
          : `${SIDE_WORDS[signal.side]}슬랙`;
      return (
        <SlackSignalBadge
          key={`slack-${signal.side}`}
          label={label}
          compact={compact}
          onClick={() => onOpenSignal(row, signal, label)}
        />
      );
    }),
    ...row.order_sides.map((side) => (
      <StatusBadge key={`order-${side}`} color="var(--tblr-green, #2fb344)" compact={compact}>
        {SIDE_WORDS[side]}주문
      </StatusBadge>
    )),
    ...(row.pending_sync_sides ?? []).map((side) => (
      <StatusBadge key={`sync-${side}`} color="var(--tblr-cyan, #17a2b8)" compact={compact}>
        {SIDE_WORDS[side]}반영중
      </StatusBadge>
    )),
    ...(row.order_failures ?? []).map((failure) => (
      <button
        key={`failure-${failure.side}`}
        type="button"
        title={`${failure.at.slice(11, 16)} · ${failure.reason}`}
        onClick={() => onOpenFailure(row, failure)}
        style={{ all: "unset", cursor: "pointer", whiteSpace: "nowrap" }}
      >
        <StatusBadge color="var(--tblr-orange, #f76707)" compact={compact}>
          {SIDE_WORDS[failure.side]}실패
        </StatusBadge>
      </button>
    )),
    ...row.manual_orders.map((order, index) => (
      <span key={`manual-${index}`} title={`${formatCurrencyPrice(order.price, currency)} · ${order.quantity.toLocaleString()}주`}>
        <StatusBadge color="var(--tblr-green, #2fb344)" compact={compact}>{order.source === "api" ? "" : "수동"}{SIDE_WORDS[order.side]}주문</StatusBadge>
      </span>
    )),
  ];
  return (
    <span style={{ display: "inline-flex", gap: compact ? 2 : 4, alignItems: "center", whiteSpace: "nowrap" }}>
      {showRound ? <span>{row.round}호</span> : null}
      {badges}
    </span>
  );
}

// 매수는 보라, 매도는 주황 — 빨강·파랑은 상승·하락 손익색이라 헷갈리고 초록은 슬랙·주문 표시가 쓴다.
const FILL_COLORS = { buy: "var(--tblr-purple, #ae3ec9)", sell: "var(--tblr-orange, #f76707)" } as const;

// 체결 출처의 전체 표기와 요약 약자는 같은 정의를 사용한다.
const FILL_SOURCES: Record<FillSource, { label: string; short: string; description: string }> = {
  auto: { label: "AUTO", short: "A", description: "자동 주문" },
  confirmed: { label: "CONFIRMED", short: "C", description: "사람 확인 후 주문" },
  manual_order: { label: "MANUAL", short: "M", description: "화면에서 직접 주문" },
  api: { label: "MANUAL", short: "M", description: "화면에서 직접 주문" },
  hts: { label: "HTS", short: "H", description: "증권사에서 직접 거래" },
};

/** 요약·상세 공용 거래 표시 — 매매 연결 번호와 출처를 생략하지 않는다. */
function DailyTradeBadges({ badges }: { badges: TradeBadge[] }) {
  const currency = useTradeCurrency();
  return (
    <span className="strategyTradeHistoryMarks">
      {badges.map((badge, idx) => {
        const source = FILL_SOURCES[badge.source];
        const label = `${FILL_LABELS[badge.side]}${badge.pairs.join("·")}`;
        const description = [
          label,
          `${source.label} · ${source.description}`,
          badge.price != null ? `체결가 ${formatPrice(badge.price, currency)}` : null,
          badge.shares != null ? `${badge.shares.toLocaleString()}주` : null,
        ].filter((value) => value !== null).join("\n");
        return (
          <span key={idx} className="strategyTradeHistoryMark" title={description}
            style={{ color: FILL_COLORS[badge.side] }}>
            {label}·{source.short}
          </span>
        );
      })}
    </span>
  );
}

/** 회차 표 범위의 손익 요약 — 평가 금액·실현손익·평가손익·합계. 실현은 짝 매수 체결가 기준이다. */
function HistorySummary({ summary, krwRate }: { summary: StrategyView["history_summary"]; krwRate: number | null }) {
  const currency = useTradeCurrency();
  const signed = (label: string, value: number, displayCurrency: string, title?: string) => (
    <span title={title}>
      {label} <b style={{ color: signColor(value) }}>{formatSignedAmount(value, displayCurrency)}</b>
    </span>
  );
  const showKrw = currency !== "KRW" && krwRate != null;
  return (
    <span style={{ display: "inline-flex", gap: 10, flexWrap: "wrap", alignItems: "baseline" }}>
      <span>
        평가 금액 <b>{formatAmount(summary.market_value, currency)}</b>
      </span>
      {signed(
        "실현손익",
        summary.realized,
        currency,
        "최근 30일 안에서 사고판 몫 — 매도 − 짝 매수 체결가(수수료·세금 제외)",
      )}
      {signed("평가손익", summary.unrealized, currency)}
      {signed("합계 손익", summary.total, currency)}
      {showKrw ? (
        <>
          <span style={{ color: "var(--text-muted)" }}>|</span>
          {signed("실현손익", summary.realized * krwRate, "KRW")}
          {signed("평가손익", summary.unrealized * krwRate, "KRW")}
          {signed("합계 손익", summary.total * krwRate, "KRW")}
        </>
      ) : null}
    </span>
  );
}

function PriceGapRow({ gap, columnCount }: { gap: { round: number; pct: number }; columnCount: number }) {
  return (
    <tr>
      <td colSpan={columnCount} style={{ padding: "clamp(5px, calc(1dvh - 4px), 9px) 8px", textAlign: "center" }}>
        <span style={{ color: "var(--text-muted)", fontSize: "var(--fs-sm)" }}>
          {gap.pct === 0 ? (
            <>{gap.round}호가 기준선에 있습니다</>
          ) : (
            <>
              {gap.round}호에서 <b style={{ color: signColor(gap.pct) }}>{formatSigned(gap.pct)}</b> 더{" "}
              {gap.pct > 0 ? "올라가야" : "내려가야"} 기준선
            </>
          )}
        </span>
      </td>
    </tr>
  );
}

function RecentPriceRow({ index, columnCount, kind }: { index: IndexStatus; columnCount: number; kind: "high" | "low" }) {
  const currency = useTradeCurrency();
  const [label, price, date, color] = kind === "high"
    ? [index.recent_high_label, index.recent_high, index.recent_high_date, SELL_BADGE_COLOR] as const
    : [index.recent_low_label, index.recent_low, index.recent_low_date, BUY_BADGE_COLOR] as const;
  return (
    <tr>
      <td colSpan={columnCount} style={{ padding: "2px 8px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, color, fontSize: "var(--fs-sm)", fontWeight: 700 }}>
          <span style={{ flex: 1, borderTop: "2px dashed currentColor", opacity: 0.55 }} />
          <span>
            {index.name} {label} {formatPrice(price, currency)} ({date})
          </span>
          <span style={{ flex: 1, borderTop: "2px dashed currentColor", opacity: 0.55 }} />
        </div>
      </td>
    </tr>
  );
}

/** 종목 입력 — 티커를 적고 [확인]으로 그 종목풀의 ETF 인지 확인한다(레버리지 설정과 같은 방식).
 *  확인된 티커만 `onChange` 로 올라가고, 글자를 고치면 다시 확인할 때까지 null 이다. */
/** 설정 표의 한 행 — 전략 하나의 편집 초안. 숫자는 입력 중 상태를 담으려 문자열이다. */
type DraftRow = {
  key: string;
  strategy_id: string | null;
  ticker: string;
  name: string;
  pct: string;
  amount: string;
  rounds: string;
  mode: TradeMode;
};

let draftKeySeq = 0;
function nextDraftKey(): string {
  draftKeySeq += 1;
  return `row-${draftKeySeq}`;
}

function rowFromConfig(config: StrategyConfigRow): DraftRow {
  return {
    key: config.strategy_id,
    strategy_id: config.strategy_id,
    ticker: config.ticker,
    name: config.name,
    pct: String(config.trigger_pct),
    amount: String(config.round_size),
    rounds: String(config.rounds),
    mode: config.mode ?? "manual",
  };
}

/** 변경 비교용 — 입력 중 문자열을 저장 값 모양으로 맞춘다. */
function comparableDrafts(rows: DraftRow[]) {
  return rows.map((row) => [
    row.strategy_id, row.ticker, Number(row.pct), Number(row.amount), Number(row.rounds), row.mode,
  ]);
}

type TradeListRow = DraftRow & {
  held: boolean;
  heldRounds: string;
  heldFull: boolean;
  mdd_pct?: number | null;
  high_drawdown_pct?: number | null;
  average_daily_move_pct?: number | null;
  mdd_partial?: boolean | null;
  roundQuantity?: number | null;
  is_label?: boolean;
  /** 상태(도달·슬랙·주문)가 있는 회차 — 아래 회차 표의 상태 칸과 같은 값. */
  statusRounds?: RoundRow[];
  /** 회차 기준 실현손익·합계 손익(원) — 아래 손익 요약(`history_summary`)과 같은 값. */
  realized_krw?: number;
  total_krw?: number;
  todayTrades?: SessionTrade[];
  todayTradeCount?: { buy: number; sell: number };
  recentTradeCount?: { buy: number; sell: number };
  tradeUntil?: TradeUntil;
} & Partial<HoldingsRow>;

type TradeUntil =
  | { kind: "entry"; open: boolean; entryAt: string; entryTime: string }
  | {
      kind: "range";
      buyPct: number | null;
      sellPct: number | null;
      buyReached: boolean;
      sellReached: boolean;
      tooltip: string;
      sortKey: number;
    };

const KST_OFFSET_MS = 9 * 60 * 60 * 1000;

function kstDateParts(ms: number): { dayKey: string; weekday: string; monthDay: string; hhmm: string } {
  const d = new Date(ms + KST_OFFSET_MS);
  const yyyy = d.getUTCFullYear();
  const mm = String(d.getUTCMonth() + 1).padStart(2, "0");
  const dd = String(d.getUTCDate()).padStart(2, "0");
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const min = String(d.getUTCMinutes()).padStart(2, "0");
  return {
    dayKey: `${yyyy}-${mm}-${dd}`,
    weekday: WEEKDAY_NAMES[d.getUTCDay()],
    monthDay: `${mm}/${dd}`,
    hhmm: `${hh}:${min}`,
  };
}

function formatFirstEntryUntil(
  item: Extract<TradeUntil, { kind: "entry" }>,
  nowMs: number,
): { text: string; tooltip: string } {
  const targetMs = Date.parse(item.entryAt);
  if (item.open) {
    return { text: "지금 1호 매수", tooltip: `지금 1호 매수 구간 (${item.entryTime})` };
  }
  if (!Number.isFinite(targetMs)) {
    return { text: `${item.entryTime} 매수`, tooltip: `${item.entryTime} 1호 매수 예정` };
  }
  const target = kstDateParts(targetMs);
  const today = kstDateParts(nowMs);
  const tomorrow = kstDateParts(nowMs + 24 * 60 * 60 * 1000);
  const tooltip = `${target.monthDay}(${target.weekday}) ${item.entryTime} 1호 매수 예정`;
  if (target.dayKey === today.dayKey) {
    const remainMin = Math.max(1, Math.ceil((targetMs - nowMs) / 60_000));
    const h = Math.floor(remainMin / 60);
    const m = remainMin % 60;
    const text = h > 0 ? (m > 0 ? `${h}시간 ${m}분 후 매수` : `${h}시간 후 매수`) : `${m}분 후 매수`;
    return { text, tooltip };
  }
  if (target.dayKey === tomorrow.dayKey) {
    return { text: `내일 ${item.entryTime} 매수`, tooltip };
  }
  return { text: `${target.weekday} ${item.entryTime} 매수`, tooltip };
}

function buildTradeUntil(status: Status | undefined): TradeUntil | undefined {
  if (!status) return undefined;
  if (status.waiting_first_entry && status.first_entry_at) {
    return {
      kind: "entry",
      open: Boolean(status.first_entry_open),
      entryAt: status.first_entry_at,
      entryTime: status.first_entry_time,
    };
  }
  const buyPct = status.next_buy_drop_pct ?? null;
  const sellPct = status.next_sell_rise_pct ?? null;
  if (buyPct == null && sellPct == null) return undefined;
  const tooltipParts: string[] = [];
  if (buyPct != null && status.next_round != null) {
    tooltipParts.push(`${status.next_round}호 매수 ${formatSigned(buyPct)}`);
  }
  if (sellPct != null && status.next_sell_round != null) {
    tooltipParts.push(`${status.next_sell_round}호 매도 ${formatSigned(sellPct)}`);
  }
  const buyReached = buyPct != null && buyPct >= 0;
  const sellReached = sellPct != null && sellPct <= 0;
  const sortKey = sellReached
    ? -2
    : buyReached
      ? -1
      : Math.min(buyPct == null ? Infinity : Math.abs(buyPct), sellPct == null ? Infinity : Math.abs(sellPct));
  return {
    kind: "range",
    buyPct,
    sellPct,
    buyReached,
    sellReached,
    tooltip: tooltipParts.join(" / "),
    sortKey,
  };
}

/** 보유 중에는 매수(좌)~매도(우) 구간 안 현재가 위치 게이지를, 미보유 시에는 1호 매수까지 남은 시간을 그린다. */
function TradeUntilCell({ item, nowMs }: { item: TradeUntil | undefined; nowMs: number }) {
  if (!item) {
    return <div style={{ width: "100%", textAlign: "right", color: "var(--text-muted)" }}>-</div>;
  }
  if (item.kind === "entry") {
    const { text } = formatFirstEntryUntil(item, nowMs);
    return (
      <div
        style={{
          width: "100%",
          textAlign: "right",
          color: item.open ? BUY_BADGE_COLOR : "var(--text-muted)",
          fontWeight: item.open ? 700 : 500,
        }}
      >
        {text}
      </div>
    );
  }
  const { buyPct, sellPct, buyReached, sellReached } = item;
  if (buyPct == null || sellPct == null) {
    const isSell = sellPct != null;
    const color = isSell ? SELL_BADGE_COLOR : BUY_BADGE_COLOR;
    const reached = isSell ? sellReached : buyReached;
    const pct = (isSell ? sellPct : buyPct)!;
    const text = reached
      ? (isSell ? "매도 도달" : "매수 도달")
      : `${pct >= 0 ? "+" : ""}${pct.toFixed(1)}% ${isSell ? "매도" : "매수"}`;
    return <div style={{ width: "100%", textAlign: "right", color, fontWeight: 700 }}>{text}</div>;
  }
  const buyDist = buyReached ? 0 : Math.abs(buyPct);
  const sellDist = sellReached ? 0 : Math.abs(sellPct);
  const total = buyDist + sellDist;
  const ratio = total > 0 ? Math.min(1, Math.max(0, buyDist / total)) : 0.5;
  const dotColor = ratio <= 0.35 ? BUY_BADGE_COLOR : ratio >= 0.65 ? SELL_BADGE_COLOR : "var(--text-muted)";
  const buyText = buyReached ? "도달" : `${buyPct.toFixed(1)}%`;
  const sellText = sellReached ? "도달" : `+${sellPct.toFixed(1)}%`;
  const labelStyle: React.CSSProperties = { fontSize: "calc(var(--fs-sm) * 0.75)", fontWeight: 500, opacity: 0.85 };
  return (
    <div style={{ display: "flex", flexDirection: "column", justifyContent: "center", gap: 3, width: "100%", height: "100%", lineHeight: 1.1 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", fontSize: "calc(var(--fs-sm) * 0.85)", fontVariantNumeric: "tabular-nums", fontWeight: 700 }}>
        <span style={{ color: BUY_BADGE_COLOR }}>
          <span style={{ ...labelStyle, marginRight: 3 }}>매수</span>
          {buyText}
        </span>
        <span style={{ color: SELL_BADGE_COLOR }}>
          {sellText}
          <span style={{ ...labelStyle, marginLeft: 3 }}>매도</span>
        </span>
      </div>
      <div
        style={{
          position: "relative",
          height: 5,
          borderRadius: 999,
          background: `linear-gradient(90deg, ${BUY_BADGE_COLOR} 0%, rgba(148,163,184,0.28) 50%, ${SELL_BADGE_COLOR} 100%)`,
        }}
      >
        <span
          style={{
            position: "absolute",
            left: "50%",
            top: 0,
            bottom: 0,
            width: 1,
            background: "rgba(148,163,184,0.65)",
          }}
        />
        <span
          style={{
            position: "absolute",
            top: "50%",
            left: `${(ratio * 100).toFixed(1)}%`,
            width: 9,
            height: 9,
            borderRadius: "50%",
            background: dotColor,
            border: "1.5px solid var(--panel, #fff)",
            boxShadow: "0 0 0 1px rgba(15,23,42,0.18)",
            transform: "translate(-50%, -50%)",
          }}
        />
      </div>
    </div>
  );
}

function sumTradeCounts(
  rows: TradeListRow[],
  field: "todayTradeCount" | "recentTradeCount",
): { buy: number; sell: number } | undefined {
  let buy = 0;
  let sell = 0;
  let found = false;
  for (const row of rows) {
    const count = row[field];
    if (!count) continue;
    buy += count.buy;
    sell += count.sell;
    found = true;
  }
  return found ? { buy, sell } : undefined;
}

function tradeCountColumn(
  field: "todayTradeCount" | "recentTradeCount",
  headerName: string,
  headerTooltip: string,
): ColDef<TradeListRow> {
  return {
    colId: field,
    headerName,
    headerTooltip,
    width: 150,
    type: "rightAligned",
    valueGetter: ({ data }) => {
      const count = data?.[field];
      return count ? count.buy + count.sell : null;
    },
    cellRenderer: ({ data }: { data?: TradeListRow }) => {
      const count = data?.[field];
      if (!count || data?.is_group) return null;
      if (count.buy === 0 && count.sell === 0) {
        return <span style={{ color: "var(--text-muted)" }}>-</span>;
      }
      const parts: Array<{ text: string; color: string }> = [];
      if (count.buy > 0) parts.push({ text: `${count.buy}회 매수`, color: "var(--up-color, #d64545)" });
      if (count.sell > 0) parts.push({ text: `${count.sell}회 매도`, color: "var(--down-color, #2f6fd0)" });
      return (
        <span style={{ whiteSpace: "nowrap" }}>
          {parts.map((part, index) => (
            <span key={part.text}>
              {index > 0 ? <span style={{ color: "var(--text-muted)" }}>, </span> : null}
              <span style={{ color: part.color, fontWeight: 700 }}>{part.text}</span>
            </span>
          ))}
        </span>
      );
    },
  };
}
function sessionTradeColumn(marketDate: string | null, currency: string): ColDef<TradeListRow> {
  const counts = tradeCountColumn(
    "todayTradeCount",
    marketDate ? `거래(${formatSlashDateCommaWeekday(marketDate)})` : "거래",
    "거래 세션의 체결 순서. 사고팔기 합계 행은 매수·매도 횟수.",
  );
  const renderCounts = counts.cellRenderer;
  return {
    ...counts,
    autoHeight: true,
    minWidth: 44,
    cellClass: ({ data }) => data?.todayTrades?.length ? "strategyTradeSessionTradesCell" : undefined,
    cellStyle: ({ data }) => data?.todayTrades?.length ? { paddingInline: "5px" } : null,
    cellRenderer: (params: { data?: TradeListRow }) => {
      const trades = params.data?.todayTrades;
      if (!trades?.length) return renderCounts(params);
      return (
        <span className="strategyTradeSessionTrades">
          {trades.map(({ side, price, shares }, index) => (
            <span
              key={index}
              className="strategyTradeHistoryMark strategyTradeSessionTrade"
              style={{ color: FILL_COLORS[side] }}
              title={`${FILL_LABELS[side]} · 체결가 ${formatPrice(price, currency)} · ${shares.toLocaleString()}주`}
            >
              {FILL_LABELS[side]}
              <span aria-hidden="true" className="strategyTradeSessionArrow">→</span>
            </span>
          ))}
        </span>
      );
    },
  };
}

const tradeGridTheme = createAppGridTheme();
const EMPTY_TRADE_ROWS: TradeListRow[] = [];
/** 두 그리드(계좌 행·사고팔기 행) 공통 옵션. */
const tradeGridBaseOptions = {
  domLayout: "autoHeight",
  rowHeight: 36,
  headerHeight: 34,
  suppressMovableColumns: true,
  suppressCellFocus: false,
  suppressOverlays: ["noRows"],
  selectionColumnDef: gridSelectionColumn,
} satisfies GridOptions<TradeListRow>;
const { weight: tradeWeightColumn, dailyChange, currentPrice, quantity, returnPct, pnl, valuation } = holdingMetricColumns<TradeListRow>(true);
const TOTAL_ROW_KEY = "__total__";
const TRADE_TOTAL_ROW_KEY = "__trade_total__";
const OTHER_HOLDINGS_TICKER = "__OTHER_HOLDINGS__";
const EMPTY_GROUPS: HoldingsGroup[] = [];

/** 모두 있을 때만 합 — 하나라도 비면 합계도 비운다(빠진 값을 0 으로 치지 않는다). */
function sumAll(values: Array<number | undefined>): number | undefined {
  return values.every((value): value is number => value != null) ? values.reduce((sum, value) => sum + value, 0) : undefined;
}

/** 값이 있는 항목만 합산 — 미저장·오류 행 하나 때문에 전체 합계가 비지 않게 한다. */
function sumDefined(values: Array<number | undefined>): number | undefined {
  if (values.length === 0) return 0;
  const present = values.filter((value): value is number => value != null);
  return present.length > 0 ? present.reduce((sum, value) => sum + value, 0) : undefined;
}

function sumTradeHoldings(rows: HoldingsRow[]) {
  const totals = rows.reduce((sum, row) => {
    sum.valuation_krw += row.valuation_krw;
    sum.buyAmount += row.buy_amount_krw;
    sum.pnl_krw += row.pnl_krw;
    return sum;
  }, { valuation_krw: 0, buyAmount: 0, pnl_krw: 0 });
  return {
    buy_amount_krw: totals.buyAmount,
    valuation_krw: totals.valuation_krw,
    pnl_krw: totals.pnl_krw,
    return_pct: totals.buyAmount > 0 ? (totals.pnl_krw / totals.buyAmount) * 100 : undefined,
  };
}

function displayWeights(values: number[], total: number): number[] {
  // 소수점 둘째 자리에서 생기는 반올림 차이는 나머지가 큰 행부터 배분한다.
  const parts = values.map((value, index) => {
    const exact = (value / total) * 10_000;
    const floor = Math.floor(exact);
    return { index, floor, remainder: exact - floor };
  });
  const weights = parts.map(({ floor }) => floor);
  const remaining = 10_000 - weights.reduce((sum, weight) => sum + weight, 0);
  parts.sort((a, b) => b.remainder - a.remainder).slice(0, remaining).forEach(({ index }) => { weights[index] += 1; });
  return weights.map((weight) => weight / 100);
}

function tradeListLabel(key: string, name: string): TradeListRow {
  return { key, ticker: "", name, strategy_id: null, pct: "", amount: "", rounds: "", mode: "manual", held: false, heldRounds: "", heldFull: false, is_label: true };
}

const tradeSettingColumns = [
  { field: "pct", headerName: "간격(%)", headerTooltip: "매매 간격 (%)", width: 74 },
  { field: "rounds", headerName: "회차 수", width: 71 },
  { field: "amount", headerName: "금액(만원)", width: 96 },
] as const;

function AccountSettingsCard({
  view,
  accountId,
  selectedAccountId,
  switching,
  onAccountChange,
  onSaved,
  onOpenSignal,
  onOpenFailure,
  onSignalSent,
}: {
  view: View;
  accountId: string;
  selectedAccountId: string;
  switching: boolean;
  onAccountChange: (accountId: string) => void;
  onSaved: (next: View) => void;
  onOpenSignal: (row: RoundRow, signal: SlackSignal, label: string) => void;
  onOpenFailure: (row: RoundRow, failure: OrderFailure) => void;
  onSignalSent: () => Promise<void>;
}) {
  const toast = useToast();
  const currency = useTradeCurrency();
  const [drafts, setDrafts] = useState<DraftRow[]>(() => view.configs.map(rowFromConfig));
  const [groups, setGroups] = useState<HoldingsGroup[]>(view.groups ?? EMPTY_GROUPS);
  const [groupDraft, setGroupDraft] = useState<HoldingsGroupDraft | null>(null);
  const [sortActive, setSortActive] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [checkedKeys, setCheckedKeys] = useState<string[]>([]);
  const [search, setSearch] = useState("");
  const [selection, setSelection] = useState<{ accountId: string; ticker: string } | null>(null);
  const [detailOpen, setDetailOpen] = useState(false);
  const [detailMode, setDetailMode] = useState<"summary" | "detail">("summary");
  const openDetails = (ticker: string) => {
    setSelection({ accountId, ticker });
    setDetailMode("summary");
    setDetailOpen(true);
  };
  const [slack, setSlack] = useState(view.slack_enabled);
  const [slackTesting, setSlackTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [accountAssets, setAccountAssets] = useState<{
    summary: AccountSummary;
    holdings: Map<string, HoldingsRow>;
    dailyProfit?: number;
    days30Profit?: number;
  } | null>(null);
  const [memos, setMemos] = useState(view.memos);
  const [nowMs, setNowMs] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNowMs(Date.now()), 60_000);
    return () => window.clearInterval(timer);
  }, []);
  // 두 그리드(계좌 행·사고팔기 행)를 서로 맞추는 참조 — `alignedGrids` 가 읽는다.
  const accountGridRef = useRef<{ api: GridApi<TradeListRow> | null }>({ api: null });
  const tradeGridRef = useRef<{ api: GridApi<TradeListRow> | null }>({ api: null });
  const saveMemo = useStockMemoSave(
    useCallback((ticker: string, memo: string) => setMemos((prev) => ({ ...prev, [ticker]: memo })), []),
  );

  // 서버가 최신 값을 돌려주면(저장·계좌 전환) 초안도 그 값으로 맞춘다.
  useEffect(() => {
    setDrafts(view.configs.map(rowFromConfig));
    setGroups(view.groups ?? EMPTY_GROUPS);
    setPickerOpen(false);
    setSlack(view.slack_enabled);
    setMemos(view.memos);
  }, [view]);

  useEffect(() => {
    const controller = new AbortController();
    const errorMessage = "계좌 보유 지표를 불러오지 못했습니다.";
    async function loadHoldings() {
      try {
        const [response, dashResponse] = await Promise.all([
          fetch(`/api/assets?account=${encodeURIComponent(accountId)}`, {
            cache: "no-store",
            signal: controller.signal,
          }),
          fetch("/api/dashboard", { cache: "no-store", signal: controller.signal }).catch(() => null),
        ]);
        const payload = (await response.json()) as HoldingsResponse;
        const summary = payload.account_summaries?.find((row) => row.account_id === accountId);
        if (!response.ok || !payload.rows || !summary) {
          throw new Error(payload.error ?? errorMessage);
        }
        const dashPayload = dashResponse?.ok
          ? ((await dashResponse.json().catch(() => null)) as {
              accounts?: Array<{ account_id: string; daily_profit?: number; days30_profit?: number }>;
            } | null)
          : null;
        const dashAccount = dashPayload?.accounts?.find((row) => row.account_id === accountId);
        if (controller.signal.aborted) return;
        const rows = payload.rows.filter((row) => row.account_id === accountId);
        setAccountAssets({
          summary,
          holdings: new Map(rows.map((row) => [row.ticker, row])),
          dailyProfit: dashAccount?.daily_profit,
          days30Profit: dashAccount?.days30_profit,
        });
      } catch (error) {
        if (controller.signal.aborted) return;
        setAccountAssets(null);
        toast.error(error instanceof Error ? error.message : errorMessage);
      }
    }
    void loadHoldings();
    return () => controller.abort();
  }, [accountId, view, toast]);

  const isDirty =
    slack !== view.slack_enabled ||
    JSON.stringify(groups) !== JSON.stringify(view.groups ?? EMPTY_GROUPS) ||
    JSON.stringify(comparableDrafts(drafts)) !== JSON.stringify(comparableDrafts(view.configs.map(rowFromConfig)));

  const poolLabel = useCallback(
    (pool: string) => {
      const option = view.pool_options.find((item) => item.ticker_type === pool);
      return option ? formatPoolLabel(option) : pool;
    },
    [view.pool_options],
  );
  const updateRow = useCallback((key: string, patch: Partial<DraftRow>) => {
    setDrafts((prev) => prev.map((row) => (row.key === key ? { ...row, ...patch } : row)));
  }, []);

  const query = search.trim().toLowerCase();
  const usedTickers = new Set(drafts.map((row) => row.ticker));
  const candidates = pickerOpen
    ? view.ticker_options.filter(
      (option) =>
        !usedTickers.has(option.ticker) &&
        (option.ticker.toLowerCase().includes(query) || option.name.toLowerCase().includes(query)),
    )
    : [];
  const selectedRow =
    (selection?.accountId === accountId ? drafts.find((row) => row.ticker === selection.ticker) : undefined) ??
    drafts[0];
  const strategiesById = useMemo(
    () => new Map(view.strategies.map((strategy) => [strategy.strategy_id, strategy])),
    [view.strategies],
  );
  const selectedStrategy = selectedRow?.strategy_id ? strategiesById.get(selectedRow.strategy_id) : undefined;
  const details = selectedStrategy?.ticker === selectedRow?.ticker ? selectedStrategy : undefined;
  // 모달 제목의 간격%는 편집 중인 값이 아니라 저장된 설정을 보여 준다.
  const selectedConfig = view.configs.find((config) => config.strategy_id === selectedRow?.strategy_id);
  const quotesByTicker = useMemo(() => new Map(view.configs.map((config) => [config.ticker, config])), [view.configs]);
  const { gridRows, pinnedRows, tradeValuationKrw, realizedTodayKrw, realizedRecentKrw } = useMemo(() => {
    const stockRows = drafts.map((row): TradeListRow => {
      const strategy = row.strategy_id ? strategiesById.get(row.strategy_id) : undefined;
      const quote = quotesByTicker.get(row.ticker);
      const price = quote?.price ?? null;
      // 손익은 회차 기준(아래 손익 요약과 같은 값) — 증권사 평균단가(이동평균) 기준 평가손익을 덮는다.
      const rate = view.krw_rate;
      const validStrategy = strategy && strategy.ticker === row.ticker && !("error" in strategy) ? strategy : undefined;
      const pnl = validStrategy && rate != null ? validStrategy.history_summary : undefined;
      const status = validStrategy?.status;
      return {
        ...accountAssets?.holdings.get(row.ticker),
        ...row,
        pnl_krw: pnl && rate != null ? pnl.unrealized * rate : undefined,
        realized_krw: pnl && rate != null ? pnl.realized * rate : undefined,
        total_krw: pnl && rate != null ? pnl.total * rate : undefined,
        todayTrades: status?.today_trades,
        todayTradeCount: status?.today_buy_count != null && status?.today_sell_count != null
          ? { buy: status.today_buy_count, sell: status.today_sell_count }
          : undefined,
        recentTradeCount: status?.recent_buy_count != null && status?.recent_sell_count != null
          ? { buy: status.recent_buy_count, sell: status.recent_sell_count }
          : undefined,
        tradeUntil: buildTradeUntil(row.mode === "disabled" ? undefined : status),
        memo: memos[row.ticker] ?? "",
        statusRounds: validStrategy ? validStrategy.rounds.filter(hasRoundStatus) : [],
        current_price: price == null ? undefined : String(price),
        daily_change_pct: quote?.change_pct,
        mdd_pct: quote?.mdd_pct,
        high_drawdown_pct: quote?.high_drawdown_pct,
        average_daily_move_pct: quote?.average_daily_move_pct,
        mdd_partial: quote?.mdd_partial,
        currency,
        // 현재가 기준 회차 수량 — 서버 `round_buy_quantity` 와 같은 식(회차 금액 ÷ (현재가 × 환율), 내림).
        roundQuantity:
          price != null && view.krw_rate != null && Number.isSafeInteger(Number(row.amount))
            ? Math.floor((Number(row.amount) * 10_000) / (price * view.krw_rate))
            : null,
        held: Boolean(validStrategy && validStrategy.status.held_quantity > 0),
        heldRounds: !strategy || strategy.ticker !== row.ticker
          ? "미저장"
          : "error" in strategy ? "오류" : `${strategy.status.held_count}/${strategy.config.rounds}`,
        heldFull: Boolean(validStrategy && validStrategy.status.held_count >= validStrategy.config.rounds),
      };
    });
    const summary = accountAssets?.summary;
    const stockValues = stockRows.map((row) => row.valuation_krw ?? 0);
    const strategyTickers = new Set(drafts.filter((row) => row.mode !== "disabled").map((row) => row.ticker));
    const holdings = accountAssets && [...accountAssets.holdings.values()];
    const totalHoldings = holdings ? sumTradeHoldings(holdings) : undefined;
    const otherHoldings = holdings ? sumTradeHoldings(holdings.filter((row) => !strategyTickers.has(row.ticker))) : undefined;
    const tradeHoldings = holdings ? sumTradeHoldings(holdings.filter((row) => strategyTickers.has(row.ticker))) : undefined;
    const otherValue = otherHoldings?.valuation_krw;
    // 사고팔기 합계의 손익은 값이 있는 종목 행(회차 기준)의 합이다 — 미저장·오류 행 하나 때문에 전체 합계를 비우지 않는다.
    const tradePnl = sumDefined(stockRows.map((row) => row.pnl_krw));
    const tradeRealized = sumDefined(stockRows.map((row) => row.realized_krw));
    const tradeRealizedToday = sumDefined(
      drafts.map((row) => {
        const strategy = row.strategy_id ? strategiesById.get(row.strategy_id) : undefined;
        const rate = view.krw_rate;
        if (!strategy || strategy.ticker !== row.ticker || "error" in strategy || rate == null) return undefined;
        return strategy.status.realized_today != null ? strategy.status.realized_today * rate : undefined;
      }),
    );
    const tradeTotal = sumDefined(stockRows.map((row) => row.total_krw));
    const weights = summary && summary.total_assets_krw > 0 && otherValue != null
      ? displayWeights([summary.cash_balance_krw, otherValue, ...stockValues], summary.total_assets_krw)
      : [];
    const pinnedRows: TradeListRow[] = [
      {
        ...tradeListLabel(TOTAL_ROW_KEY, "합계"),
        // 기타 종목(증권사 기준) + 사고팔기 종목(회차 기준).
        pnl_krw: sumAll([otherHoldings?.pnl_krw, tradePnl]),
        return_pct: totalHoldings?.return_pct,
        valuation_krw: summary?.total_assets_krw,
        weight_pct: weights.length ? 100 : undefined,
      },
      { ...tradeListLabel(CASH_ROW_TICKER, "현금"), ticker: CASH_ROW_TICKER, valuation_krw: summary?.cash_balance_krw, weight_pct: weights[0] },
      {
        ...tradeListLabel(OTHER_HOLDINGS_TICKER, "기타 종목"),
        ...otherHoldings,
        weight_pct: weights[1],
      },
      {
        ...tradeListLabel(TRADE_TOTAL_ROW_KEY, "사고팔기 합계"),
        ...tradeHoldings,
        pnl_krw: tradePnl,
        realized_krw: tradeRealized,
        total_krw: tradeTotal,
        todayTradeCount: sumTradeCounts(stockRows, "todayTradeCount"),
        recentTradeCount: sumTradeCounts(stockRows, "recentTradeCount"),
        weight_pct: weights.length ? weights.slice(2).reduce((sum, weight) => sum + weight, 0) : undefined,
      },
    ];
    const weightedRows = stockRows.map((row, index) => ({ ...row, weight_pct: weights[index + 2] }));
    if (sortActive || !groups.length) {
      return {
        gridRows: weightedRows,
        pinnedRows,
        tradeValuationKrw: tradeHoldings?.valuation_krw,
        realizedTodayKrw: tradeRealizedToday,
        realizedRecentKrw: tradeRealized,
      };
    }

    const tickers = new Set(weightedRows.map((row) => row.ticker));
    const byAnchor = new Map<string | null, TradeListRow[]>();
    for (const group of groups) {
      const anchor = group.before_ticker && tickers.has(group.before_ticker) ? group.before_ticker : null;
      const groupRows = byAnchor.get(anchor) ?? [];
      groupRows.push({ ...tradeListLabel(group.id, group.name), is_group: true });
      byAnchor.set(anchor, groupRows);
    }
    return {
      gridRows: [...weightedRows.flatMap((row) => [...(byAnchor.get(row.ticker) ?? []), row]), ...(byAnchor.get(null) ?? [])],
      pinnedRows,
      tradeValuationKrw: tradeHoldings?.valuation_krw,
      realizedTodayKrw: tradeRealizedToday,
      realizedRecentKrw: tradeRealized,
    };
  }, [accountAssets, drafts, groups, sortActive, strategiesById, quotesByTicker, currency, view.krw_rate, memos]);

  const tradeListColumns = useMemo((): ColDef<TradeListRow>[] => [
    gridRowDragColumn<TradeListRow>(({ node }) => !node.rowPinned, 36),
    tickerColumn<TradeListRow>(),
    stockNameColumn<TradeListRow>({
      cellRenderer: ({ data, value }) => data?.is_group ? (
        <HoldingsGroupName
          name={data.name}
          disabled={saving}
          onEdit={() => setGroupDraft({ id: data.key, name: data.name })}
          onDelete={() => setGroups((current) => current.filter((group) => group.id !== data.key))}
        />
      ) : renderStockNameCell(value, { ticker: data?.ticker, isHeld: data?.held }),
    }),
    // 종목 메모 — 순위·전략·자산 관리 화면과 같은 값(종목에 붙는다). 그리드가 readOnlyEdit 라
    // 저장은 onCellEditRequest 가 한다(셀을 벗어나면 저장).
    {
      ...stockMemoColumn<TradeListRow>({
        field: "memo",
        editable: (row) => Boolean(row && !row.is_label),
      }),
      pinned: "left",
    },
    // 활성화 — 매수·매도 방향과 자동·수동을 함께 고른다.
    {
      colId: "mode",
      field: "mode",
      headerName: "활성화",
      headerTooltip: "자동은 즉시 주문, 수동은 확인 후 주문합니다. 선택하지 않은 방향은 정지합니다.",
      width: 116,
      pinned: "left",
      sortable: false,
      editable: false,
      suppressNavigable: true,
      suppressKeyboardEvent: () => true,
      cellClass: "strategyTradeModeCell",
      cellStyle: { paddingInline: "4px" },
      cellRenderer: ({ data, node }: { data?: TradeListRow; node: { rowPinned?: unknown } }) =>
        !data || node.rowPinned || data.is_label || data.is_group ? null : (
          <select
            className="form-select form-select-sm"
            aria-label={`${data.name} 활성화`}
            value={data.mode}
            disabled={saving}
            onMouseDown={(event) => event.stopPropagation()}
            onClick={(event) => event.stopPropagation()}
            onChange={(event) => updateRow(data.key, { mode: event.target.value as TradeMode })}
            style={{ width: "100%", paddingBlock: 2, paddingInlineEnd: 24, backgroundPosition: "right 6px center" }}
          >
            {view.mode_options.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        ),
    } satisfies ColDef<TradeListRow>,
    { ...dailyChange, pinned: "left" },
    { ...currentPrice, pinned: "left" },
    ...tradeSettingColumns.flatMap((column): ColDef<TradeListRow>[] => {
      const pctFormatter =
        column.field === "pct"
          ? {
            valueFormatter: ({ value, node }: { value?: unknown; node?: { rowPinned?: unknown } | null }) => {
              if (node?.rowPinned || value == null || value === "" || value === "-") return String(value ?? "");
              const num = Number(value);
              return Number.isFinite(num) ? `${num.toFixed(1)}%` : String(value);
            },
          }
          : {};
      return [
        {
          ...column,
          ...pctFormatter,
          pinned: column.field === "pct" ? "left" : undefined,
          type: "rightAligned",
          ...(column.field === "pct" ? { cellStyle: { fontWeight: 700 } } : {}),
          editable: ({ node, data }: { node: { rowPinned?: unknown }; data?: TradeListRow }) =>
            !saving && !node.rowPinned && !data?.is_group,
          cellClass: ({ node, data }: { node: { rowPinned?: unknown }; data?: TradeListRow }) =>
            !saving && !node.rowPinned && !data?.is_group ? "appEditableCell" : undefined,
        } as ColDef<TradeListRow>,
        ...(column.field === "pct"
          ? [
            {
              colId: "tradeUntil",
              headerName: "거래까지",
              headerTooltip: "보유 중이면 매수선(좌)~매도선(우) 사이 현재가 위치, 보유 0주이면 다음 1호 매수까지 남은 시간",
              width: 148,
              minWidth: 140,
              cellStyle: { display: "flex", alignItems: "center" },
              valueGetter: ({ data }) => {
                const item = data?.tradeUntil;
                if (!item) return null;
                if (item.kind === "range") return item.sortKey;
                if (item.open) return -1;
                const ms = Date.parse(item.entryAt);
                return Number.isFinite(ms) ? 10_000 + Math.max(0, (ms - nowMs) / 60_000) : 99_999;
              },
              tooltipValueGetter: ({ data }) => {
                const item = data?.tradeUntil;
                if (!item) return undefined;
                return item.kind === "entry" ? formatFirstEntryUntil(item, nowMs).tooltip : item.tooltip;
              },
              cellRenderer: ({ data, node }: { data?: TradeListRow; node?: { rowPinned?: unknown } }) => {
                if (!data || data.is_group || node?.rowPinned) return null;
                return <TradeUntilCell item={data.tradeUntil} nowMs={nowMs} />;
              },
            } satisfies ColDef<TradeListRow>,
            sessionTradeColumn(view.market_date, currency),
            { ...tradeCountColumn("recentTradeCount", "거래(30일)", "최근 30일(달력) 매수 / 매도 체결 횟수"), width: 155 },
            {
              field: "heldRounds", headerName: "보유", headerTooltip: "보유 회차 / 저장된 전체 회차", width: 58, type: "rightAligned",
              cellStyle: ({ data }) => ({
                fontWeight: 700,
                color: data?.heldFull ? "var(--tblr-red, #d63939)" : "inherit",
                backgroundColor: data?.heldFull ? "color-mix(in srgb, var(--tblr-red, #d63939) 15%, transparent)" : "transparent",
              }),
            } satisfies ColDef<TradeListRow>,
            {
              colId: "roundStatus",
              headerName: "상태",
              headerTooltip: "아래 회차 표의 상태 — 상태가 있는 회차만 회차 번호와 함께 보인다",
              // `2호 도달 매수슬랙 매수주문`(--fs-sm 뱃지)이 들어가는 폭 — 칸 좌우 여백을 6px 로 줄였다.
              // 넘치면 옆 칸을 덮지 않고 잘라낸다.
              width: 185,
              sortable: false,
              cellStyle: { overflow: "hidden", paddingLeft: 6, paddingRight: 6 },
              cellRenderer: ({ data }: { data?: TradeListRow }) => (
                <span style={{ display: "inline-flex", gap: 6, alignItems: "center", whiteSpace: "nowrap", fontSize: "var(--fs-sm)" }}>
                  {(data?.statusRounds ?? []).map((row) => (
                    <RoundStatus key={row.round} row={row} compact showRound={true} onOpenSignal={onOpenSignal} onOpenFailure={onOpenFailure} />
                  ))}
                </span>
              ),
            } satisfies ColDef<TradeListRow>,
            { ...averageDailyMoveColumn<TradeListRow>(), width: 84, minWidth: 84 },
          ]
          : []),
        // 회차금액 옆 읽기 전용 — 지금 현재가로 그 금액이 몇 주인지.
        ...(column.field === "amount"
          ? [{
            field: "roundQuantity",
            headerName: "회차수량",
            headerTooltip: "회차금액 ÷ (현재가 × 환율), 내림 — 현재가 기준 참고값 (1호 매수는 2배 적용)",
            width: 88,
            type: "rightAligned",
            valueFormatter: ({ value, node }) => (node?.rowPinned || value == null ? "" : `${formatNumber(value)}주`),
          } satisfies ColDef<TradeListRow>]
          : []),
      ];
    }),
    { ...quantity, headerName: "보유수량", width: 88 },
    tradeWeightColumn,
    returnPct, valuation, pnl,
    { ...pnl, colId: "realized_krw", headerName: "실현손익", headerTooltip: "회차 기준 — 아래 손익 요약과 같은 값", valueGetter: ({ data }) => data?.realized_krw },
    { ...pnl, colId: "total_krw", headerName: "합계 손익", headerTooltip: "평가손익 + 실현손익", valueGetter: ({ data }) => data?.total_krw },
    { ...highDrawdownColumn<TradeListRow>("high_drawdown_pct"), pinned: undefined },
    mddColumn<TradeListRow>({
      valueGetter: (row) => (row?.is_label || row?.key === TOTAL_ROW_KEY || row?.key === TRADE_TOTAL_ROW_KEY ? null : row?.mdd_pct),
      isPartial: (row) => Boolean(row?.mdd_partial),
    }),
  ], [saving, onOpenSignal, onOpenFailure, updateRow, view.market_date, currency, nowMs]);

  const tradeRowClass = ({ data }: RowClassParams<TradeListRow>) => [
    data?.is_group || data?.key === TOTAL_ROW_KEY || data?.key === TRADE_TOTAL_ROW_KEY ? "assetsGroupRow" : "",
    stockRowClass({ held: data?.held, trendBroken: data?.mode === "disabled" }),
    data?.key === selectedRow?.key ? "strategyTradeSelectedRow" : "",
  ].filter(Boolean).join(" ");
  const accountRows = pinnedRows.filter((row) => row.key !== TRADE_TOTAL_ROW_KEY);
  const tradeTotalRows = pinnedRows.filter((row) => row.key === TRADE_TOTAL_ROW_KEY);

  const handleRowDragEnd = ({ api }: RowDragEndEvent<TradeListRow>) => {
    // 그리드가 드롭을 반영한 다음 종목 순서와 그룹 위치를 함께 읽는다.
    queueMicrotask(() => {
      if (api.isDestroyed()) return;
      const orderedRows: TradeListRow[] = [];
      api.forEachNodeAfterFilterAndSort(({ data, rowPinned }) => {
        if (data && !rowPinned) orderedRows.push(data);
      });
      setDrafts((rows) => {
        const byKey = new Map(rows.map((row) => [row.key, row]));
        const ordered = orderedRows.flatMap(({ key }) => {
          const row = byKey.get(key);
          return row ? [row] : [];
        });
        return ordered.length === rows.length ? ordered : rows;
      });
      setGroups((current) => {
        const byId = new Map(current.map((group) => [group.id, group]));
        let nextTicker: string | null = null;
        const ordered: HoldingsGroup[] = [];
        for (let index = orderedRows.length - 1; index >= 0; index -= 1) {
          const row = orderedRows[index];
          if (!row.is_group) {
            nextTicker = row.ticker;
            continue;
          }
          const group = byId.get(row.key);
          if (group) ordered.push({ ...group, before_ticker: nextTicker });
        }
        return ordered.length === current.length ? ordered.reverse() : current;
      });
    });
  };

  const selectTicker = (option: TickerOption) => {
    if (!pickerOpen || usedTickers.has(option.ticker)) return;
    const key = nextDraftKey();
    setDrafts((prev) => [
      ...prev,
      { key, strategy_id: null, ticker: option.ticker, name: option.name, pct: "5", amount: String(view.default_round_size), rounds: "4", mode: "manual" },
    ]);
    setSelection({ accountId, ticker: option.ticker });
    setPickerOpen(false);
  };

  const deleteChecked = () => {
    const checked = new Set(checkedKeys);
    const deletedTickers = new Set(drafts.filter((row) => checked.has(row.key)).map((row) => row.ticker));
    setGroups((current) => current.map((group) => {
      if (!group.before_ticker || !deletedTickers.has(group.before_ticker)) return group;
      const anchor = drafts.findIndex((row) => row.ticker === group.before_ticker);
      const nextTicker = drafts.slice(anchor + 1).find((row) => !checked.has(row.key))?.ticker ?? null;
      return { ...group, before_ticker: nextTicker };
    }));
    setDrafts((rows) => rows.filter((row) => !checked.has(row.key)));
    setCheckedKeys([]);
  };

  const handleAccountChange = useCallback(
    (next: string) => {
      if (isDirty && !window.confirm("저장하지 않은 변경이 사라집니다. 계좌를 바꿀까요?")) return;
      onAccountChange(next);
    },
    [isDirty, onAccountChange],
  );

  const save = useCallback(async () => {
    const strategies = [];
    for (const row of drafts) {
      const label = row.name || row.ticker || "새 전략";
      const pct = Number(row.pct);
      const amount = Number(row.amount);
      const rounds = Number(row.rounds);
      if (!Number.isFinite(pct) || pct < view.pct_min || pct > view.pct_max) {
        return void toast.error(`${label}: 매매 간격은 ${view.pct_min}~${view.pct_max} 사이 숫자여야 합니다.`);
      }
      if (!Number.isSafeInteger(amount) || !Number.isSafeInteger(amount * 10_000) || amount < 1) return void toast.error(`${label}: 회차금액(만원)은 1 이상의 정수여야 합니다.`);
      if (!Number.isInteger(rounds) || rounds < view.rounds_min || rounds > view.rounds_max) {
        return void toast.error(`${label}: 회차 수는 ${view.rounds_min}~${view.rounds_max} 사이 정수여야 합니다.`);
      }
      // 이어서 운용하는 전략은 보유 회차보다 적게 줄일 수 없다(서버도 같은 검사를 한다).
      const strategy = row.strategy_id ? strategiesById.get(row.strategy_id) : undefined;
      if (
        strategy &&
        !("error" in strategy) &&
        strategy.ticker === row.ticker &&
        rounds < strategy.config.rounds &&
        rounds < strategy.status.held_count
      ) {
        return void toast.error(`${label}: 회차 수는 보유 회차(${strategy.status.held_count}) 이상이어야 합니다.`);
      }
      strategies.push({
        ...(row.strategy_id ? { strategy_id: row.strategy_id } : {}),
        ticker: row.ticker,
        trigger_pct: pct,
        round_size: amount,
        rounds,
        mode: row.mode,
      });
    }
    setSaving(true);
    try {
      const resp = await fetch("/api/strategy-trade", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          account_id: accountId,
          slack_enabled: slack,
          strategies,
          groups,
        }),
      });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload?.error ?? "설정을 저장하지 못했습니다.");
      onSaved(payload as View);
      toast.success("사고팔기 설정을 저장했습니다.");
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "설정을 저장하지 못했습니다.");
    } finally {
      setSaving(false);
    }
  }, [accountId, drafts, groups, onSaved, slack, strategiesById, toast, view.pct_max, view.pct_min, view.rounds_max, view.rounds_min]);

  const sendSlackTest = useCallback(async () => {
    setSlackTesting(true);
    try {
      const resp = await fetch("/api/strategy-trade/slack-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ account_id: accountId }),
      });
      const data = (await resp.json()) as { sent?: boolean; count?: number; error?: string };
      if (!resp.ok || data.error || !data.sent) throw new Error(data.error ?? "발송에 실패했습니다.");
      toast.success(`슬랙 발송 완료 (신호 ${data.count ?? 0}건)`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "슬랙 테스트 발송에 실패했습니다.");
    } finally {
      setSlackTesting(false);
    }
  }, [accountId, toast]);

  return (
    <>
      <section className="appSection">
        <div className="card appCard">
          <div className="card-body appCardBodyTight">
            <div className="appMainHeader">
              <div className="appMainHeaderLeft">
                <AccountSelect
                  accounts={view.account_options}
                  value={selectedAccountId}
                  onChange={handleAccountChange}
                  disabled={saving || switching}
                />
                {switching ? (
                  <span style={{ color: "var(--text-muted)", fontSize: "var(--fs-sm)", whiteSpace: "nowrap" }}>
                    불러오는 중…
                  </span>
                ) : null}
                <SlackAlarmField
                  checked={slack}
                  onChange={setSlack}
                  disabled={saving}
                  title="이 계좌 전략의 매수·매도 신호를 슬랙으로 보낸다 (장중 10분 간격 감시). 저장 버튼을 눌러야 반영된다."
                  testing={slackTesting}
                  onTest={() => void sendSlackTest()}
                />
              </div>
              <div className="appMainHeaderRight">
                <UnsavedChangesBadge show={isDirty} />
                <HoldingsGroupButton disabled={saving} onAdd={() => setGroupDraft({ id: null, name: "" })} />
                <GridToolbarButton
                  variant="add"
                  disabled={saving || view.ticker_options.length === 0}
                  onClick={() => {
                    setSearch("");
                    setPickerOpen(true);
                  }}
                />
                <GridToolbarButton variant="save" disabled={saving || !isDirty} onClick={() => void save()}>
                  {saving ? "저장 중…" : "저장"}
                </GridToolbarButton>
                <GridToolbarButton variant="delete" disabled={saving || checkedKeys.length === 0} onClick={deleteChecked} />
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="appSection appPageStack strategyTradeGrid">
        <aside className="card appCard" aria-label="종목 목록">
          <div className="card-body appCardBodyTight">
            <AccountStatusSummary
              limit={view.order_limit}
              realizedTodayKrw={realizedTodayKrw}
              totalTodayKrw={accountAssets?.dailyProfit}
              realizedRecentKrw={realizedRecentKrw}
              totalRecentKrw={accountAssets?.days30Profit}
              tradeValuationKrw={tradeValuationKrw}
              summary={accountAssets?.summary ?? null}
            />
            {/* 계좌 행(합계·현금·기타 종목)과 사고팔기 행을 헤더가 따로 보이는 두 그리드로 나눈다.
                두 그리드는 같은 컬럼을 쓰고 `alignedGrids` 로 칸 폭·가로 스크롤을 함께 움직인다. */}
            <AppAgGrid
              className="strategyTradeAccountGrid"
              rowData={EMPTY_TRADE_ROWS}
              columnDefs={tradeListColumns}
              theme={tradeGridTheme}
              height="auto"
              minHeight={0}
              getRowId={({ data }) => data.key}
              getRowClass={tradeRowClass}
              gridOptions={{
                ...tradeGridBaseOptions,
                defaultColDef: { sortable: false, resizable: true },
                pinnedTopRowData: accountRows,
                rowSelection: { mode: "multiRow", headerCheckbox: false, hideDisabledCheckboxes: true, isRowSelectable: () => false },
                alignedGrids: () => [tradeGridRef.current],
                onGridReady: ({ api }) => {
                  accountGridRef.current.api = api;
                },
              }}
            />
            <AppAgGrid
              rowData={gridRows}
              columnDefs={tradeListColumns}
              theme={tradeGridTheme}
              height="auto"
              minHeight={0}
              getRowId={({ data }) => data.key}
              getRowClass={tradeRowClass}
              rowClassDeps={[selectedRow?.key]}
              gridOptions={{
                ...tradeGridBaseOptions,
                stopEditingWhenCellsLoseFocus: true,
                readOnlyEdit: true,
                pinnedTopRowData: tradeTotalRows,
                rowSelection: {
                  mode: "multiRow", headerCheckbox: true, enableClickSelection: false, hideDisabledCheckboxes: true,
                  isRowSelectable: (node) => Boolean(node.data && !node.rowPinned && !node.data.is_group),
                },
                rowDragManaged: true,
                suppressMoveWhenRowDragging: true,
                suppressRowDrag: saving || sortActive,
                alignedGrids: () => [accountGridRef.current],
                onGridReady: ({ api }) => {
                  tradeGridRef.current.api = api;
                },
                onSortChanged: ({ api }) => setSortActive(api.getColumnState().some((column) => column.sort != null)),
                onRowDragEnd: handleRowDragEnd,
                onSelectionChanged: ({ api }) => setCheckedKeys(api.getSelectedRows().map((row) => row.key)),
                onCellEditRequest: ({ data, colDef, newValue }) => {
                  const field = colDef.field;
                  if (field === "pct" || field === "amount" || field === "rounds") {
                    updateRow(data.key, { [field]: String(newValue ?? "").trim() });
                  }
                  // readOnlyEdit 라 공용 메모 컬럼의 valueSetter 가 불리지 않는다 — 여기서 같은 저장 경로로 보낸다.
                  if (field === "memo" && !data.is_label) {
                    const memo = String(newValue ?? "").trim();
                    if (memo !== (data.memo ?? "")) void saveMemo(data.ticker, memo);
                  }
                },
                onCellClicked: ({ data, node, event, column }) => {
                  if (column.isCellEditable(node)) return;
                  const target = event?.target;
                  if (target instanceof Element && target.closest("button, a, input, select, textarea, [role='button'], .ag-row-drag")) return;
                  if (data && !node.rowPinned && !data.is_group) openDetails(data.ticker);
                },
                onCellKeyDown: (cellEvent) => {
                  const { data, event, node } = cellEvent;
                  if (!("column" in cellEvent) || cellEvent.column.isCellEditable(node)) return;
                  if (data && !node.rowPinned && !data.is_group && event instanceof KeyboardEvent && event.key === "Enter") {
                    openDetails(data.ticker);
                  }
                },
              }}
            />
          </div>
        </aside>

      </section>

      <AppModal
        open={detailOpen && selection?.accountId === accountId}
        title={
          selectedConfig ? (
            <>
              {selectedConfig.name} ({selectedConfig.ticker}) · <b style={{ fontWeight: 800 }}>{selectedConfig.trigger_pct}% 사고팔기</b>
            </>
          ) : (
            "매매 이력"
          )
        }
        size="full"
        onClose={() => setDetailOpen(false)}
      >
        <div className="strategyTradeDetailToolbar">
          <div className="appSegmentedToggle" role="group" aria-label="매매 이력 보기">
            {([["summary", "요약"], ["detail", "상세"]] as const).map(([mode, label]) => (
              <button key={mode} type="button" aria-pressed={detailMode === mode}
                className={`appSegmentedToggleButton${detailMode === mode ? " is-active" : ""}`}
                onClick={() => setDetailMode(mode)}>{label}</button>
            ))}
          </div>
        </div>
        {details ? (
          <StrategySection key={details.strategy_id} view={details} mode={detailMode}
            poolLabel={poolLabel(details.pool)} krwRate={view.krw_rate}
            onOpenSignal={onOpenSignal} onOpenFailure={onOpenFailure} onSignalSent={onSignalSent} />
        ) : (
          <div className="tableMuted">전략을 저장하면 운용 상세가 표시됩니다.</div>
        )}
      </AppModal>

      <HoldingsGroupDialog
        draft={groupDraft}
        onChange={setGroupDraft}
        onSave={({ id, name }) => {
          if (id) {
            setGroups((current) => current.map((group) => group.id === id ? { ...group, name } : group));
          } else {
            const group = { id: `group-${Date.now()}`, name, before_ticker: drafts[0]?.ticker ?? null };
            setGroups((current) => [...current, group]);
          }
        }}
      />
      <AppModal open={pickerOpen} title={view.country_code === "us" ? "미국 종목 선택" : "한국 종목 선택"} onClose={() => setPickerOpen(false)}>
        <input
          className="form-control mb-2"
          aria-label="종목명 또는 티커"
          placeholder="종목명 또는 티커 검색"
          value={search}
          autoFocus
          onChange={(event) => setSearch(event.target.value)}
        />
        <div className="list-group" style={{ maxHeight: "50vh", overflowY: "auto" }}>
          {candidates.slice(0, 50).map((option) => (
            <button key={option.ticker} type="button" className="list-group-item list-group-item-action" onClick={() => selectTicker(option)}>
              <strong>{option.ticker}</strong> {option.name}
              <div className="tableMuted">{option.kind === "stock" ? "개별주" : "ETF"} · {option.pools.map(poolLabel).join(" · ")}</div>
            </button>
          ))}
        </div>
        {candidates.length === 0 ? <p className="tableMuted mb-0">선택할 종목이 없습니다.</p> : null}
        {candidates.length > 50 ? <p className="tableMuted mb-0 mt-2">검색어를 입력하면 나머지 종목을 찾을 수 있습니다.</p> : null}
      </AppModal>
    </>
  );
}

/** 회차 표 앞쪽 고정 칸(위치~손익)의 왼쪽 위치 — 머리행 칸의 실제 위치를 잰다.
 *  내용에 따라 칸이 폭 상수보다 넓어질 수 있어 상수로 계산하면 고정 칸이 겹친다. */
function useStickyLefts(count: number) {
  const [lefts, setLefts] = useState<number[]>([]);
  const observerRef = useRef<ResizeObserver | null>(null);
  const headRowRef = useCallback(
    (row: HTMLTableRowElement | null) => {
      observerRef.current?.disconnect();
      observerRef.current = null;
      if (!row) return;
      const measure = () => {
        let left = 0;
        const next = Array.from(row.children).slice(0, count).map((cell) => {
          const offset = left;
          left += cell.getBoundingClientRect().width;
          return offset;
        });
        setLefts((prev) => (prev.length === next.length && prev.every((value, idx) => value === next[idx]) ? prev : next));
      };
      measure();
      observerRef.current = new ResizeObserver(measure);
      observerRef.current.observe(row);
      // 전체 표 폭이 같아도 고정 컬럼의 폭은 밀도·내용 변경으로 달라질 수 있다.
      Array.from(row.children).slice(0, count).forEach((cell) => observerRef.current?.observe(cell));
    },
    [count],
  );
  /** `start` 칸부터 `span` 칸을 차지하는 고정 칸 스타일 — 마지막 고정 칸 오른쪽에 경계선을 긋는다. */
  const stickyCell = (start: number, span = 1): React.CSSProperties =>
    lefts.length === count
      ? {
        position: "sticky",
        left: lefts[start],
        zIndex: 1,
        background: "var(--panel)",
        ...(start + span === count ? { boxShadow: "inset -2px 0 0 rgba(148,163,184,0.35)" } : null),
      }
      : {};
  return { headRowRef, stickyCell };
}

type ManualOrderPreview = {
  account_id: string; account_name: string; strategy_id: string; ticker: string; name: string;
  round: number; side: "buy" | "sell"; price: number; quantity: number; token: string;
  amount_limit?: OrderAmountLimit | null;
};

/** 서버에서 확인한 수동 주문 — Slack 신호를 남기고 자동 주문과 같은 호가(같은 쪽 1호가 지정가)로 바로 주문한다. */
function ManualOrderButton({ view, row, onSent }: { view: StrategyView; row: RoundRow; onSent: () => Promise<void> }) {
  const currency = useTradeCurrency();
  const toast = useToast();
  const [preview, setPreview] = useState<ManualOrderPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const side = row.held && row.round === view.status.held_count ? "sell" : row.is_next ? "buy" : null;
  if (side === null || !view.config.allowed_sides.includes(side)) return null;
  const active = row.slack_signals.some((signal) => signal.side === side);
  const ordered = row.order_sides.includes(side) || row.manual_orders.some((order) => order.side === side);
  const pendingSync = (row.pending_sync_sides ?? []).includes(side);
  const request = { account_id: view.account_id, strategy_id: view.strategy_id, round: row.round, side };
  const call = async <T,>(path: string, body: object): Promise<T> => {
    const response = await fetch(`/api/strategy-trade/manual-order${path}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ?? "수동 주문을 처리하지 못했습니다.");
    return result;
  };
  const prepare = async () => {
    setBusy(true);
    try { setPreview(await call<ManualOrderPreview>("/preview", request)); }
    catch (error) { toast.error(error instanceof Error ? error.message : "주문 확인 실패"); }
    finally { setBusy(false); }
  };
  const submit = async () => {
    if (!preview) return;
    setBusy(true);
    try {
      const result = await call<{ duplicate?: boolean; confirmation_required?: ManualOrderPreview }>("", {
        ...preview,
        confirm_amount_override: preview.amount_limit != null,
      });
      if (result.confirmation_required) {
        setPreview(result.confirmation_required);
        return;
      }
      toast.success(result.duplicate ? "같은 회차·방향의 주문 요청이 이미 있습니다." : "수동 주문을 냈습니다. 결과는 Slack 스레드로 알립니다.");
      setPreview(null);
      await onSent();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "주문 실패");
      setPreview(null);
      await onSent();
    } finally { setBusy(false); }
  };
  return (
    <>
      <button type="button" className="btn btn-sm" disabled={active || ordered || pendingSync || busy}
        title={active ? "이미 처리 중인 주문 요청이 있습니다" : ordered ? "진행 중인 주문이 있습니다" : pendingSync ? "방금 체결된 주문이 원장에 반영 중입니다" : "현재 호가로 바로 주문"}
        onClick={() => void prepare()}>{SIDE_WORDS[side]}주문</button>
      <AppModal open={preview !== null} title={`${SIDE_WORDS[side]}주문 확인`}
        onClose={() => { if (!busy) setPreview(null); }}
        footer={<div style={{ display: "flex", justifyContent: "flex-end", gap: 8, width: "100%" }}>
          <button type="button" className="btn" disabled={busy} onClick={() => setPreview(null)}>취소</button>
          <button type="button" className={preview?.amount_limit ? "btn btn-danger" : "btn btn-primary"} disabled={busy} onClick={() => void submit()}>
            {busy ? "주문 중…" : preview?.amount_limit ? "한도 초과로 주문" : "확인 후 주문"}
          </button>
        </div>}>
        {preview ? <dl style={{ display: "grid", gridTemplateColumns: "80px 1fr", gap: 8 }}>
          <dt>계좌</dt><dd>{preview.account_name}</dd>
          <dt>종목</dt><dd>{preview.name} ({preview.ticker})</dd>
          <dt>회차</dt><dd>{preview.round}호</dd>
          <dt>방향</dt><dd>{SIDE_WORDS[preview.side]}</dd>
          <dt>기준 가격</dt><dd>{formatPrice(preview.price, currency)}</dd>
          <dt>예상 수량</dt><dd>{preview.quantity.toLocaleString()}주</dd>
        </dl> : null}
        {preview?.amount_limit ? <OrderAmountLimitNotice limit={preview.amount_limit} /> : null}
        <p>확인하면 지금의 {preview?.side === "sell" ? "매도" : "매수"} 1호가 지정가로 바로 주문합니다(자동 주문과 같은 호가). 접수·체결 결과는 Slack 스레드로 알립니다.</p>
        <p style={{ color: "var(--text-muted)", marginBottom: 0 }}>체결 후에는 같은 신호로 재주문할 수 없습니다.</p>
      </AppModal>
    </>
  );
}

/** 선택한 전략의 운용 현황과 회차 표. */
type HistorySlot = {
  position: number;
  row: RoundRow | null;
  trades: Record<string, TradeBadge[]>;
};

const MONTH_DIVIDER = "2px solid rgba(148, 163, 184, 0.55)";

const monthEndStyle = (days: string[], idx: number): React.CSSProperties | undefined =>
  idx < days.length - 1 && days[idx].slice(0, 7) !== days[idx + 1].slice(0, 7)
    ? { borderRight: MONTH_DIVIDER }
    : undefined;

type MonthHeaderGroup = { key: string; label: string; colSpan: number };

/** 날짜 목록을 연속된 월(YYYY-MM) 단위로 묶어 2단 헤더 상단 월 행에 쓸 그룹을 만든다. */
function groupDaysByMonth(days: string[], spanForDay: (day: string) => number): MonthHeaderGroup[] {
  const multiYear = new Set(days.map((day) => day.slice(0, 4))).size > 1;
  const groups: MonthHeaderGroup[] = [];
  for (const day of days) {
    const ym = day.slice(0, 7);
    const month = Number(day.slice(5, 7));
    const span = spanForDay(day);
    const last = groups.at(-1);
    if (last && last.key === ym) {
      last.colSpan += span;
    } else {
      groups.push({ key: ym, label: multiYear ? `${day.slice(2, 4)}.${month}월` : `${month}월`, colSpan: span });
    }
  }
  return groups;
}

/** 요약·상세 테이블이 공유하는 2단 헤더 상단 월 행 셀. */
function TradeMonthHeaderCells({ groups }: { groups: MonthHeaderGroup[] }) {
  return (
    <>
      {groups.map((group, idx) => (
        <th
          key={group.key}
          colSpan={group.colSpan}
          className="strategyTradeMonthCell"
          style={idx < groups.length - 1 ? { borderRight: MONTH_DIVIDER } : undefined}
        >
          {group.label}
        </th>
      ))}
    </>
  );
}

/** 요약·상세의 날짜와 일별 등락률은 같은 형식으로 표시한다(월은 상단 행에 표시). */
function TradeDayHeading({
  day,
  changePct,
  dimmed = false,
}: {
  day: string;
  changePct: number | null | undefined;
  dimmed?: boolean;
}) {
  return (
    <div style={dimmed ? { opacity: 0.55 } : undefined}>
      <div>{day.slice(8, 10)}({WEEKDAY_NAMES[new Date(`${day}T00:00:00Z`).getUTCDay()]})</div>
      <div style={{ color: signColor(changePct), fontWeight: 700 }}>{formatSigned(changePct)}</div>
    </div>
  );
}

const HISTORY_DENSITIES = ["normal", "compact", "dense"] as const;

/** 요약과 상세는 동일한 회차 위치를 쓰고, 요약에서는 하루 매매 방향만 압축한다. */
function TradeHistorySummary({
  slots,
  summaryDays,
  today,
  prices,
  dayChangePcts,
  onOpenSignal,
  onOpenFailure,
}: {
  slots: HistorySlot[];
  summaryDays: string[];
  today: string;
  prices: StrategyView["position_prices"];
  dayChangePcts: StrategyView["trade_day_change_pcts"];
  onOpenSignal: (row: RoundRow, signal: SlackSignal, label: string) => void;
  onOpenFailure: (row: RoundRow, failure: OrderFailure) => void;
}) {
  const currency = useTradeCurrency();
  const { headRowRef, stickyCell } = useStickyLefts(4);
  const scrollRef = useRef<HTMLDivElement>(null);
  const tableRef = useRef<HTMLTableElement>(null);
  useFitDensity(scrollRef, tableRef, HISTORY_DENSITIES, [slots, summaryDays, prices, dayChangePcts, currency]);
  const hasDayCols = summaryDays.length > 0;
  const monthGroups = groupDaysByMonth(summaryDays, () => 1);
  const tradedDaySet = new Set(
    slots.flatMap((slot) => Object.entries(slot.trades).filter(([, badges]) => badges.length > 0).map(([day]) => day)),
  );
  return (
    <div ref={scrollRef} className="strategyTradeHistoryScroll">
      <table ref={tableRef} className="strategyTradeSummaryTable">
        <thead>
          <tr ref={headRowRef} className="strategyTradeMonthRow">
            <th rowSpan={hasDayCols ? 2 : undefined} style={stickyCell(0)}>회차</th>
            <th rowSpan={hasDayCols ? 2 : undefined} style={stickyCell(1)}>가격</th>
            <th rowSpan={hasDayCols ? 2 : undefined} style={stickyCell(2)}>체결가</th>
            <th rowSpan={hasDayCols ? 2 : undefined} style={stickyCell(3)}>손익%</th>
            <TradeMonthHeaderCells groups={monthGroups} />
          </tr>
          {hasDayCols ? (
            <tr className="strategyTradeDayRow">
              {summaryDays.map((day, idx) => (
                <th
                  key={day}
                  title={day}
                  style={{
                    ...(day === today ? { color: TODAY_COLOR, fontWeight: 800 } : null),
                    ...monthEndStyle(summaryDays, idx),
                  }}
                >
                  <TradeDayHeading
                    day={day}
                    changePct={dayChangePcts[day]}
                    dimmed={!tradedDaySet.has(day) && day !== today}
                  />
                </th>
              ))}
            </tr>
          ) : null}
        </thead>
        <tbody>
          {slots.map(({ position, row, trades }) => (
            <tr key={position}>
              <th scope="row" style={{ ...stickyCell(0), textAlign: "left" }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 4, whiteSpace: "nowrap" }}>
                  <span>{row ? `${row.round}호` : "—"}</span>
                  {row?.held ? <StatusBadge color="var(--tblr-green, #2fb344)" compact>보유</StatusBadge> : null}
                  {row && hasRoundStatus(row) ? (
                    <RoundStatus row={row} compact showRound={false} onOpenSignal={onOpenSignal} onOpenFailure={onOpenFailure} />
                  ) : null}
                </span>
              </th>
              <td style={stickyCell(1)}>{formatPrice(prices[String(position)], currency)}</td>
              <td style={stickyCell(2)}>{row?.held ? formatPrice(row.fill_price, currency) : "—"}</td>
              <td style={{ ...stickyCell(3), color: row?.held ? signColor(row.profit_pct) : undefined, fontWeight: 700 }}>
                {row?.held ? formatSigned(row.profit_pct) : "—"}
              </td>
              {summaryDays.map((day, idx) => (
                <td key={day} style={monthEndStyle(summaryDays, idx)}><DailyTradeBadges badges={trades[day] ?? []} /></td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {summaryDays.length === 0 ? <p className="tableMuted">표시할 거래일이 없습니다.</p> : null}
    </div>
  );
}

/** 요약·상세가 공유하는 현재가와 보유 평균단가 표시. 상세의 나머지 정보는 뒤에 이어 붙인다. */
function TradeMetricsLine({ view, children }: { view: StrategyView; children?: React.ReactNode }) {
  const currency = useTradeCurrency();
  return (
    <div style={{ display: "flex", gap: "4px 10px", flexWrap: "wrap", alignItems: "baseline", fontSize: "var(--fs-sm)" }}>
      <span>
        현재가 <b style={{ fontSize: "var(--fs-lg)", fontWeight: 800 }}>{formatCurrencyPrice(view.index.close, currency)}</b>
      </span>
      {view.status.held_quantity > 0 ? (
        <span>
          평균단가 <b>{formatPrice(view.status.average_price, currency)}</b>{" "}
          <b style={{ color: signColor(view.status.average_profit_pct) }}>{formatSigned(view.status.average_profit_pct)}</b>
        </span>
      ) : null}
      {children}
    </div>
  );
}

function StrategySection({
  view,
  mode,
  poolLabel,
  krwRate,
  onOpenSignal,
  onOpenFailure,
  onSignalSent,
}: {
  view: StrategyView | FailedStrategy;
  mode: "summary" | "detail";
  /** 전략의 가격 출처 표기. */
  poolLabel: string;
  krwRate: number | null;
  onOpenSignal: (row: RoundRow, signal: SlackSignal, label: string) => void;
  onOpenFailure: (row: RoundRow, failure: OrderFailure) => void;
  onSignalSent: () => Promise<void>;
}) {
  const currency = useTradeCurrency();
  // 위치~손익 칸은 고정하고 날짜별 칸만 가로로 움직인다.
  const { headRowRef, stickyCell } = useStickyLefts(ROUND_TABLE_FIXED_WIDTHS.length);
  const scrollRef = useRef<HTMLDivElement>(null);
  const tableRef = useRef<HTMLTableElement>(null);
  useFitDensity(scrollRef, tableRef, HISTORY_DENSITIES, [view, mode, currency]);
  if ("error" in view) {
    return (
      <div className="card appCard" style={cardStyle}>
        <span style={{ fontWeight: 800, fontSize: "var(--fs-base)" }}>{view.label}</span>
        <span style={{ color: "var(--text-muted)", fontSize: "var(--fs-sm)" }}>
          {poolLabel}
        </span>
        <div style={{ color: "var(--up-color, #d64545)", fontSize: "var(--fs-sm)" }}>
          {view.ticker} 보유 회차를 맞출 수 없습니다: {view.error}
        </div>
      </div>
    );
  }
  const { status, index } = view;
  const tradeDays = [
    ...new Set(Object.values(view.trades_by_position).flatMap((byDay) => Object.keys(byDay))),
  ].sort();
  // 여러 회차(행)에 걸쳐 체결이 있는 날만 체결 순서(`seq`)별 하위 열로 나눠 왼쪽→오른쪽 시간 순서를 맞춘다.
  const dayTimeSlots = new Map<string, number[] | null>(
    tradeDays.map((day) => {
      const rowEntries = Object.values(view.trades_by_position).filter((byDay) => (byDay[day]?.length ?? 0) > 0);
      if (rowEntries.length <= 1) return [day, null];
      const seqs = [
        ...new Set(
          rowEntries.flatMap((byDay) => byDay[day].map((badge) => badge.seq).filter((seq): seq is number => seq != null)),
        ),
      ].sort((a, b) => a - b);
      return [day, seqs.length > 1 ? seqs : null];
    }),
  );
  const dayColSpan = (day: string) => dayTimeSlots.get(day)?.length ?? 1;
  const columnCount = ROUND_TABLE_FIXED_WIDTHS.length + tradeDays.reduce((sum, day) => sum + dayColSpan(day), 0);
  const cycleEnds = new Set(view.cycle_end_days);
  // 사이클이 끝난 날 칸 오른쪽에 경계선 — 그 뒤 체결은 새 사이클이다.
  const cycleEndStyle = (day: string): React.CSSProperties =>
    cycleEnds.has(day) ? { borderRight: "2px solid var(--text-muted)" } : {};
  const today = new Date().toLocaleDateString("sv-SE", { timeZone: "Asia/Seoul" });
  // 사다리 위치마다 한 행 — 회차가 없는 위치(건너뛴 칸)도 그 가격대의 매매와 함께 행으로 둬 간격을 보여 준다.
  // 요약 탭에서는 최근 30일(summary_days) 안에 체결이 있는 위치만 포함해 30일 이전 체결 때문에 빈 행이 끼지 않게 한다.
  const summaryDaySet = new Set(view.summary_days);
  const tradedPositions =
    mode === "summary"
      ? Object.entries(view.trades_by_position)
          .filter(([, byDay]) => Object.keys(byDay).some((day) => summaryDaySet.has(day)))
          .map(([position]) => Number(position))
      : Object.keys(view.trades_by_position).map(Number);
  const positions = [...view.rounds.map((row) => row.position), ...tradedPositions];
  const firstPosition = Math.min(...positions);
  const lastPosition = Math.max(...positions);
  const slots = Array.from({ length: lastPosition - firstPosition + 1 }, (_, idx) => ({
    position: firstPosition + idx,
    row: view.rounds.find((item) => item.position === firstPosition + idx) ?? null,
    trades: view.trades_by_position[String(firstPosition + idx)] ?? {},
  }));
  if (mode === "summary") {
    return (
      <div className="strategyTradeDetailContent" style={cardStyle}>
        <TradeMetricsLine view={view} />
        <TradeHistorySummary
          slots={slots}
          summaryDays={view.summary_days}
          today={today}
          prices={view.position_prices}
          dayChangePcts={view.trade_day_change_pcts}
          onOpenSignal={onOpenSignal}
          onOpenFailure={onOpenFailure}
        />
      </div>
    );
  }
  // 최근 저점 선 — 행 가격이 저점 아래로 처음 내려가는 행 앞에 긋는다(모든 행이 저점 이상이면 맨 아래).
  // 행 가격은 표에 보이는 위치 가격이다 — 체결 뱃지도 이 칸에 놓이므로, 저점 날 산 체결이 선 위에 보인다.
  // 위치 가격이 없는 표(보유가 없어 기준이 없음)는 회차 매수선으로 판정한다.
  const hasPositionPrices = Object.keys(view.position_prices).length > 0;
  const lowLineIndex = slots.findIndex(({ position, row }) => {
    const level = hasPositionPrices ? view.position_prices[String(position)] : row?.buy_index;
    return level != null && level < index.recent_low;
  });
  const firstRoundPrice = view.rounds.find((row) => row.round === 1)?.buy_index;
  const aboveFirstRound = firstRoundPrice != null && firstRoundPrice > 0 && index.recent_high > 0
    ? { round: 1, pct: Number(((index.recent_high / firstRoundPrice - 1) * 100).toFixed(2)) }
    : null;
  // 저점이 회차 범위 아래에 있으면 마지막 회차에서 저점까지의 하락률을 표시한다.
  const lastLeveledRound = [...view.rounds].reverse().find((row) => row.buy_index != null) ?? null;
  const canBuy = view.config.allowed_sides.includes("buy");
  const canSell = view.config.allowed_sides.includes("sell");
  const nextRow = canBuy ? view.rounds.find((row) => row.is_next) ?? null : null;
  const belowLastRound =
    lastLeveledRound?.buy_index != null && lastLeveledRound.buy_index > 0
      ? {
        round: lastLeveledRound.round,
        pct: Number(((index.recent_low / lastLeveledRound.buy_index - 1) * 100).toFixed(2)),
      }
      : null;

  return (
    <div className="card appCard strategyTradeDetailContent" style={cardStyle}>
      <TradeMetricsLine view={view}>
        <span style={{ color: "var(--text-muted)" }}>
          체결 이력 {view.ledger_at.slice(5, 16).replace("T", " ")} 기준
        </span>
        {!canBuy ? (
          <span style={{ fontWeight: 700, color: "var(--text-muted)" }}>{canSell ? "매수 정지" : "정지"}</span>
        ) : status.waiting_first_entry ? (
          <span style={{ fontWeight: 700 }}>
            1호 진입 대기 — {status.first_entry_time} 매수 예정
          </span>
        ) : status.next_round == null ? (
          <span style={{ fontWeight: 700, color: "var(--text-muted)" }}>회차 소진 — 매도 대기</span>
        ) : null}
        {status.budget_short ? (
          <span style={actionBadgeStyle("var(--text-muted)")}>⏸ {status.next_round}호 회차 금액으로 1주 매수 불가</span>
        ) : status.cash_short ? (
          <span style={actionBadgeStyle("var(--text-muted)")}>⏸ {status.next_round}호 한도 소진 — 현금 부족</span>
        ) : nextRow?.close_entry ? (
          <span style={actionBadgeStyle(BUY_BADGE_COLOR)}>📉 {status.next_round}호 {status.first_entry_time} 매수!</span>
        ) : null}
        <HistorySummary summary={view.history_summary} krwRate={krwRate} />
      </TradeMetricsLine>

      {/* 회차 표 */}
      <div ref={scrollRef} className="strategyTradeHistoryScroll">
        <table ref={tableRef} className="strategyTradeDetailedTable">
          <colgroup>
            {ROUND_TABLE_FIXED_WIDTHS.map((width, idx) => (
              <col key={idx} style={{ width: `calc(${width}px * var(--trade-table-fixed-scale))` }} />
            ))}
            {tradeDays.flatMap((day) => Array.from({ length: dayColSpan(day) }, (_, slot) => (
              <col key={`${day}:${slot}`} style={{ width: "var(--trade-table-day-width)" }} />
            )))}
          </colgroup>
          <thead>
            <tr ref={headRowRef} className="strategyTradeMonthRow" style={{ color: "var(--text-muted)" }}>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, textAlign: "left", ...stickyCell(0) }}>위치</th>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, textAlign: "left", ...stickyCell(1) }}>회차</th>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, textAlign: "left", ...stickyCell(2) }}>상태</th>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, ...stickyCell(3) }}>위치 가격</th>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, ...stickyCell(4) }}>체결가</th>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, ...stickyCell(5) }}>수량</th>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, ...stickyCell(6) }} title="체결가 × 수량">금액</th>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, ...stickyCell(7) }} title="(현재가 − 체결가) × 수량">평가손익</th>
              <th rowSpan={tradeDays.length > 0 ? 2 : undefined} style={{ ...thStyle, ...stickyCell(8) }}>손익</th>
              <TradeMonthHeaderCells groups={groupDaysByMonth(tradeDays, dayColSpan)} />
            </tr>
            {tradeDays.length > 0 ? (
              <tr className="strategyTradeDayRow" style={{ color: "var(--text-muted)" }}>
                {tradeDays.map((day, idx) => (
                  <th
                    key={day}
                    colSpan={dayColSpan(day)}
                    title={cycleEnds.has(day) ? `${day} · 보유가 모두 비었습니다(사이클 종료)` : day}
                    style={{
                      ...thStyle,
                      textAlign: "center",
                      whiteSpace: "nowrap",
                      minWidth: "var(--trade-table-day-width)",
                      ...monthEndStyle(tradeDays, idx),
                      ...(day === today ? { color: TODAY_COLOR, fontWeight: 800 } : null),
                      ...cycleEndStyle(day),
                    }}
                  >
                    <TradeDayHeading day={day} changePct={view.trade_day_change_pcts[day]} />
                  </th>
                ))}
              </tr>
            ) : null}
          </thead>
          <tbody>
            <RecentPriceRow index={index} columnCount={columnCount} kind="high" />
            {slots.map(({ position, row, trades }, rowIdx) => {
              const tradeCells = tradeDays.flatMap((day, idx) => {
                const slotsForDay = dayTimeSlots.get(day);
                const dayBadges = trades[day];
                if (!slotsForDay) {
                  return (
                    <td
                      key={day}
                      style={{ ...tdStyle, textAlign: "center", ...monthEndStyle(tradeDays, idx), ...cycleEndStyle(day) }}
                    >
                      {dayBadges ? <DailyTradeBadges badges={dayBadges} /> : null}
                    </td>
                  );
                }
                return slotsForDay.map((seq, slotIdx) => {
                  const matched = dayBadges?.filter((badge) => badge.seq === seq);
                  const isFirst = slotIdx === 0;
                  const isLast = slotIdx === slotsForDay.length - 1;
                  return (
                    <td
                      key={`${day}:${seq}`}
                      style={{
                        ...tdStyle,
                        textAlign: "center",
                        paddingLeft: isFirst ? "var(--trade-table-cell-padding)" : "var(--trade-table-slot-padding)",
                        paddingRight: isLast ? "var(--trade-table-cell-padding)" : "var(--trade-table-slot-padding)",
                        ...(isLast ? monthEndStyle(tradeDays, idx) : null),
                        ...(isLast ? cycleEndStyle(day) : null),
                      }}
                    >
                      {matched?.length ? <DailyTradeBadges badges={matched} /> : null}
                    </td>
                  );
                });
              });
              const lowLine = rowIdx === lowLineIndex ? <RecentPriceRow index={index} columnCount={columnCount} kind="low" /> : null;
              if (row === null) {
                return (
                  <React.Fragment key={`empty-${position}`}>
                    {lowLine}
                    <tr style={{ borderTop: "1px solid rgba(148,163,184,0.15)" }}>
                      <td style={{ ...tdStyle, textAlign: "left", color: "var(--text-muted)", ...stickyCell(0) }}>{position}</td>
                      <td colSpan={2} style={{ ...tdStyle, ...stickyCell(1, 2) }} />
                      <td style={{ ...tdStyle, color: "var(--text-muted)", ...stickyCell(3) }}>{formatPrice(view.position_prices[String(position)], currency)}</td>
                      <td colSpan={5} style={{ ...tdStyle, ...stickyCell(4, 5) }} />
                      {tradeCells}
                    </tr>
                  </React.Fragment>
                );
              }
              const amounts = heldRoundAmounts(row);
              return (
                <React.Fragment key={row.round}>
                  {row.round === 1 && aboveFirstRound ? <PriceGapRow gap={aboveFirstRound} columnCount={columnCount} /> : null}
                  {lowLine}
                  <tr style={{ borderTop: "1px solid rgba(148,163,184,0.15)" }}>
                    <td style={{ ...tdStyle, textAlign: "left", color: "var(--text-muted)", ...stickyCell(0) }}>{position}</td>
                    <td style={{ ...tdStyle, textAlign: "left", fontWeight: 700, ...stickyCell(1) }}>
                      {row.round}호
                      {canBuy && row.is_next ? (
                        <span style={{ marginLeft: 5, color: "var(--text-muted)", fontSize: "var(--fs-sm)", fontWeight: 400 }}>
                          다음
                        </span>
                      ) : null}
                    </td>
                    <td style={{ ...tdStyle, textAlign: "left", ...stickyCell(2) }}>
                      <RoundStatus row={row} compact={false} showRound={false} onOpenSignal={onOpenSignal} onOpenFailure={onOpenFailure} />
                    </td>
                    <td style={{ ...tdStyle, color: "var(--text-muted)", ...stickyCell(3) }}>
                      <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 4 }}>
                        <span>{formatPrice(view.position_prices[String(position)], currency)}</span>
                        <ManualOrderButton view={view} row={row} onSent={onSignalSent} />
                      </div>
                    </td>
                    <td style={{ ...tdStyle, ...stickyCell(4) }}>
                      {row.held ? (
                        <>
                          <span className="strategyTradeFillPrice">
                            <b>{formatPrice(row.fill_price, currency)}</b>
                            {row.bought_on != null && row.source != null ? (
                              <span style={{ color: "var(--text-muted)" }}>
                                {row.bought_on.slice(5)} · {FILL_SOURCES[row.source].label}
                              </span>
                            ) : null}
                          </span>
                          {/* 팔 수 있는 회차(가장 깊은 보유)만 실제 매도 지정가 — 체결가 +간격%. */}
                          {canSell && row.round === status.held_count && row.sell_limit != null ? (
                            <div style={{ color: SELL_BADGE_COLOR, fontSize: "var(--fs-sm)", fontWeight: 700 }}>
                              매도 {formatPrice(row.sell_limit, currency)}
                              {row.rebuy_after_sell ? " 후 재매수" : ""}
                            </div>
                          ) : null}
                        </>
                      ) : canBuy && row.is_next ? (
                        // 다음 회차의 실제 매수 지정가 — 마지막 체결가 −간격%(위치 가격과 조금 다를 수 있다).
                        // 보유가 없으면 가격이 없고 다음 1호 매수 시각(한국시간)을 적는다.
                        <span style={{ color: BUY_BADGE_COLOR, fontWeight: 700 }}>
                          {row.buy_limit != null
                            ? `다음 매수 ${formatPrice(row.buy_limit, currency)}`
                            : `${status.first_entry_time} 매수 예정`}
                          {row.cash_short ? (
                            <span style={{ marginLeft: 6, color: "var(--text-muted)", fontWeight: 400 }}>한도 소진</span>
                          ) : null}
                        </span>
                      ) : null}
                    </td>
                    <td style={{ ...tdStyle, ...stickyCell(5) }}>{row.held ? `${formatNumber(row.quantity)}주` : "-"}</td>
                    <td style={{ ...tdStyle, ...stickyCell(6) }}>{formatAmount(amounts.cost, currency)}</td>
                    <td style={{ ...tdStyle, color: signColor(amounts.pnl), fontWeight: 700, ...stickyCell(7) }}>
                      {formatSignedAmount(amounts.pnl, currency)}
                    </td>
                    <td style={{ ...tdStyle, color: signColor(row.profit_pct), fontWeight: 700, ...stickyCell(8) }}>
                      {formatSigned(row.profit_pct)}
                    </td>
                    {tradeCells}
                  </tr>
                </React.Fragment>
              );
            })}
            {slots.length > 0 && lowLineIndex < 0 ? (
              <>
                {belowLastRound ? <PriceGapRow gap={belowLastRound} columnCount={columnCount} /> : null}
                <RecentPriceRow index={index} columnCount={columnCount} kind="low" />
              </>
            ) : null}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function StrategyTradeClient() {
  const toast = useToast();
  const [view, setView] = useState<View | null>(null);
  const [loading, setLoading] = useState(true);
  const [pendingAccountId, setPendingAccountId] = useState<string | null>(null);
  const requestSeqRef = useRef(0);
  const [managingSignal, setManagingSignal] = useState<SlackSignalActionTarget | null>(null);
  const [failureModal, setFailureModal] = useState<{ row: RoundRow; failure: OrderFailure } | null>(null);

  const load = useCallback(
    async (accountId: string | null, remembered = false) => {
      const seq = ++requestSeqRef.current;
      setLoading(true);
      setPendingAccountId(accountId);
      try {
        const query = accountId ? `?account_id=${encodeURIComponent(accountId)}` : "";
        const resp = await fetch(`/api/strategy-trade${query}`, { cache: "no-store" });
        const payload = await resp.json();
        if (seq !== requestSeqRef.current) return;
        // 기억해 둔 계좌가 더는 운영 가능한 계좌가 아니면 첫 계좌로 연다(다른 화면과 같은 방식).
        if (!resp.ok && remembered) return await load(null);
        if (!resp.ok) throw new Error(payload?.error ?? "운용 현황을 불러오지 못했습니다.");
        setView(payload as View);
        writeRememberedTradeAccountId((payload as View).account_id);
      } catch (error) {
        if (seq === requestSeqRef.current) {
          toast.error(error instanceof Error ? error.message : "운용 현황을 불러오지 못했습니다.");
        }
      } finally {
        if (seq === requestSeqRef.current) {
          setLoading(false);
          setPendingAccountId(null);
        }
      }
    },
    [toast],
  );

  const openSignalModal = useCallback(
    (row: RoundRow, signal: SlackSignal, label: string) => {
      if (!view?.account_id) return;
      const currentCurrency = view.country_code ? CURRENCY_BY_COUNTRY[view.country_code] ?? "KRW" : "KRW";
      const accountOption = view.account_options.find((account) => account.account_id === view.account_id);
      const accountLabel = accountOption ? `${accountOption.name} (${accountOption.account_id})` : view.account_id;
      const sideLabel = signal.side === "sell" && row.rebuy_after_sell ? "매도후재매수" : SIDE_WORDS[signal.side];
      const threadTs = signal.thread_ts ?? signal.key;
      const params = new URLSearchParams({
        account_id: view.account_id,
        thread_ts: threadTs,
        side: signal.side,
        round_no: String(row.round),
        ticker: row.ticker,
      });
      setManagingSignal({
        accountId: view.account_id,
        accountLabel,
        currency: currentCurrency,
        title: `${row.round}호 ${row.name}(${row.ticker})`,
        text: `${label} · ${row.quantity.toLocaleString()}주`,
        sideLabel,
        sideColor: signal.side === "sell" ? "var(--down-color, #2f6fd0)" : "var(--up-color, #d64545)",
        withdrawKey: signal.can_withdraw ? signal.key : null,
        statusUrl: `/api/strategy-trade/signal-action?${params.toString()}`,
        actionUrl: "/api/strategy-trade/signal-action",
        withdrawUrl: "/api/strategy-trade/withdraw-signal",
        actionPayload: {
          account_id: view.account_id,
          thread_ts: threadTs,
          side: signal.side,
          round_no: row.round,
          ticker: row.ticker,
        },
        withdrawPayload: {},
      });
    },
    [view],
  );

  useEffect(() => {
    // 마지막으로 고른 계좌는 브라우저에 기억한다(사고팔기 화면 전용 키).
    void load(readRememberedTradeAccountId(), true);
  }, [load]);

  if (loading && !view) {
    return (
      <PageFrame title="전략 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>불러오는 중…</div>
      </PageFrame>
    );
  }
  if (!view) {
    return (
      <PageFrame title="전략 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>데이터가 없습니다.</div>
      </PageFrame>
    );
  }
  if (view.account_id === null) {
    return (
      <PageFrame title="전략 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>
          사고팔기를 운영할 계좌가 없습니다 — 계좌 설정에서 운영 계좌에 증권사 API(나무·메리츠)를 연동하세요.
        </div>
      </PageFrame>
    );
  }

  const currency = view.country_code ? CURRENCY_BY_COUNTRY[view.country_code] : undefined;
  if (!currency) {
    return (
      <PageFrame title="전략 사고팔기" fullWidth>
        <div style={{ color: "var(--text-muted)", padding: 20 }}>지원하지 않는 계좌 국가입니다: {view.country_code ?? "-"}</div>
      </PageFrame>
    );
  }

  return (
    <PageFrame title="전략 사고팔기" fullWidth>
      <TradeCurrencyContext.Provider value={currency}>
        <div className="appPageStack">
          <AccountSettingsCard
            key={view.account_id}
            view={view}
            accountId={view.account_id}
            selectedAccountId={pendingAccountId ?? view.account_id}
            switching={loading}
            onAccountChange={(next) => void load(next)}
            onSaved={setView}
            onOpenSignal={openSignalModal}
            onOpenFailure={(row, failure) => setFailureModal({ row, failure })}
            onSignalSent={() => load(view.account_id)}
          />
        </div>

        <SlackSignalActionModal
          target={managingSignal?.accountId === view.account_id ? managingSignal : null}
          onClose={() => setManagingSignal(null)}
          onChanged={() => void load(view.account_id)}
        />
        <AppModal
          open={failureModal !== null}
          title={failureModal ? `${failureModal.row.round}호 ${SIDE_WORDS[failureModal.failure.side]}실패` : "주문 실패"}
          onClose={() => setFailureModal(null)}
          footer={<button type="button" className="btn btn-primary" onClick={() => setFailureModal(null)}>확인</button>}
        >
          {failureModal ? (
            <dl style={{ display: "grid", gridTemplateColumns: "80px 1fr", gap: 8, marginBottom: 12 }}>
              <dt>종목</dt><dd>{failureModal.row.name} ({failureModal.row.ticker})</dd>
              <dt>시각</dt><dd>{failureModal.failure.at.slice(0, 19).replace("T", " ")}</dd>
              <dt>실패 사유</dt><dd style={{ color: "var(--up-color, #d64545)", fontWeight: 600 }}>{failureModal.failure.reason}</dd>
            </dl>
          ) : null}
          <p style={{ color: "var(--text-muted)", marginBottom: 0 }}>
            슬랙 신호는 사유와 함께 회수됐으며, 한도·현금 등 조건이 해소되면 자동 또는 수동으로 다시 주문할 수 있습니다.
          </p>
        </AppModal>
      </TradeCurrencyContext.Provider>
    </PageFrame>
  );
}
