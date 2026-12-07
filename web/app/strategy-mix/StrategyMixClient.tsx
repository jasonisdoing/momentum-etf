"use client";

import type { CellStyle, ColDef } from "ag-grid-community";
import { useCallback, useEffect, useMemo, useState } from "react";
import { formatCurrencyPrice } from "@/lib/price-format";
import { IconCheck } from "@tabler/icons-react";

import {
  formatAccountLabel,
  type AccountOptionBase,
} from "../components/AccountSelect";
import {
  readRememberedMomentumEtfAccountId,
  writeRememberedMomentumEtfAccountId,
} from "../components/account-selection";
import { AppAgGrid } from "../components/AppAgGrid";
import { AppModal } from "../components/AppModal";
import { StatusBadge } from "../components/StatusBadge";
import { FormattedAlertMessage, SlackSignalActionModal, SlackSignalBadge, type SlackSignalActionTarget } from "../components/SlackSignalControls";
import { SlackAlarmField } from "../components/SlackAlarmField";
import { isTrendBroken, renderStockNameCell } from "@/lib/name-highlight";
import { updateStockMemo } from "@/lib/stocks-store";
import {
  AppLoadingProgress,
  startProgressRamp,
  type LoadingProgress,
} from "../components/AppLoadingProgress";
import { RealtimeMissingNotice } from "../components/RealtimeMissingNotice";
import { useRealtimeQuotes } from "../components/useRealtimeQuotes";
import { StrategyNotes } from "../components/StrategyNotes";
import { type HoldingChartData } from "../components/HoldingChart";
import { StrategyHoldingCharts } from "../components/StrategyHoldingCharts";
import { NavTabs } from "../components/NavTabs";
import { TickerDetailLink } from "../components/TickerDetailLink";
import { UnsavedChangesBadge } from "../components/UnsavedChangesBadge";
import { PageFrame } from "../components/PageFrame";
import { useToast } from "../components/ToastProvider";
import { createAppGridTheme } from "../components/app-grid-theme";
import { formatDateWithWeekday } from "@/lib/datetime";
import { FIXED_ASSET_NAME, FIXED_ASSET_ROW_CLASS, FIXED_ASSET_TICKER } from "@/lib/fixed-asset";
import {
  industryColumn,
  stockMemoColumn,
  stockNameColumn,
  stockRowClass,
  tickerColumn,
  formatSignedPct,
  signColor,
  renderSlotStatus,
  formatSlotTradeStatus,
  type SlotPlan,
} from "@/lib/grid-cells";
import { formatPoolLabel, type PoolLabelSource } from "@/lib/pool-label";
import { poolHasIndustry } from "@/lib/pool-industry";

const gridTheme = createAppGridTheme();

/** 접이식 전략 설명 — 운용 현황 섹션 상단(기본 접힘). */
const CURRENT_NOTES = [
  { title: "기준금액", body: "계좌 평가액(현금 포함)이 기준금액입니다. IS 고정 자산은 현재 비중대로 두고 나머지를 슬리브 비중대로 배정하며, 평가액이 바뀌면 목표 금액도 함께 바뀝니다. 해외 종목은 현재 환율로 환산하므로 환율 변동도 반영됩니다." },
  { title: "종목 배정", body: "개별 전략 엔진이 종목과 진입·청산 시점을 정합니다. 포트폴리오는 설정 비중, 모멘텀·신고가는 슬롯당 1/N로 배정합니다. 빈 슬롯은 현금이며 중복 종목 기준금액은 합산합니다." },
  { title: "매매 조정", body: "가격 변동에 따른 초과 비중 매도와 보유 종목 추가 매수를 각각 설정합니다. 신규 편입 매수와 전략 청산·목표 배정 축소는 별도로 적용합니다." },
  { title: "현금", body: "월초 자동 재배분은 하지 않습니다. 매수 자금이 부족하면 부족액을 표시하며 다른 종목을 임의로 매도하지 않습니다. 회수 매도 대금은 현금으로 남습니다." },
];

const hintStyle: React.CSSProperties = {
  color: "var(--text-muted)",
  fontSize: "var(--fs-sm)",
};

type AdjustmentMode = "" | "immediate" | "threshold" | "off";

function savedAdjustmentMode(value: number | "off" | null | undefined, offValue: number | "off"): AdjustmentMode {
  if (value == null) return "";
  if (value === offValue) return "off";
  return value === 0 ? "immediate" : "threshold";
}

/** 합성 슬리브 하나 — 슬롯 키(a·b·c)는 저장 순서대로 백엔드가 붙인다. */
type MixSleeve = {
  key: string;
  strategy: string;
  pool: string;
  /** 사용자가 붙인 표시 이름 — 비면 전략 이름을 쓴다. */
  name: string;
  /** 화면에 실제로 쓸 이름 — 위 이름이 있으면 그것, 없으면 전략 이름. */
  label: string;
  weight_pct: number;
  pool_label?: PoolLabelSource | null;
};

/** 통화가 다른 계좌는 목표 금액·주수를 낼 수 없어 셀렉터에서 걸러낸다. */
type AccountOption = AccountOptionBase & {
  currency?: string;
  /** 이 계좌의 슬리브 — 순서가 곧 슬롯(A·B·C). 이 화면에서 고른다. */
  sleeves: MixSleeve[];
  /** 조합이 다 정해졌는지 — 아니면 계산 대신 "고르세요" 를 보여준다. */
  mix_ready: boolean;
  /** 슬롯 키 → 표시 기호(백엔드 `mix_slot_marks` 단일 소스, A 부터). */
  slot_marks: Record<string, string>;
  /** 사고팔기 줄의 표시 이름 — 비어 있으면 "사고팔기". */
  mix_trade_name: string;
  country_code: string;
  /** 오늘의 액션 슬랙 알람 — 새 지시·수량 증가 시 발송. */
  mix_slack_enabled?: boolean;
  mix_harvest_pct: number | "off" | null;
  mix_refill_pct: number | null;
  /** 비워 두는 현금 몫(%) — 슬리브 배분과 합이 100 이다. */
  mix_cash_pct: number;
};
type StrategyOption = { value: string; label: string };
type MixPoolOption = PoolLabelSource & { country_code?: string | null; pool_kind?: string | null };

type Meta = {
  /** 합성을 운용하는 계좌 — 계좌 설정에서 '합성' 을 켠 계좌가 온다. */
  accounts: AccountOption[];
  strategy_options: StrategyOption[];
  pool_options: MixPoolOption[];
  /** 슬리브 개수 제한 — 백엔드 상수가 단일 소스. */
  min_sleeves: number;
  max_sleeves: number;
  /** 조합이 아직 없는 계좌에서 채울 입력 초안(전략·종목풀은 비어 있다). */
  default_sleeves: MixSleeve[];
  /**
   * `"전략:풀"` → 그 전략 화면에 저장된 설정 요약(읽기 전용 표시용).
   * 계좌가 아니라 조합에 매달려 있어 셀렉트를 바꾸면 즉시 그 조합의 설정이 보인다.
   */
  settings_summaries?: Record<string, { label: string; value: string }[]>;
  /** 기본 선택 계좌 — 목록의 첫 계좌. */
  account_id: string;
};

/** 한 행에서 슬리브 하나가 차지하는 값. 그 슬리브에 안 걸린 행은 전부 비어 있다. */
type HoldingSlot = {
  /** 슬리브별 몫(%) — 슬롯 합이 목표비중이다. */
  weight?: number | null;
  status?: string | null;
  /** 각 전략 화면과 같은 상태 컬럼(`renderSlotStatus`)이 쓰는 값. */
  plan?: SlotPlan | null;
  days?: number | null;
  is_new?: boolean | null;
  exit_reason?: string | null;
  /** 전략 수익률(이론값) — 모멘텀: 연속 시작 교체일 시가 대비 · 신고가: 진입가 대비. */
  return_pct?: number | null;
  /** 보유 기간 — 전략마다 단위가 달라 백엔드가 완성된 문자열로 내려준다("3주"·"12일"·"신규"). */
  held_label?: string | null;
  /** 차트의 진입 화살표 — 슬리브마다 편입 시점이 다르다. 모멘텀은 매수가를 들지 않아 날짜만 온다. */
  entry_date?: string | null;
  entry_price?: number | null;
  /** 행별 체결일 — 어제 확정 판정(오늘 체결)과 오늘 잠정 판정(내일 체결)을 가른다. */
  fill_date?: string | null;
};

type Holding = {
  ticker: string;
  name: string;
  sources: string[];
  weight_pct: number;
  /** 슬리브별 값 — 슬롯 키로 담긴다(a·b·c). */
  slots: Record<string, HoldingSlot>;
  price: number | null;
  change_pct: number | null;
  /** 적용 계좌가 있을 때만 온다 — 계좌 총자산 기준 목표 금액·주수와 현재 보유. */
  target_amount?: number | null;
  target_quantity?: number | null;
  /** 1주도 못 사는 종목 — 계좌가 백테스트 자본보다 작아 도달할 수 없는 목표다.
   *  종목·비중은 백테스트 것 그대로 두고 경고만 붙인다(목록에서 지우지 않는다). */
  unaffordable?: boolean;
  /** 계좌 금액·단주를 감안해 실제로 도달할 수 있는 비중 — 목표 주수 × 1주 값 ÷ 총자산.
   *  목표비중(백테스트 값)과의 차이가 단주로 못 채워 현금으로 남는 몫이다. */
  actual_weight_pct?: number | null;
  held_quantity?: number | null;
  /** 계좌 매입 평단 — 현재가를 실시간으로 덮어쓸 때 수익률을 다시 계산하는 데 쓴다. */
  average_buy_price?: number | null;
  /** 실제 수익률 — 계좌 매입 평단 대비. 전략수익률(이론값)과 별개이고 종목당 하나다. */
  return_pct?: number | null;
  held_value?: number | null;
  current_weight_pct?: number;
  trade_quantity?: number | null;
  /** 장중 이탈 예상(오늘 종가 확정 시) — 매매수량·상태에 예상으로 겹쳐 보여준다. */
  is_exit_forecast?: boolean;
  forecast_trade_quantity?: number | null;
  /** 이탈 후 남을 목표수량 — 목표수량 칸에 (예상)으로 겹쳐 쓴다. */
  forecast_target_quantity?: number | null;
  /** 업종 — 순위·모멘텀·신고가 화면과 같은 공용 맵(계좌 국가 전체). 없으면 빈 값. */
  industry?: string;
  /** 신규상장(🆕) — 전 화면 공용 판정. */
  new_listing?: boolean | null;
  listing_months?: number | null;
  /** 종목풀 설정 이평선 기준 이격(%) — 추세 이탈(행 전체 회색) 판정에 쓴다. */
  current_short_pct?: number | null;
  current_long_pct?: number | null;
  /** 목표 포트폴리오에 없는 보유 종목 — 목표 비중 0% 행으로 표 하단에 온다. */
  is_sell_all?: boolean;
  /** 전략 사고팔기에 등록된 종목 — 합성이 사고팔지 않는다(액션·슬랙 제외). */
  is_trade_strategy?: boolean;
  /** 고정 자산(IS) 행 — 총자산에는 들어가지만 합성이 사고팔지 않는다. */
  is_fixed_asset?: boolean;
};

/** 적용 계좌의 실제 상태 — 계산 기준 계좌의 원장(portfolio_master)에서 온다. */
type AccountState = {
  account_id: string;
  cash_balance: number;
  stock_value: number;
  total_assets: number;
  /** 고정 자산(IS) — 총자산에는 들어가지만 합성이 매매하지 않는다. 없는 계좌는 0. */
  fixed_asset_value?: number;
  fixed_asset_pct?: number;
};

type Positions = {
  capital_krw: number;
  currency: string;
  /** 금액 필드는 원화 계산값이며 표시할 때 이 환율로 나눈다. */
  krw_rate: number;
  computed_at: string;
  account_id: string;
  /** 표시용 시세 갱신에 쓰는 국가 코드(시세 소스가 국가별로 다르다). */
  country: string;
  as_of: string;
  live: boolean;
  /** 다음 거래일 — 모든 체결이 시가라 액션 묶음의 날짜가 된다. */
  next_trading_day: string | null;
  /** 계산 기준 계좌의 원장 상태. 없으면 비중만 보여준다. */
  account: AccountState | null;
  /** 과거 날짜 셀렉트용 — 신고가 화면과 같은 날짜 목록. */
  summary: {
    stock_pct: number;
    cash_pct: number;
    /** 계좌 금액·단주를 감안해 실제로 도달할 수 있는 비중(%). 목표와의 차이가 현금으로 남는다. */
    actual_stock_pct: number;
    actual_cash_pct: number;
    /** 슬리브별 현황 — 슬롯 키로 담긴다.
     *  slots_used = 목표가 찬 슬롯, held_count = 지금 실제로 들고 있는 종목 수. */
    slots: Record<
      string,
      {
        /** 슬리브 몫(%) — 저장 배분에서 IS 고정 자산 몫을 뺀 비율. */
        alloc_pct: number;
        slots_used: number;
        held_count: number;
        top_n: number;
        cash_pct: number;
      }
    >;
  };
  holdings: Holding[];
  order_signals: Record<string, { state: "sent" | "sending" | "filled_pending_sync"; withdraw_key: string | null }>;
  can_order: boolean;
  /** 이 계좌에 등록된 사고팔기 종목 — 비어 있지 않으면 현금 몫 안의 사고팔기 칸을 보여준다(보유 유무와 무관). */
  trade_tickers: string[];
  actions: {
    /** 슬리브별 액션 — 슬롯 키(a/b)로 담긴다. 그 전략에 없는 항목은 빈 목록/null 이다. */
    slots: Record<string, SlotActions>;
    /** 오늘의 액션 — 서버가 조립한 체결일 묶음(화면·슬랙 알람 공용 단일 소스). */
    groups: ActionGroup[];
  };
};

/** 슬리브 하나의 오늘 액션 — 전략에 따라 비는 항목이 있다. */
type SlotActions = {
  label: string;
  live: boolean;
  /** 다음 거래일 시가 매도(확정) — 자격 상실·이탈. */
  sells: { ticker: string; name: string; reason: string; return_pct: number | null }[];
  /** 장중 판정 기준 이탈 예상 — 오늘 종가로 확정된다. 화면 전용(알람 제외). */
  exit_forecast: { ticker: string; name: string; reason: string }[];
  /** 다음 거래일 시가에 새로 담는 것. */
  entries: {
    ticker: string;
    name: string;
    price: number | null;
    change_pct: number | null;
    value_mult: number | null;
  }[];
};

/** 슬롯 키는 순서가 정한다 — 백엔드 `MIX_SLEEVE_KEYS` 와 같은 순서여야 한다. */
const SLOT_KEY_ORDER = ["a", "b", "c", "d"] as const;
/** 사고팔기 줄 이름을 비워 두면 쓰는 이름. */
const TRADE_DEFAULT_NAME = "사고팔기";

type TradeCashUsage = {
  held: number;
  pct: number | null;
  cashTarget: number;
  targetRemain: number | null;
  actualCash: number | null;
  actualCashPct: number | null;
  otherExcessPct: number | null;
  over: boolean;
};

/** 사고팔기 줄·그룹 행이 공통으로 쓰는 남은 현금(실제 계좌 예수금 기준)과 목표 여유 차이 문구. */
function formatTradeCashDetail(
  usage: TradeCashUsage,
  options?: { cashAmountText?: string; prefixCashTarget?: boolean },
): string {
  const { cashTarget, targetRemain, actualCashPct, otherExcessPct, over } = usage;
  const amountSuffix = options?.cashAmountText ? ` ${options.cashAmountText}` : "";
  if (over && targetRemain != null) {
    const actualPart = actualCashPct != null ? ` · 남은 현금 ${actualCashPct.toFixed(1)}%${amountSuffix}` : "";
    return options?.prefixCashTarget
      ? `⚠ 현금 몫 ${cashTarget.toFixed(1)}% 를 ${(-targetRemain).toFixed(1)}%p 초과${actualPart}`
      : `⚠ 오늘 현금 목표 ${cashTarget.toFixed(1)}% 를 ${(-targetRemain).toFixed(1)}%p 초과${actualPart}`;
  }
  if (actualCashPct == null || targetRemain == null) {
    return options?.prefixCashTarget
      ? "계좌 평가액이 없어 비중을 계산할 수 없습니다"
      : `남은 현금 - (목표 여유 ${targetRemain == null ? "-" : `${targetRemain.toFixed(1)}%`})`;
  }
  const prefix = options?.prefixCashTarget ? `현금 몫 ${cashTarget.toFixed(1)}% · ` : "";
  const remainText = `남은 현금 ${actualCashPct.toFixed(1)}%${amountSuffix}`;
  const diff = otherExcessPct ?? 0;
  if (diff >= 0.05) {
    return `${prefix}${remainText} (목표 여유 ${targetRemain.toFixed(1)}% · 타 보유 +${diff.toFixed(1)}%p 초과)`;
  }
  if (diff <= -0.05) {
    return `${prefix}${remainText} (목표 여유 ${targetRemain.toFixed(1)}% · 슬리브 미매수 ${(-diff).toFixed(1)}%p 포함)`;
  }
  return options?.prefixCashTarget
    ? `${prefix}${remainText}`
    : `${remainText} (오늘 현금 목표 ${cashTarget.toFixed(1)}% 기준)`;
}


/** 보유 표 행 — 현금 행도 같은 표에 넣는다 (비중 합이 100%임을 한눈에 보이게). */
// 보유 목록 안쪽 탭 — 모멘텀·신고가 화면과 같은 구성. 차트는 열 때만 그린다.
const HOLDINGS_TABS = [
  { key: "list", label: "종목" },
  { key: "chart", label: "차트" },
] as const;
type HoldingsTab = (typeof HOLDINGS_TABS)[number]["key"];

type PositionRow = Holding & {
  is_cash?: boolean;
  /** 종목 메모 — 계좌가 아니라 종목에 붙는다(자산 관리·순위 화면과 같은 값). */
  memo?: string;
  amount: number | null;
  shares: number | null;
  /** 행 고유 키 — 같은 종목이 여러 슬리브에 분리 표시되므로 티커만으로는 겹친다. */
  row_key?: string;
  /** 맨 위 전체 합계 행. */
  is_total?: boolean;
  /** 슬리브 그룹 헤더 행 — 그 슬리브의 합계·요약을 담는다. */
  is_group?: boolean;
  /** 이 행이 속한 슬리브(분리 표시). 현금·전량 매도·고정 자산 행은 없다. */
  group_slot?: string;
  /** 그룹·합계 행의 상태 칸 문구(슬롯 n/n · 현금 % 등). */
  group_note?: string;
  /** 사고팔기 그룹 행 — 현금 몫 안에서 사고팔기가 쓰는 금액을 묶는다. */
  is_trade_group?: boolean;
  /** 사고팔기 보유가 현금 몫을 넘었다 — 빨간 경고로 표시한다. */
  trade_over_cash?: boolean;
  /** 여러 슬리브에 걸친 종목의 이 슬리브 몫 비율(0~1) — 금액 분할에 쓴 값. */
  split_factor?: number;
  /** 그룹·합계 행의 전략수익률(몫 가중 평균) — 종목 행은 slots 에서 계산한다. */
  strategy_return_pct?: number | null;
};

/** 오늘의 액션 한 줄. 같은 체결 시점끼리 묶고 묶음 안에서는 보유 표와 같은 종목 순서다. */
type ActionItem = {
  key: string;
  side: "sell" | "buy";
  title: string;
  text: string;
  quantity: number;
  /** 정렬용 — 표(티커 순)와 같은 기준으로 세운다. */
  ticker: string;
};
type ActionGroup = {
  key: string;
  title: string;
  items: ActionItem[];
  funding_warning?: string;
  // "today" = 실행일이 그 시장의 현지 오늘(오늘의 액션), "later" = 다음 거래일(내일의 액션).
  section?: "today" | "later";
};

/** 액션 그룹 목록 — 오늘·내일 두 섹션이 같은 모양으로 그린다. */
function ActionGroupList({ groups, signals, onSelect, onManageSignal }: {
  groups: ActionGroup[];
  signals?: Positions["order_signals"];
  onSelect?: (item: ActionItem) => void;
  onManageSignal?: (item: ActionItem, withdrawKey: string | null) => void;
}) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {groups.map((group, groupIndex) => (
        <div key={group.key}>
          {group.funding_warning ? <div role="alert">{group.funding_warning}</div> : null}
          <div style={{ fontWeight: 700, marginBottom: 4 }}>
            {groupIndex + 1}. {group.title}
            <span style={{ ...hintStyle, marginLeft: 8, fontWeight: 500 }}>
              매도 {group.items.filter((item) => item.side === "sell").length}건 · 매수{" "}
              {group.items.filter((item) => item.side === "buy").length}건
            </span>
          </div>
          <ul style={{ margin: 0, paddingLeft: 18, display: "flex", flexDirection: "column", gap: 4 }}>
            {group.items.map((item) => {
              const signal = signals?.[item.key];
              const direction = item.side === "sell" ? "매도" : "매수";
              const withdrawKey = signal?.withdraw_key ?? null;
              return (
                <li key={item.key}>
                  <strong style={{
                    color: item.side === "sell" ? "var(--down-color, #2f6fd0)" : "var(--up-color, #d64545)",
                  }}>
                    {item.title}
                  </strong>{" "}
                  — {item.text}
                  {signal ? (
                    <span style={{ marginInlineStart: 8 }}>
                      {signal.state === "sent" ? (
                        <SlackSignalBadge
                          label="수동주문"
                          color="var(--tblr-green, #2fb344)"
                          compact
                          title="눌러서 주문·정정·취소·회수"
                          onClick={onManageSignal ? () => onManageSignal(item, withdrawKey) : undefined}
                        />
                      ) : signal.state === "filled_pending_sync" ? (
                        <StatusBadge compact color="var(--tblr-azure, #4299e1)">체결 · 동기화 대기</StatusBadge>
                      ) : (
                        <StatusBadge compact color="var(--text-muted)">슬랙 발송 확인 필요</StatusBadge>
                      )}
                    </span>
                  ) : onSelect ? (
                    // 줄 높이를 늘리지 않게 발송됨 뱃지(StatusBadge compact)와 같은 크기로 그린다.
                    <button type="button" className="btn btn-sm" style={{
                      marginInlineStart: 8, padding: "0 4px", minHeight: 0, borderRadius: 3,
                      fontSize: "var(--fs-sm)", lineHeight: 1.4, verticalAlign: "baseline",
                      ...(item.side === "buy"
                        ? { color: "var(--tblr-orange, #f76707)", borderColor: "var(--tblr-orange, #f76707)" }
                        : null),
                    }}
                      aria-label={`${item.ticker} ${direction} 주문`} onClick={() => onSelect(item)}>
                      {direction}
                    </button>
                  ) : null}
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </div>
  );
}

/** 합성 전략 — 계좌의 슬리브를 저장된 배분으로 함께 운용하는 화면.
 *  오늘 보유해야 할 종목과 현금 비중·오늘의 액션을 보여준다. 전략 설정은 각 전략 화면의 저장값을 쓰고,
 *  배분은 이 화면 헤더에서 정한다. 합성 자체의 백테스트는 두지 않는다(각 전략 화면의 백테스트만 쓴다). */
export function StrategyMixClient() {
  const toast = useToast();
  /** 종목 메모 저장 — 순위·모멘텀 화면과 같은 API(종목에 붙는다). */
  const saveMemo = useCallback(
    async (ticker: string, memo: string) => {
      try {
        await updateStockMemo(ticker, memo);
        toast.success("메모 저장 완료");
      } catch (error) {
        toast.error(error instanceof Error ? error.message : "메모 저장에 실패했습니다.");
      }
    },
    [toast],
  );
  // 계좌 하나만 고른다 — 슬리브별 종목풀은 계좌 설정에 붙어 있다.
  const [accountId, setAccountId] = useState<string>("");
  const [accountOptions, setAccountOptions] = useState<AccountOption[]>([]);
  // 조합 셀렉트 선택지(전략·종목풀) — 계좌 목록과 같은 응답으로 온다.
  const [meta, setMeta] = useState<Meta | null>(null);

  // 계산 기준은 계좌다 — 슬리브별 풀은 서버가 계좌 설정에서 꺼낸다(계좌 설정이 단일 소스).
  const selectedAccount = accountOptions.find((option) => option.account_id === accountId) ?? null;
  // 저장된 슬리브. 아직 고르지 않은 계좌는 백엔드가 준 빈 초안을 채운다 — 슬롯 칸이
  // 하나도 안 뜨면 조합을 고를 수가 없다.
  const sleeves = useMemo(
    () => (selectedAccount?.sleeves?.length ? selectedAccount.sleeves : (meta?.default_sleeves ?? [])),
    [selectedAccount, meta?.default_sleeves],
  );
  /** 슬롯(a/b/c) → 「A. 모멘텀」처럼 슬롯 기호 + 계좌가 고른 전략 이름.
   *  슬리브가 같은 전략일 수 있으므로 전략 이름만으로는 구분되지 않는다. */
  const slotMark = (slot: string) => selectedAccount?.slot_marks[slot] ?? "";
  // 사고팔기 기호 — 마지막 슬리브 기호 다음 알파벳(A·B·C 면 D). 표는 저장된 슬리브, 설정 칸은 편집 중 슬리브 기준.
  const tradeMarkAfter = (keys: string[]): string =>
    keys.length ? String.fromCharCode(slotMark(keys[keys.length - 1]).charCodeAt(0) + 1) : "";
  const tradeLabel = `${tradeMarkAfter(sleeves.map((sleeve) => sleeve.key))}. ${selectedAccount?.mix_trade_name || TRADE_DEFAULT_NAME}`;
  const slotLabel = (slot: string) => {
    const sleeve = sleeves.find((row) => row.key === slot);
    const mark = slotMark(slot);
    if (!sleeve) return mark;
    return sleeve.label ? `${mark}. ${sleeve.label}` : mark;
  };
  /** 이 계좌의 슬롯 키 — 표·요약·액션이 모두 이 목록을 돌며 그린다(고정 배열 금지). */
  const slotKeys = useMemo(() => sleeves.map((row) => row.key), [sleeves]);

  // 운용 현황 탭.
  const [positions, setPositions] = useState<Positions | null>(null);
  const [selectedAction, setSelectedAction] = useState<{ item: ActionItem; accountId: string; accountLabel: string } | null>(null);
  const [managingSignal, setManagingSignal] = useState<SlackSignalActionTarget | null>(null);
  const [sendingAction, setSendingAction] = useState(false);
  const [sendActionError, setSendActionError] = useState<string | null>(null);
  const [positionsLoading, setPositionsLoading] = useState(false);
  const [positionsError, setPositionsError] = useState<string | null>(null);
  const [positionsProgress, setPositionsProgress] =
    useState<LoadingProgress | null>(null);
  /** 계좌를 저장하면 목표 금액이 달라지므로 운용 현황를 다시 계산한다. */
  const [positionsReloadKey, setPositionsReloadKey] = useState(0);
  // 계좌 목록(메타)을 못 받으면 운용 현황 자리에 오류를 보여준다.
  const [metaError, setMetaError] = useState<string | null>(null);

  // 진입 시에는 계좌 목록만 받는다 — 계산은 탭·버튼이 시작한다.
  useEffect(() => {
    let alive = true;
    void (async () => {
      try {
        const response = await fetch("/api/strategy-mix/meta", {
          cache: "no-store",
        });
        const payload = (await response.json()) as Meta & { error?: string };
        if (!response.ok || payload.error)
          throw new Error(
            payload.error ?? "합성 운용 계좌 목록을 불러오지 못했습니다.",
          );
        if (!alive) return;
        const accounts = payload.accounts ?? [];
        setMeta(payload);
        setAccountOptions(accounts);
        // 마지막으로 고른 계좌는 브라우저에 기억한다(다른 화면의 계좌 셀렉터와 같은 공용 키).
        const remembered = readRememberedMomentumEtfAccountId();
        const initial =
          remembered && accounts.some((option) => option.account_id === remembered)
            ? remembered
            : payload.account_id;
        setAccountId(initial);
      } catch (loadError) {
        if (alive)
          setMetaError(
            loadError instanceof Error
              ? loadError.message
              : "합성 운용 계좌 목록을 불러오지 못했습니다.",
          );
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  // 운용 현황 — 계좌가 정해지면 자동 계산한다 (매일 보는 운영 화면이라 버튼을 두지 않는다).
  useEffect(() => {
    if (!accountId) return;
    let alive = true;
    setPositionsLoading(true);
    setPositionsError(null);
    setPositionsProgress({
      percent: 10,
      message: "두 전략의 운용 현황를 계산하는 중",
    });
    const stopRamp = startProgressRamp(setPositionsProgress);
    void (async () => {
      try {
        const params = new URLSearchParams({ account_id: accountId });
        const response = await fetch(
          `/api/strategy-mix/positions?${params.toString()}`,
          {
            cache: "no-store",
          },
        );
        const payload = (await response.json()) as Positions & {
          error?: string;
        };
        if (!response.ok || payload.error)
          throw new Error(
            payload.error ?? "합성 운영 상태를 불러오지 못했습니다.",
          );
        if (alive) setPositions(payload);
      } catch (positionsFetchError) {
        if (alive)
          setPositionsError(
            positionsFetchError instanceof Error
              ? positionsFetchError.message
              : "합성 운영 상태를 불러오지 못했습니다.",
          );
      } finally {
        stopRamp();
        if (alive) {
          setPositionsLoading(false);
          setPositionsProgress(null);
        }
      }
    })();
    return () => {
      alive = false;
      stopRamp();
    };
  }, [accountId, positionsReloadKey]);


  // 목표 금액의 기준 = 적용 계좌의 총자산(주식 평가액 + 현금). 계좌가 없으면 비중만 보여준다.
  const totalAsset = positions?.account?.total_assets ?? null;
  const displayCurrency = selectedAccount?.currency;
  const displayRate = positions?.krw_rate;
  const formatPrice = useCallback((value: number | null | undefined): string => {
    if (value == null || !displayCurrency) return "-";
    return formatCurrencyPrice(value, displayCurrency);
  }, [displayCurrency]);
  const formatAmount = useCallback((value: number | null | undefined): string => {
    if (value == null || !displayCurrency || !displayRate || displayRate <= 0) return "-";
    return formatCurrencyPrice(value / displayRate, displayCurrency);
  }, [displayCurrency, displayRate]);

  // 표시용 현재가·일간(%)만 60초마다 갱신한다 — 목표·매매수량은 5분 캐시된 판정 결과다.
  const { quotes, missing: quoteMissing } = useRealtimeQuotes(
    positions?.country ?? "",
    (positions?.holdings ?? []).map((row) => row.ticker),
  );

  // 사고팔기 사용량 및 실제 계좌 현금 — 목표 현금 여유(오늘 현금 목표 - 사고팔기)와 실제 계좌 남은 현금을 함께 계산해
  // 타 보유 초과분·슬리브 미매수분 때문에 두 숫자가 어긋나지 않게 한다.
  // 표시 여부는 등록 종목 유무(구조)로 정한다 — 보유가 0 이어도 칸은 남는다.
  const tradeUsage = useMemo<TradeCashUsage | null>(() => {
    if (!positions?.trade_tickers?.length) return null;
    const held = positions.holdings
      .filter((holding) => holding.is_trade_strategy)
      .reduce((acc, holding) => acc + (holding.held_value ?? 0), 0);
    const pct = positions.capital_krw > 0 ? (held / positions.capital_krw) * 100 : null;
    const cashTarget = positions.summary.cash_pct;
    const targetRemain = pct == null ? null : cashTarget - pct;
    const actualCash = positions.account?.cash_balance ?? null;
    const actualCashPct =
      totalAsset && totalAsset > 0 && actualCash != null ? (actualCash / totalAsset) * 100 : null;
    const otherExcessPct =
      targetRemain != null && actualCashPct != null ? targetRemain - actualCashPct : null;
    return {
      held,
      pct,
      cashTarget,
      targetRemain,
      actualCash,
      actualCashPct,
      otherExcessPct,
      over: targetRemain != null && targetRemain < 0,
    };
  }, [positions, totalAsset]);

  // 슬리브별 현재 실제 보유 비중과 목표 주식 비중 대비 차이(%p) — 설정 줄과 보유 표가 같은 분할 비율을 쓴다.
  const sleeveHeldByKey = useMemo(() => {
    if (!positions || !totalAsset || totalAsset <= 0) return {};
    const result: Record<string, { currentPct: number; targetStockPct: number; diffPct: number }> = {};
    for (const [slotKey, summary] of Object.entries(positions.summary.slots)) {
      let currentPct = 0;
      for (const holding of positions.holdings) {
        if (holding.is_sell_all || holding.is_fixed_asset) continue;
        if (!(holding.sources ?? []).includes(slotKey)) continue;
        const slotWeight = holding.slots?.[slotKey]?.weight ?? 0;
        const factor =
          holding.weight_pct > 0
            ? slotWeight / holding.weight_pct
            : 1 / Math.max(holding.sources.length, 1);
        const pct =
          holding.current_weight_pct ?? (holding.held_value != null ? (holding.held_value / totalAsset) * 100 : 0);
        currentPct += pct * factor;
      }
      const targetStockPct = summary.alloc_pct - summary.cash_pct;
      result[slotKey] = { currentPct, targetStockPct, diffPct: currentPct - targetStockPct };
    }
    return result;
  }, [positions, totalAsset]);

  const positionRows = useMemo<PositionRow[]>(() => {
    if (!positions) return [];
    // 현금은 빈 슬롯마다 나누지 않고 한 행으로 맨 위에 둔다 — 계좌 현금은 한 덩어리다.
    const cashRow: PositionRow = {
      ticker: "__cash__",
      name: "현금",
      sources: [],
      weight_pct: positions.summary.cash_pct,
      // 실제목표 현금 — 단주로 못 채운 몫까지 포함한다. 이 값이 있어야 실제목표 컬럼의
      // 합이 100% 가 된다(종목 실제목표 합 + 현금).
      actual_weight_pct: positions.summary.actual_cash_pct,
      // 현금도 슬리브별로 나눠 보여준다 — 합이 목표비중(현금 전체)이다.
      slots: Object.fromEntries(
        Object.entries(positions.summary.slots).map(([key, slot]) => [key, { weight: slot.cash_pct }]),
      ),
      price: null,
      change_pct: null,
      is_cash: true,
      current_weight_pct:
        totalAsset && positions.account
          ? (positions.account.cash_balance / totalAsset) * 100
          : undefined,
      held_value: positions.account?.cash_balance ?? null,
      amount:
        totalAsset == null
          ? null
          : (positions.capital_krw * positions.summary.actual_cash_pct) / 100,
      shares: null,
    };
    // 목표 종목 행은 백엔드가 종목 단위로 합쳐 계산한 값에서 출발한다(표시용 가격만 실시간).
    const toRow = (holding: Holding): PositionRow => {
      const quote = quotes[holding.ticker];
      const price = quote ? quote.price : holding.price;
      // 수익률은 **화면에 보이는 현재가**로 다시 낸다. 백엔드 값은 판정 시점(전날 종가)
      // 기준이라, 가격만 실시간으로 바꾸면 한 행에서 현재가와 수익률의 기준이 갈린다
      // (장중 +7.77% 인 종목이 수익률 칸에서는 -6.19% 로 보였다).
      const avg = holding.average_buy_price;
      const returnPct =
        price != null && price > 0 && avg != null && avg > 0 ? (price / avg - 1) * 100 : holding.return_pct ?? null;
      return {
        ...holding,
        row_key: holding.ticker,
        price,
        // 시세를 못 받은 종목은 일간(%)을 비운다 — 지난 값이 오늘처럼 보이지 않게(공용 규칙).
        change_pct: quote ? quote.change_pct : quoteMissing.includes(holding.ticker) ? null : holding.change_pct,
        return_pct: returnPct,
        amount: holding.target_amount ?? null,
        shares: holding.target_quantity ?? null,
        unaffordable: holding.unaffordable ?? false,
        actual_weight_pct: holding.actual_weight_pct ?? null,
      };
    };

    // 슬리브별 그룹으로 나눈다 — 종목 순서는 슬리브 안에서 백엔드 순서(전략 선정 순위) 그대로.
    // 여러 슬리브에 걸친 종목은 **분리 표시**한다: 각 그룹에 그 슬리브 몫만큼 나눠 담아
    // 그룹 합계가 정확해진다(비중·금액은 몫 비율로 분할, 계좌 수량은 종목 단위라 그대로 둔다).
    const slotSummaries = positions.summary.slots;
    const groupedRows: PositionRow[] = [];
    const sums = { amount: 0, held: 0, actual: 0, current: 0 };
    // 가중 평균 — 평가 금액이 하나도 없으면(첫날 등) 목표 금액으로 가중하고, 둘 다 없으면 null.
    const weightedAvg = (
      rows: PositionRow[],
      value: (row: PositionRow) => number | null | undefined,
      weight: (row: PositionRow) => number,
    ): number | null => {
      const pairs = rows
        .map((row) => ({ v: value(row), w: weight(row) }))
        .filter((pair): pair is { v: number; w: number } => pair.v != null && pair.w > 0);
      const total = pairs.reduce((acc, pair) => acc + pair.w, 0);
      if (total <= 0) return null;
      return pairs.reduce((acc, pair) => acc + (pair.v * pair.w) / total, 0);
    };
    const valueWeight = (row: PositionRow) => row.held_value ?? row.amount ?? 0;
    const memberStrategyReturn = (row: PositionRow): number | null =>
      row.group_slot ? (row.slots?.[row.group_slot]?.return_pct ?? null) : null;
    const allMembers: PositionRow[] = [];
    for (const slot of Object.keys(slotSummaries)) {
      const members: PositionRow[] = [];
      for (const holding of positions.holdings) {
        if (holding.is_sell_all || holding.is_fixed_asset) continue;
        if (!(holding.sources ?? []).includes(slot)) continue;
        const base = toRow(holding);
        const slotWeight = holding.slots?.[slot]?.weight ?? 0;
        const factor =
          holding.weight_pct > 0
            ? slotWeight / holding.weight_pct
            : 1 / Math.max(holding.sources.length, 1);
        members.push({
          ...base,
          row_key: `${slot}:${holding.ticker}`,
          group_slot: slot,
          sources: [slot],
          slots: { [slot]: holding.slots?.[slot] ?? {} },
          weight_pct: slotWeight,
          split_factor: factor,
          amount: base.amount == null ? null : base.amount * factor,
          held_value: base.held_value == null ? null : base.held_value * factor,
          actual_weight_pct: base.actual_weight_pct == null ? null : base.actual_weight_pct * factor,
          current_weight_pct:
            base.current_weight_pct == null ? undefined : base.current_weight_pct * factor,
        });
      }
      const summary = slotSummaries[slot];
      const groupAmount = totalAsset == null ? null : (positions.capital_krw * summary.alloc_pct) / 100;
      const groupHeld = members.reduce((acc, row) => acc + (row.held_value ?? 0), 0);
      const groupActual = members.reduce((acc, row) => acc + (row.actual_weight_pct ?? 0), 0);
      const groupCurrent = members.reduce((acc, row) => acc + (row.current_weight_pct ?? 0), 0);
      sums.amount += groupAmount ?? 0;
      sums.held += groupHeld;
      sums.actual += groupActual;
      sums.current += groupCurrent;
      allMembers.push(...members);
      groupedRows.push(
        {
          ticker: `__group_${slot}__`,
          row_key: `__group_${slot}__`,
          name: slotLabel(slot),
          is_group: true,
          group_slot: slot,
          sources: [],
          slots: {},
          weight_pct: summary.alloc_pct,
          price: null,
          // 일간·수익률 = 평가 금액 가중 평균, 전략수익률 = 슬리브 몫 가중 평균.
          change_pct: weightedAvg(members, (row) => row.change_pct, valueWeight),
          return_pct: weightedAvg(members, (row) => row.return_pct, (row) => row.held_value ?? 0),
          strategy_return_pct: weightedAvg(members, memberStrategyReturn, (row) => row.weight_pct),
          amount: groupAmount,
          shares: null,
          held_value: groupHeld > 0 ? groupHeld : null,
          actual_weight_pct: groupActual > 0 ? groupActual : null,
          current_weight_pct: groupCurrent > 0 ? groupCurrent : undefined,
          group_note:
            `슬롯 ${summary.slots_used}/${summary.top_n} · 슬리브 현금 ${summary.cash_pct.toFixed(1)}%` +
            (totalAsset == null ? "" : ` ${formatAmount((positions.capital_krw * summary.cash_pct) / 100)}`),
        },
        ...members,
      );
    }

    // 사고팔기 그룹 — 마지막 슬리브 그룹 다음(기호도 마지막 슬리브 다음 알파벳). 슬리브 목표에 없는 사고팔기 보유를 모은다.
    const isTradeMember = (holding: Holding) =>
      Boolean(tradeUsage && holding.is_trade_strategy && (holding.sources ?? []).length === 0);
    const tradeRows: PositionRow[] = [];
    if (tradeUsage) {
      tradeRows.push(
        {
          ticker: "__trade_group__",
          row_key: "__trade_group__",
          name: tradeLabel,
          is_group: true,
          is_trade_group: true,
          trade_over_cash: tradeUsage.over,
          sources: [],
          slots: {},
          weight_pct: 0,
          price: null,
          change_pct: null,
          amount: null,
          shares: null,
          held_value: tradeUsage.held,
          current_weight_pct: tradeUsage.pct ?? undefined,
          actual_weight_pct: null,
          group_note: formatTradeCashDetail(tradeUsage, {
            cashAmountText:
              totalAsset == null || tradeUsage.actualCash == null
                ? undefined
                : formatAmount(tradeUsage.actualCash),
            prefixCashTarget: true,
          }),
        },
        // 종목 순서는 사고팔기 화면 순서(trade_tickers) 그대로.
        ...positions.holdings
          .filter(isTradeMember)
          .sort((a, b) => positions.trade_tickers.indexOf(a.ticker) - positions.trade_tickers.indexOf(b.ticker))
          .map(toRow),
      );
    }

    // 전량 매도·고정 자산·소속 슬리브 없는 행 — 어느 그룹에도 안 들어가 맨 아래에 둔다.
    const leftoverRows = positions.holdings
      .filter(
        (holding) =>
          !isTradeMember(holding) &&
          (holding.is_sell_all || holding.is_fixed_asset || (holding.sources ?? []).length === 0),
      )
      .map(toRow);

    // 전체 합계 — 계좌 총자산 기준. 수량 컬럼은 종목 단위 값이라 합계를 내지 않는다.
    const totalRow: PositionRow = {
      ticker: "__total__",
      row_key: "__total__",
      name: "합계",
      is_total: true,
      sources: [],
      slots: {},
      weight_pct: 100,
      price: null,
      // 합계 일간(%) — 현금(변동 0%)을 포함한 계좌 전체의 오늘 움직임.
      change_pct: weightedAvg(
        [...allMembers, { change_pct: 0, held_value: positions.account?.cash_balance ?? 0 } as PositionRow],
        (row) => row.change_pct,
        valueWeight,
      ),
      return_pct: weightedAvg(allMembers, (row) => row.return_pct, (row) => row.held_value ?? 0),
      // 전략수익률은 슬리브마다 기준(편입가)이 달라 전체 평균은 두지 않는다 — 그룹 행에만 표시.
      strategy_return_pct: null,
      amount: totalAsset,
      shares: null,
      held_value: totalAsset,
      actual_weight_pct: positions.summary.actual_stock_pct + positions.summary.actual_cash_pct,
      current_weight_pct: totalAsset != null ? 100 : undefined,
      group_note: `주식 ${positions.summary.stock_pct.toFixed(1)}% · 현금 ${positions.summary.cash_pct.toFixed(1)}%`,
    };

    return [totalRow, cashRow, ...groupedRows, ...tradeRows, ...leftoverRows];
    // eslint-disable-next-line react-hooks/exhaustive-deps -- slotLabel 은 sleeves 에서 파생된다
  }, [positions, quotes, quoteMissing, totalAsset, sleeves, formatAmount, tradeUsage, tradeLabel]);

  // ── 차트 탭 (공용 HoldingChart — 슬리브별 기준선은 백엔드가 내려준다) ──
  const [holdingsTab, setHoldingsTab] = useState<HoldingsTab>("list");
  const [charts, setCharts] = useState<HoldingChartData[] | null>(null);
  const [chartsLoading, setChartsLoading] = useState(false);
  const [chartsError, setChartsError] = useState<string | null>(null);
  // 차트 기간(개월) — 백엔드 config.HOLDING_CHART_MONTHS 가 단일 소스. 응답에서 받아 문구에 쓴다.
  const [chartMonths, setChartMonths] = useState<number | null>(null);
  // 차트 대상 — 현금·고정 자산·합계·그룹 행 제외. 전량 매도 대상은 아직 보유 중이라 포함한다.
  // 분리 표시로 같은 종목이 두 그룹에 있으면 차트는 한 번만 그린다.
  const chartRows = useMemo(() => {
    const seen = new Set<string>();
    return positionRows.filter((row) => {
      if (row.is_cash || row.is_fixed_asset || row.is_group || row.is_total) return false;
      if (seen.has(row.ticker)) return false;
      seen.add(row.ticker);
      return true;
    });
  }, [positionRows]);
  const chartKey = useMemo(
    () => `${accountId}|${chartRows.map((row) => row.ticker).join(",")}`,
    [accountId, chartRows],
  );
  useEffect(() => {
    setCharts(null);
    setChartsError(null);
  }, [chartKey]);
  // 차트 탭을 열 때만 받는다 — 보유 종목 수만큼 일봉을 실어 오므로 목록 탭에서는 낭비다.
  useEffect(() => {
    if (holdingsTab !== "chart" || !positions || charts || chartsLoading || chartsError) return;
    // 계좌를 막 바꾼 직후에는 `positions` 가 아직 이전 계좌 것이다 — 그 목록으로 차트를
    // 받으면 다른 계좌의 종목이 뜬다. 새 결과가 올 때까지 기다린다.
    if (positionsLoading || positions.account_id !== accountId) return;
    if (chartRows.length === 0) {
      setCharts([]);
      return;
    }
    setChartsLoading(true);
    void (async () => {
      try {
        const response = await fetch("/api/strategy-mix/charts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ account_id: accountId, tickers: chartRows.map((row) => row.ticker) }),
        });
        const payload = (await response.json()) as { charts?: HoldingChartData[]; months?: number; error?: string };
        if (!response.ok) throw new Error(payload.error ?? "차트를 불러오지 못했습니다.");
        setCharts(payload.charts ?? []);
        setChartMonths(payload.months ?? null);
      } catch (chartError) {
        const message = chartError instanceof Error ? chartError.message : "차트를 불러오지 못했습니다.";
        setChartsError(message);
      } finally {
        setChartsLoading(false);
      }
    })();
  }, [holdingsTab, positions, charts, chartsLoading, chartsError, chartRows, accountId, positionsLoading]);

  // 업종 컬럼 노출 — 값 유무가 아니라 슬리브 종목풀 성격으로 정한다(전 화면 공용 `poolHasIndustry`).
  // 개별주 풀 슬리브가 하나라도 있으면 보이고, ETF 풀만이면 숨긴다. ETF 행은 업종이 없어 빈 칸이다.
  const hasIndustryData = useMemo(
    () =>
      sleeves.some((sleeve) =>
        poolHasIndustry((meta?.pool_options ?? []).find((option) => option.ticker_type === sleeve.pool)),
      ),
    [sleeves, meta?.pool_options],
  );

  const positionColumns = useMemo<ColDef<PositionRow>[]>(() => {
    const columns: ColDef<PositionRow>[] = [
      // 상태 — 행이 속한 슬리브 하나의 상태만 보여주면 되므로(분리 표시) 컬럼 1개로 충분하다.
      // 예전에는 슬리브 수만큼 옆으로 늘어놔 빈 칸이 대부분이었다.
      {
        colId: "slot_status",
        headerName: "상태",
        pinned: "left",
        width: 132,
        sortable: false,
        cellStyle: { display: "flex", alignItems: "center", justifyContent: "center" },
        valueGetter: (p: { data?: PositionRow }) => {
          const slot = p.data?.group_slot;
          return slot ? (p.data?.slots?.[slot]?.plan ?? "") : "";
        },
        // 문구는 각 전략 화면과 **같은 함수**로 그린다 — 여기서 만들면 표현이 갈린다.
        // 포트폴리오만 진입·이탈 판정이 없어 저장 비중 문구를 그대로 보여준다.
        cellRenderer: (p: { data?: PositionRow }) => {
          const slot = p.data?.group_slot;
          if (!slot || p.data?.is_group) return null;
          const cell = p.data?.slots?.[slot];
          if (!cell?.plan) return null;
          if (sleeves.find((sleeve) => sleeve.key === slot)?.strategy === "portfolio") {
            return <span style={{ color: "var(--text-muted)" }}>{cell.status}</span>;
          }
          return renderSlotStatus(
            {
              plan: cell.plan,
              days: cell.days ?? null,
              is_new: Boolean(cell.is_new),
              exit_reason: cell.exit_reason ?? null,
              entry_date: cell.entry_date ?? null,
              fill_date: cell.fill_date ?? null,
            },
            { fillDay: positions?.next_trading_day },
          );
        },
      },
      // 티커·종목명 — 공용 컬럼(col-id 표준 → 보유 강조는 이 두 칸만 녹색).
      // 현금·고정 자산 행만 화면 고유 표기다(종목이 아니라 링크·배지를 걸지 않는다).
      tickerColumn<PositionRow>({
        cellRenderer: (p) => {
          if (p.data?.is_cash || p.data?.is_group || p.data?.is_total) return <span>-</span>;
          if (p.data?.is_fixed_asset) return <span>{FIXED_ASSET_TICKER}</span>;
          return <TickerDetailLink ticker={p.value} />;
        },
      }),
      stockNameColumn<PositionRow>({
        // 굵기는 주지 않는다 — 다른 화면의 종목명과 같은 무게로 보여야 표가 한 벌로 읽힌다.
        // (합계·그룹 행만 굵게 — 종목이 아니라 구분선이다.)
        cellStyle: (p): CellStyle | null => {
          if (p.data?.trade_over_cash) return { fontWeight: 700, color: "var(--up-color, #d64545)" };
          if (p.data?.is_group || p.data?.is_total) return { fontWeight: 700 };
          if (p.data?.is_cash) return { color: "var(--text-muted)" };
          return null;
        },
        cellRenderer: (p) =>
          p.data?.is_fixed_asset ? (
            <span>{FIXED_ASSET_NAME}</span>
          ) : p.data?.is_cash || p.data?.is_group || p.data?.is_total ? (
            <span>{p.value ?? "-"}</span>
          ) : (
            renderStockNameCell(p.value, {
              ticker: p.data?.ticker,
              isHeld: Number(p.data?.held_quantity ?? 0) > 0,
              isNew: Boolean(p.data?.new_listing),
              newMonths: p.data?.listing_months ?? null,
            })
          ),
      }),
      // 종목 메모 — 순위·모멘텀·자산 관리 화면과 같은 값(종목에 붙는다).
      // 현금·합계·그룹 행은 종목이 아니라 편집 대상이 아니다.
      stockMemoColumn<PositionRow>({
        field: "memo",
        editable: (row) => !row?.is_cash && !row?.is_fixed_asset && !row?.is_group && !row?.is_total,
        onSave: (row, memo) => void saveMemo(row.ticker, memo),
      }),
      // 업종 — 전략 화면과 같은 공용 컬럼. ETF 풀만 담은 계좌는 통째로 숨긴다.
      industryColumn<PositionRow>({ hide: !hasIndustryData }),
      // (예전 「전략」 컬럼은 제거 — 슬리브 그룹 행이 소속을 보여준다. 여러 슬리브에 걸친
      //  종목은 각 그룹에 분리 표시된다.)
      // 아래 순서·명칭은 /assets 계좌 보유 표와 맞춘다
      // (일간→현재가→비중→목표비중→목표수량→수량→수익률→평가 금액).
      {
        field: "change_pct",
        headerName: "일간(%)",
        width: 92,
        type: "numericColumn",
        valueFormatter: (p) => formatSignedPct(p.value as number),
        cellStyle: (p) => ({
          color: signColor(p.value as number),
          fontWeight: 600,
        }),
      },
      {
        field: "price",
        headerName: "현재가",
        width: 104,
        type: "numericColumn",
        valueFormatter: (p) => formatPrice(p.value as number),
      },
      // 비중 = 계좌 평가액 기준 현재 비중. 목표와의 차이가 곧 조정할 양이다.
      {
        field: "current_weight_pct",
        headerName: "비중",
        width: 88,
        type: "numericColumn",
        valueFormatter: (p) =>
          p.value == null ? "-" : `${(p.value as number).toFixed(2)}%`,
        cellStyle: (p): CellStyle | null => {
          if (p.data?.trade_over_cash) return { color: "var(--up-color, #d64545)", fontWeight: 700 };
          // 사고팔기 그룹은 목표가 없다(현금 몫 안의 사용량) — 목표 대비 흐림 표시를 하지 않는다.
          if (p.data?.is_trade_group) return null;
          const current = p.value as number | null;
          const target = p.data?.weight_pct;
          if (current == null || target == null) return null;
          // 목표에서 1%p 넘게 벌어진 행만 눌러 표시한다 — 반올림 오차로 전부 색이 붙는 걸 막는다.
          return Math.abs(current - target) > 1
            ? { color: "var(--text-muted)" }
            : null;
        },
      },
      // 슬리브별 몫 — 슬롯 값의 합이 목표비중이다. 그 슬리브에 없는 종목은 '-'.
      // 실제 보유 성과 — 계좌 총자산을 알 때만 값이 있다. 비중 바로 뒤에 둔다.
      ...(totalAsset != null
        ? ([
          {
            field: "return_pct",
            headerName: "수익률",
            headerTooltip: "계좌 매입 평단 대비 실제 수익률. 아직 사지 않은 종목은 평단이 없어 비어 있다.",
            width: 88,
            type: "numericColumn",
            valueFormatter: (p) => (p.value == null ? "-" : formatSignedPct(p.value as number, 2)),
            cellStyle: (p) => ({ color: signColor(p.value as number), fontWeight: 600 }),
          },
          {
            field: "held_value",
            headerName: "평가 금액",
            width: 120,
            type: "numericColumn",
            valueFormatter: (p) => formatAmount(p.value as number),
          },
        ] as ColDef<PositionRow>[])
        : []),
      {
        field: "actual_weight_pct",
        headerName: "목표비중",
        headerTooltip: "목표 주수 × 기준 가격(KRW) ÷ 계좌 평가액. 목표 주수가 단주로 떨어져 현재 계좌 비중과 다릅니다.",
        width: 88,
        type: "numericColumn",
        valueFormatter: (p) =>
          p.value == null ? "-" : `${(p.value as number).toFixed(2)}%`,
        cellStyle: { fontWeight: 600 },
      },
    ];
    // 계좌 총자산을 알 때만 매매 지시 컬럼을 붙인다 — 목표와 실제 보유의 차이가 주문 수량이다.
    if (totalAsset != null) {
      columns.push(
        {
          field: "amount",
          headerName: "목표 금액",
          headerTooltip: "목표 주수 × 1주 값 — 실제로 주문할 금액이다.",
          width: 120,
          type: "numericColumn",
          valueFormatter: (p) => formatAmount(p.value as number),
        },
        {
          field: "held_quantity",
          headerName: "수량",
          width: 80,
          type: "numericColumn",
          valueFormatter: (p) =>
            p.value == null ? "-" : (p.value as number).toLocaleString("ko-KR"),
        },
        {
          field: "shares",
          headerName: "목표수량",
          headerTooltip:
            "고정 운용 예산에서 비싼 종목부터 최소 1주를 확보하고, 남은 금액으로 추가 주수를 배정합니다. 예산이 부족해 1주도 못 사면 「1주 못 삼」. 장중 이탈이 예상되는 종목은 이탈 후 남을 목표를 (예상)으로 보여줍니다.",
          width: 88,
          type: "numericColumn",
          valueFormatter: (p) => {
            // 1주도 못 사는 종목 — 수량 대신 경고를 쓴다. 계좌가 작아 도달할 수 없는 목표라,
            // 0 으로만 두면 "안 사도 되는 종목" 으로 읽힌다.
            if (p.data?.unaffordable) return "1주 못 삼";
            // 예상 이벤트(장중 이탈)가 있는 행만 예상 목표로 겹쳐 쓴다.
            // 가격 변동으로 목표와 조금 어긋나는 것은 예상이 아니라 그대로 둔다.
            const forecast = p.data?.forecast_target_quantity;
            if (p.data?.is_exit_forecast && forecast != null) {
              return `${forecast.toLocaleString("ko-KR")} (예상)`;
            }
            return p.value == null ? "-" : (p.value as number).toLocaleString("ko-KR");
          },
          cellStyle: (p): CellStyle | null => {
            if (p.data?.unaffordable) {
              return { color: "var(--up-color, #d64545)", fontWeight: 700 };
            }
            return p.data?.is_exit_forecast && p.data?.forecast_target_quantity != null
              ? { color: "var(--down-color, #2f6fd0)", fontWeight: 600, opacity: 0.65 }
              : null;
          },
        },
        {
          field: "trade_quantity",
          headerName: "매매수량",
          headerTooltip: "목표수량 − 수량. +는 매수, −는 매도",
          width: 84,
          type: "numericColumn",
          valueFormatter: (p) => {
            const forecast = p.data?.forecast_trade_quantity;
            if (p.data?.is_exit_forecast && forecast != null) {
              return `${forecast.toLocaleString("ko-KR")} (예상)`;
            }
            const value = p.value as number | null;
            if (value == null) return "-";
            if (value === 0) return "0";
            return `${value > 0 ? "+" : ""}${value.toLocaleString("ko-KR")}`;
          },
          // 매수(+)·매도(−) 색은 사이트 공용 기준을 따른다 — 한국 관례로 매수 빨강·매도 파랑.
          // 장중 이탈 예상은 확정이 아니므로 흐리게 구분한다.
          cellStyle: (p) => {
            if (p.data?.is_exit_forecast && p.data?.forecast_trade_quantity != null) {
              return { color: "var(--down-color, #2f6fd0)", fontWeight: 600, opacity: 0.65 };
            }
            return { color: signColor(p.value as number), fontWeight: 700, opacity: 1 };
          },
        },
        {
          colId: "slot_weight",
          headerName: "몫(%)",
          headerTooltip: "이 슬리브 안에서 이 종목이 차지하는 몫 — 그룹 행은 슬리브의 저장된 배정 비율.",
          width: 84,
          type: "numericColumn",
          valueGetter: (p) => (p.data?.is_cash ? null : p.data?.weight_pct ?? null),
          valueFormatter: (p) =>
            p.value == null || (p.value as number) === 0 ? "-" : `${(p.value as number).toFixed(2)}%`,
          cellStyle: { color: "var(--text-muted)" },
        },
        {
          colId: "held_for",
          headerName: "보유일",
          width: 96,
          headerTooltip: `${slotKeys.map(slotLabel).join(" · ")} 슬리브의 보유 기간 (진입 예정은 -)`,
          cellStyle: { color: "var(--text-muted)", textAlign: "center" },
          valueGetter: (p) => {
            if (!p.data) return "";
            const bits = slotKeys
              .map((slot) => p.data?.slots?.[slot]?.held_label)
              .filter((label): label is string => Boolean(label));
            return bits.join(" · ") || "-";
          },
        },
        {
          colId: "strategy_return",
          headerName: "전략수익률",
          width: 88,
          type: "numericColumn",
          headerTooltip:
            "전략 이론값(계좌 실손익 아님) — 각 전략이 잡은 편입가 대비. 여러 슬리브에 걸치면 몫 가중 평균.",
          valueGetter: (p) => {
            if (!p.data) return null;
            // 그룹·합계 행 — 행 구성 단계에서 몫 가중 평균으로 계산해 둔 값.
            if (p.data.is_group || p.data.is_total) return p.data.strategy_return_pct ?? null;
            const slots = slotKeys.map((slot) => p.data?.slots?.[slot]).filter(Boolean);
            const parts = slots
              .filter((slot) => slot?.return_pct != null && (slot?.weight ?? 0) > 0)
              .map((slot) => ({ w: slot?.weight ?? 0, r: slot?.return_pct ?? 0 }));
            if (!parts.length) {
              // 몫이 0(매도 예정 등)이어도 수익률 자체는 보여준다.
              return slots.find((slot) => slot?.return_pct != null)?.return_pct ?? null;
            }
            const total = parts.reduce((a, x) => a + x.w, 0);
            return parts.reduce((a, x) => a + (x.r * x.w) / total, 0);
          },
          valueFormatter: (p) => (p.value == null ? "-" : formatSignedPct(p.value as number, 2)),
          cellStyle: (p) => ({ color: signColor(p.value as number), fontWeight: 600 }),
          tooltipValueGetter: (p) => {
            if (!p.data) return "";
            const bits = slotKeys
              .map((slot) => {
                const value = p.data?.slots?.[slot]?.return_pct;
                return value == null ? null : `${slotLabel(slot)} ${formatSignedPct(value, 2)}`;
              })
              .filter((text): text is string => Boolean(text));
            return bits.join(" · ");
          },
        },
      );
    }
    columns.push({
      colId: "status",
      headerName: "상태",
      width: 260,
      minWidth: 260,
      valueGetter: (p) => {
        if (!p.data) return "";
        if (p.data.is_total || p.data.is_group) return p.data.group_note ?? "";
        if (p.data.is_cash) return "미배분 현금";
        if (p.data.is_fixed_asset) return "고정 자산 (합성이 매매하지 않음)";
        if (p.data.is_trade_strategy) return "사고팔기 종목 (합성이 매매하지 않음)";
        if (p.data.is_sell_all) return "전량 매도 (목표에 없음)";
        const parts = slotKeys
          .map((slot) => {
            const cell = p.data?.slots?.[slot];
            if (!cell) return null;
            const status = cell.plan === "buy" || cell.plan === "sell"
              ? formatSlotTradeStatus({ plan: cell.plan, fill_date: cell.fill_date }, positions?.next_trading_day, true)
              : cell.status;
            return status ? `${slotLabel(slot)} · ${status}` : null;
          })
          .filter((text): text is string => Boolean(text));
        if (p.data.is_exit_forecast) parts.push("매도 예정(예상)");
        return parts.join(" · ");
      },
      cellStyle: (p) => {
        if (p.data?.trade_over_cash) return { color: "var(--up-color, #d64545)", fontWeight: 700 };
        const text = String(p.value ?? "");
        if (text.includes("매도"))
          return { color: "var(--down-color, #2f6fd0)", fontWeight: 600 };
        if (text.includes("진입") || text.includes("매수 예정"))
          return { color: "var(--up-color, #d64545)", fontWeight: 600 };
        return null;
      },
    });
    return columns;
    // eslint-disable-next-line react-hooks/exhaustive-deps -- slotLabel 은 sleeves 에서 파생된다
  }, [totalAsset, slotKeys, sleeves, saveMemo, hasIndustryData, formatAmount, formatPrice, positions?.next_trading_day]);

  // 요약 바에 쓰는 계좌 표기 — 셀렉터와 같은 형식.
  const accountLabel = useMemo(() => {
    const id = positions?.account?.account_id ?? "";
    if (!id) return "";
    const found = accountOptions.find((option) => option.account_id === id);
    return found ? formatAccountLabel(found) : id;
  }, [positions?.account?.account_id, accountOptions]);

  const actions = positions?.actions ?? null;

  // 헤더 설정 — 합성 배분(%) 3칸과 슬랙 알람을 한 버튼으로 저장한다(계좌 설정에 보관).
  const [harvestPct, setHarvestPct] = useState("");
  const [refillPct, setRefillPct] = useState("");
  const [harvestMode, setHarvestMode] = useState<AdjustmentMode>("");
  const [refillMode, setRefillMode] = useState<AdjustmentMode>("");
  const [slackEnabled, setSlackEnabled] = useState(false);
  // 슬리브 초안 — 저장된 배열 그대로 편집한다. 순서가 곧 슬롯(A·B·C)이라 인덱스로 고친다.
  const [draftSleeves, setDraftSleeves] = useState<MixSleeve[]>([]);
  const [cashPct, setCashPct] = useState("0");
  const [settingsSaving, setSettingsSaving] = useState(false);
  // 사고팔기 줄 이름 초안 — 슬리브 이름처럼 헤더 저장으로 함께 저장한다.
  const [draftTradeName, setDraftTradeName] = useState("");
  const [slackTesting, setSlackTesting] = useState(false);
  // 슬롯 개수 제한 — 백엔드 상수가 단일 소스(응답으로 받는다).
  const minSleeves = meta?.min_sleeves ?? 1;
  const maxSleeves = meta?.max_sleeves ?? SLOT_KEY_ORDER.length;
  useEffect(() => {
    setSlackEnabled(Boolean(selectedAccount?.mix_slack_enabled));
    const harvest = selectedAccount?.mix_harvest_pct;
    const refill = selectedAccount?.mix_refill_pct;
    setHarvestPct(typeof harvest === "number" && harvest > 0 ? String(harvest) : "");
    setRefillPct(typeof refill === "number" && refill > 0 && refill < 100 ? String(refill) : "");
    setHarvestMode(savedAdjustmentMode(harvest, "off"));
    setRefillMode(savedAdjustmentMode(selectedAccount?.mix_refill_pct, 100));
    setDraftSleeves(sleeves.map((row) => ({ ...row })));
    setDraftTradeName(selectedAccount?.mix_trade_name ?? "");
    setCashPct(selectedAccount ? String(selectedAccount.mix_cash_pct) : "0");
  }, [selectedAccount, sleeves]);

  /** 슬리브 한 칸 수정 — 배열을 통째로 다시 만든다(초안이라 참조 공유를 피한다). */
  const updateSleeve = (index: number, patch: Partial<MixSleeve>) =>
    setDraftSleeves((current) => current.map((row, i) => (i === index ? { ...row, ...patch } : row)));

  /** 슬롯 키는 **순서**가 정한다 — 중간을 지워도 남은 것이 a·b·c 로 다시 매겨진다.
   *  서버도 같은 규칙으로 붙이므로(mix_sleeves_of) 화면과 저장이 어긋나지 않는다. */
  const rekey = (rows: MixSleeve[]): MixSleeve[] =>
    rows.map((row, index) => ({ ...row, key: SLOT_KEY_ORDER[index] ?? row.key }));

  const addSleeve = () =>
    setDraftSleeves((current) =>
      current.length >= maxSleeves
        ? current
        : rekey([
            ...current,
            { key: "", strategy: "", pool: "", name: "", label: "", weight_pct: 0, pool_label: null },
          ]),
    );

  const removeSleeve = (index: number) =>
    setDraftSleeves((current) => (current.length <= minSleeves ? current : rekey(current.filter((_, i) => i !== index))));

  const strategyLabelOf = (value: string) =>
    meta?.strategy_options.find((option) => option.value === value)?.label ?? value;

  /** 슬리브 오른쪽의 읽기 전용 설정 — 그 전략 화면에 저장된 값을 그대로 보여준다. */
  const settingsOf = (strategy: string, pool: string, slotKey: string) => {
    // 행은 `display: contents` 라 칸 수가 맞아야 한다 — 아직 안 고른 슬리브도 빈 칸을 채운다.
    // null 을 돌려주면 그 칸이 비어 다음 행이 통째로 밀린다.
    if (!strategy || !pool) return <span className="mixSleeveSettings" />;
    const summaries = meta?.settings_summaries ?? {};
    // 전략 전체를 못 읽은 경우는 `전략:*` 로 들어온다.
    const items = summaries[`${strategy}:${pool}`] ?? summaries[`${strategy}:*`];
    if (!items?.length) {
      return <span className="mixSleeveSettings mixSleeveSettingsError">저장된 설정 없음</span>;
    }
    const failed = items.some((item) => item.label.includes("오류"));
    const held = sleeveHeldByKey[slotKey];
    const diffText =
      !held || Math.abs(held.diffPct) < 0.05
        ? ""
        : held.diffPct > 0
          ? ` (+${held.diffPct.toFixed(1)}%p 초과)`
          : ` (${held.diffPct.toFixed(1)}%p 미달)`;
    return (
      <span className={`mixSleeveSettings${failed ? " mixSleeveSettingsError" : ""}`}>
        {items.map((item) => (
          <span key={item.label} className="mixSleeveSettingItem">
            {item.label} <b>{item.value}</b>
          </span>
        ))}
        {held ? (
          <span className="mixSleeveSettingItem">
            현재 <b>{held.currentPct.toFixed(1)}%</b>
            {diffText}
          </span>
        ) : null}
      </span>
    );
  };

  // 합계 — 100 이 아니면 저장을 막는다. 모자란 만큼을 현금으로 채우면 사용자가 의도한
  // 배분이 조용히 바뀌므로 보정하지 않고 그대로 알린다.
  const weightSum = useMemo(() => {
    const parts = [...draftSleeves.map((row) => row.weight_pct), Number(cashPct)];
    return parts.some((value) => !Number.isFinite(value))
      ? null
      : Math.round(parts.reduce((a, b) => a + b, 0) * 100) / 100;
  }, [draftSleeves, cashPct]);
  const weightOk = weightSum !== null && Math.abs(weightSum - 100) <= 0.01;
  const fixedAssetPct = positions?.account?.fixed_asset_pct;
  const allocationCapital = positions && fixedAssetPct != null
    ? positions.capital_krw * (1 - fixedAssetPct / 100)
    : null;
  const formatAllocation = (pct: number | null) =>
    allocationCapital == null || pct == null || !Number.isFinite(pct)
      ? "-"
      : formatCurrencyPrice((allocationCapital * pct) / 100, "KRW");
  const harvestValue = harvestMode === "immediate" ? 0 : harvestMode === "threshold" ? Number(harvestPct) : harvestMode === "off" ? "off" : null;
  const refillValue = refillMode === "immediate" ? 0 : refillMode === "threshold" ? Number(refillPct) : refillMode === "off" ? 100 : null;
  const settingsDirty = Boolean(
    selectedAccount &&
      // 저장 이력이 없으면(초안 표시 중) 고르는 순간부터 '변경됨' 이다.
      (!selectedAccount.sleeves?.length ||
        slackEnabled !== Boolean(selectedAccount.mix_slack_enabled) ||
        Number(cashPct) !== selectedAccount.mix_cash_pct ||
        harvestValue !== selectedAccount.mix_harvest_pct ||
        refillValue !== selectedAccount.mix_refill_pct ||
        harvestMode !== savedAdjustmentMode(selectedAccount.mix_harvest_pct, "off") ||
        refillMode !== savedAdjustmentMode(selectedAccount.mix_refill_pct, 100) ||
        draftTradeName.trim() !== selectedAccount.mix_trade_name ||
        draftSleeves.length !== sleeves.length ||
        draftSleeves.some((row, index) => {
          const saved = sleeves[index];
          return (
            !saved ||
            row.strategy !== saved.strategy ||
            row.pool !== saved.pool ||
            row.name !== saved.name ||
            row.weight_pct !== saved.weight_pct
          );
        })),
  );


  const saveHeaderSettings = async () => {
    if (!selectedAccount || !weightOk) return;
    if (harvestValue === null || refillValue === null) {
      toast.error("초과 비중 매도와 보유 종목 추가 매수 방식을 선택하세요.");
      return;
    }
    if (
      (harvestMode === "threshold" && (!Number.isFinite(Number(harvestPct)) || Number(harvestPct) <= 0)) ||
      (refillMode === "threshold" && (!Number.isFinite(refillValue) || refillValue <= 0 || refillValue >= 100))
    ) {
      toast.error("초과율은 0%보다 크게, 부족률은 0% 초과 100% 미만으로 입력하세요.");
      return;
    }
    try {
      setSettingsSaving(true);
      const resp = await fetch("/api/account-settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          account_id: selectedAccount.account_id,
          values: {
            mix_slack_enabled: slackEnabled,
            mix_harvest_pct: harvestValue,
            mix_refill_pct: refillValue,
            // 순서가 곧 슬롯이라 키는 보내지 않는다 — 서버가 순서대로 다시 붙인다.
            mix_sleeves: draftSleeves.map((row) => ({
              strategy: row.strategy,
              pool: row.pool,
              name: row.name.trim() || null,
              weight_pct: row.weight_pct,
            })),
            mix_cash_pct: Number(cashPct),
            mix_trade_name: draftTradeName.trim() || null,
          },
        }),
      });
      const data = (await resp.json()) as { error?: string; detail?: string };
      if (!resp.ok || data.error) throw new Error(data.error ?? data.detail ?? "저장에 실패했습니다.");
      // 저장된 값을 목록에 바로 반영한다 — 다시 받아오지 않아도 입력칸·변경 표시가 맞아진다.
      setAccountOptions((previous) =>
        previous.map((option) =>
          option.account_id === selectedAccount.account_id
            ? {
                ...option,
                mix_slack_enabled: slackEnabled,
                mix_harvest_pct: harvestValue,
                mix_refill_pct: refillValue,
                // 라벨도 즉시 반영 — 이름을 지우면 전략 이름으로 돌아간다.
                sleeves: draftSleeves.map((row) => ({
                  ...row,
                  name: row.name.trim(),
                  label: row.name.trim() || strategyLabelOf(row.strategy),
                })),
                mix_ready: draftSleeves.every((row) => row.strategy && row.pool),
                mix_cash_pct: Number(cashPct),
                mix_trade_name: draftTradeName.trim(),
              }
            : option,
        ),
      );
      toast.success("합성 설정 저장 완료");
      // 배분이 바뀌면 목표 비중·오늘의 액션이 달라진다 — 운용 현황을 다시 계산한다.
      setPositionsReloadKey((k) => k + 1);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "합성 설정 저장에 실패했습니다.");
    } finally {
      setSettingsSaving(false);
    }
  };

  const sendSlackTest = async () => {
    if (!selectedAccount) return;
    try {
      setSlackTesting(true);
      const resp = await fetch("/api/strategy-mix/slack-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ account_id: selectedAccount.account_id }),
      });
      const data = (await resp.json()) as { sent?: boolean; items?: number; error?: string };
      if (!resp.ok || data.error || !data.sent) throw new Error(data.error ?? "발송에 실패했습니다.");
      toast.success(`슬랙 발송 완료 (지시 ${data.items ?? 0}건)`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "슬랙 테스트 발송에 실패했습니다.");
    } finally {
      setSlackTesting(false);
    }
  };

  // 오늘의 액션 — 조립은 서버(`_build_action_groups`)가 한다. 슬랙 알람과 같은 결과를
  // 쓰기 위한 단일 소스라, 화면은 받은 그대로 그리기만 한다.
  const actionGroups = actions?.groups ?? [];
  // 오늘의 액션 = 실행일이 그 시장의 현지 오늘(개장 전 시가 체결·장중 지금 주문),
  // 내일의 액션 = 다음 거래일(연휴면 실제로는 며칠 뒤 — 세부 날짜는 그룹 제목에).
  const todayActionGroups = actionGroups.filter((group) => group.section === "today");

  async function sendSelectedAction() {
    if (!selectedAction || sendingAction || selectedAction.accountId !== accountId) return;
    setSendingAction(true);
    setSendActionError(null);
    try {
      const { item, accountId: targetAccount } = selectedAction;
      const response = await fetch("/api/strategy-mix/order-signal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ account_id: targetAccount, action_key: item.key, side: item.side, quantity: item.quantity }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error ?? "합성 주문을 내지 못했습니다.");
      setPositions((current) => current?.account_id === targetAccount
        ? { ...current, order_signals: { ...current.order_signals, [item.key]: result.signal } }
        : current);
      const directionWord = item.side === "sell" ? "매도" : "매수";
      toast.success(
        result.already_sent
          ? "이미 주문이 진행된 신호입니다."
          : `${directionWord} 주문을 냈습니다. 결과는 Slack 스레드에서도 확인할 수 있습니다.`,
      );
      setSelectedAction(null);
      setPositionsReloadKey((key) => key + 1);
    } catch (error) {
      setSendActionError(error instanceof Error ? error.message : "합성 주문을 내지 못했습니다.");
      setPositionsReloadKey((key) => key + 1);
    } finally {
      setSendingAction(false);
    }
  }

  const laterActionGroups = actionGroups.filter((group) => group.section !== "today");
  // 오늘·내일 액션 공통 — 슬랙 발송 상태·발송·회수(내일의 액션도 미리 발송할 수 있다).
  const canSendAction = positions?.account_id === accountId && positions.can_order;
  const actionSignalProps = {
    signals: positions?.order_signals,
    onManageSignal: canSendAction && positions
      ? (item: ActionItem, withdrawKey: string | null) => {
          const params = new URLSearchParams({
            account_id: accountId,
            ticker: item.ticker,
            action_key: item.key,
          });
          setManagingSignal({
            accountId,
            accountLabel,
            currency: positions.currency,
            title: item.title,
            text: item.text,
            sideLabel: item.side === "sell" ? "매도" : "매수",
            sideColor: item.side === "sell" ? "var(--down-color, #2f6fd0)" : "var(--up-color, #d64545)",
            withdrawKey,
            statusUrl: `/api/strategy-mix/signal-action?${params.toString()}`,
            actionUrl: "/api/strategy-mix/signal-action",
            withdrawUrl: "/api/strategy-mix/withdraw-signal",
            actionPayload: { account_id: accountId, ticker: item.ticker, action_key: item.key },
            withdrawPayload: { account_id: accountId, ticker: item.ticker },
          });
        }
      : undefined,
    onSelect: canSendAction ? (item: ActionItem) => {
      setSendActionError(null);
      setSelectedAction({ item, accountId, accountLabel });
    } : undefined,
  };

  return (
    <PageFrame title="합성 전략" fullWidth>
      <div className="appPageStack">
        <RealtimeMissingNotice tickers={quoteMissing} />
        <section className="appSection">
          <div className="card appCard">
            <div className="card-body appCardBodyTight">
              {/* 메인 헤더 — 셀렉터·모드 전환 같은 주 제어. */}
              <div className="appMainHeader">
                <div className="appMainHeaderLeft">
                  {/* 계좌를 고르고, 그 계좌의 슬리브별 종목풀을 옆에 보여준다.
                      연결은 계좌 설정에서 만든다 — 여기서는 고르기만 한다. */}
                  <label className="appLabeledField" style={{ marginBottom: 0 }}>
                    <span className="appLabeledFieldLabel">계좌</span>
                    <select
                      className="form-select form-select-sm"
                      style={{ width: "auto" }}
                      value={accountId}
                      disabled={positionsLoading || accountOptions.length === 0}
                      onChange={(event) => {
                        const next = event.target.value;
                        setAccountId(next);
                        writeRememberedMomentumEtfAccountId(next);
                        setPositions(null);
                      }}
                    >
                      {accountOptions.map((option) => (
                        <option key={option.account_id} value={option.account_id}>
                          {formatAccountLabel(option)}
                        </option>
                      ))}
                    </select>
                  </label>
                  {selectedAccount ? (
                    <>

                      {/* 기준금액은 입력하지 않는다 — 계좌 평가액에서 자동으로 정해진다. */}
                      <label className="appLabeledField" style={{ marginBottom: 0 }}>
                        <span className="appLabeledFieldLabel">계좌 평가액 (자동)</span>
                        <span
                          style={{ ...hintStyle, display: "inline-block", minWidth: 120 }}
                          title="현금 포함 계좌 평가액이 운용 기준금액이다. IS 고정 자산을 뺀 나머지를 슬리브 비중대로 배정한다."
                        >
                          {/* 계좌 통화와 무관하게 원화로 보인다(capital_krw 는 원화 금액). */}
                          {positions ? formatCurrencyPrice(positions.capital_krw, "KRW") : "-"}
                        </span>
                      </label>
                      {[
                        { label: "초과 비중 매도", mode: harvestMode, setMode: setHarvestMode, value: harvestPct, setValue: setHarvestPct, threshold: "초과율", max: undefined },
                        { label: "보유 종목 추가 매수", mode: refillMode, setMode: setRefillMode, value: refillPct, setValue: setRefillPct, threshold: "부족률", max: 100 },
                      ].map((field) => (
                        <div key={field.label} className="appLabeledField" role="group" aria-label={field.label}>
                          <span className="appLabeledFieldLabel">{field.label}</span>
                          <div className="d-flex align-items-center gap-2">
                            <select
                              className="form-select form-select-sm"
                              aria-label={field.label}
                              value={field.mode}
                              onChange={(event) => field.setMode(event.target.value as AdjustmentMode)}
                              disabled={settingsSaving}
                            >
                              <option value="" disabled>선택</option>
                              <option value="immediate">즉시 조정</option>
                              <option value="threshold">{field.threshold} 지정</option>
                              <option value="off">끄기</option>
                            </select>
                            {field.mode === "threshold" && (
                              <>
                                <input
                                  className="form-control form-control-sm"
                                  aria-label={`${field.threshold} (%)`}
                                  type="number" min="0" max={field.max} step="any"
                                  style={{ width: "5rem" }}
                                  value={field.value} onChange={(event) => field.setValue(event.target.value)}
                                  disabled={settingsSaving}
                                />
                                <span style={hintStyle} aria-hidden="true">%</span>
                              </>
                            )}
                          </div>
                        </div>
                      ))}
                      {/* 배분(%)은 전부 아래 슬리브 표에 있다 — 현금도 같은 줄 형태로 둔다. */}
                      <SlackAlarmField
                        checked={slackEnabled}
                        onChange={setSlackEnabled}
                        disabled={settingsSaving}
                        title="오늘의 액션에 새 지시나 수량 증가가 생기면 슬랙으로 보낸다 (장중 10분 간격 감시). 저장 버튼을 눌러야 반영된다."
                        testing={slackTesting}
                        onTest={() => void sendSlackTest()}
                      />
                    </>
                  ) : null}
                </div>
                {/* 저장은 세 전략 화면 모두 메인 헤더 오른쪽 끝에 둔다. */}
                {selectedAccount ? (
                  <div className="appMainHeaderRight">
                    <button
                      type="button"
                      className="btn btn-sm btn-outline-dark"
                      disabled={settingsSaving || draftSleeves.length >= maxSleeves}
                      title={
                        draftSleeves.length >= maxSleeves
                          ? `슬리브는 최대 ${maxSleeves}개입니다.`
                          : `슬리브를 추가합니다 (최대 ${maxSleeves}개). 배분 합이 100%가 되게 다시 나눠주세요.`
                      }
                      onClick={addSleeve}
                    >
                      + 슬리브
                    </button>
                    <UnsavedChangesBadge show={settingsDirty} />
                    <button
                      type="button"
                      className="btn btn-success btn-sm px-3 fw-bold d-flex align-items-center gap-1"
                      disabled={settingsSaving || !weightOk || !settingsDirty}
                      onClick={() => void saveHeaderSettings()}
                      title={weightOk ? "배분·슬랙 알람을 함께 저장한다." : "배분 합계가 100%가 아니면 저장할 수 없다."}
                    >
                      <IconCheck size={16} />
                      <span>{settingsSaving ? "저장 중…" : "저장"}</span>
                    </button>
                  </div>
                ) : null}
              </div>
              {/* 슬리브 — 슬롯 하나가 한 줄. 전략·종목풀·이름·배분이 한 줄에 모여야
                  "이 조합에 몇 %" 가 한눈에 읽힌다(헤더에 늘어놓으면 짝이 안 보인다). */}
              {selectedAccount ? (
                <div className="mixSleeveRows">
                  {/* 현금 — 슬리브가 아니라 '비워 두는 몫' 이지만, 배분을 한눈에 맞추려면
                      같은 열에 있어야 한다. 앞쪽 세 칸(전략·종목풀·이름)은 비운다. */}
                  <div className="mixSleeveRow">
                    <span className="mixSleeveMark">현금</span>
                    <span />
                    <span />
                    <span />
                    <span className="mixSleeveWeight">
                      <input
                        className="form-control form-control-sm"
                        style={{ width: 72, textAlign: "right" }}
                        type="number"
                        min={0}
                        max={100}
                        step={0.1}
                        value={cashPct}
                        disabled={settingsSaving}
                        title="어느 슬리브에도 주지 않고 늘 비워 두는 몫(%). 빈 슬롯에서 생기는 현금은 여기에 더해진다."
                        onChange={(event) => setCashPct(event.target.value)}
                      />
                      <span style={hintStyle}>%</span>
                    </span>
                    <span className="mixSleeveAmount" title="현금 배정액 (원화)">
                      {formatAllocation(cashPct === "" ? null : Number(cashPct))}
                    </span>
                    <span />
                    <span
                      className="mixSleeveSettings"
                      style={{ color: weightOk ? undefined : "#d62828", fontWeight: weightOk ? 400 : 700 }}
                    >
                      합계 {weightSum === null ? "-" : `${weightSum}%`}
                      {weightOk ? " ✓" : " (100% 필요)"}
                    </span>
                  </div>
                  {draftSleeves.map((sleeve, index) => {
                    const { strategy, pool, name } = sleeve;
                    // 계좌와 국가가 같은 풀만 — 거래 달력·통화가 갈리면 합성이 성립하지 않는다.
                    const pools = (meta?.pool_options ?? []).filter(
                      (option) => (option.country_code ?? "") === selectedAccount.country_code,
                    );
                    return (
                      <div key={sleeve.key} className="mixSleeveRow">
                        <span className="mixSleeveMark">{slotMark(sleeve.key)}</span>
                        <select
                          className="form-select form-select-sm"
                          style={{ width: "auto" }}
                          value={strategy}
                          disabled={settingsSaving}
                          onChange={(event) => updateSleeve(index, { strategy: event.target.value })}
                        >
                          <option value="">전략</option>
                          {(meta?.strategy_options ?? []).map((option) => (
                            <option key={option.value} value={option.value}>
                              {option.label}
                            </option>
                          ))}
                        </select>
                        <select
                          className="form-select form-select-sm"
                          style={{ width: "auto" }}
                          value={pool}
                          disabled={settingsSaving}
                          onChange={(event) => updateSleeve(index, { pool: event.target.value })}
                        >
                          <option value="">종목풀</option>
                          {pools.map((option) => (
                            <option key={option.ticker_type} value={option.ticker_type}>
                              {formatPoolLabel(option)}
                            </option>
                          ))}
                        </select>
                        {/* 표시 이름 — 비우면 전략 이름을 쓴다. 같은 전략을 여러 슬롯에
                            올릴 수 있어 이름 없이는 화면에서 구분할 수 없다. */}
                        <input
                          className="form-control form-control-sm"
                          style={{ width: 140 }}
                          type="text"
                          maxLength={20}
                          value={name}
                          disabled={settingsSaving}
                          placeholder={strategyLabelOf(strategy) || "이름"}
                          title="비우면 전략 이름으로 보입니다."
                          onChange={(event) => updateSleeve(index, { name: event.target.value })}
                        />
                        <span className="mixSleeveWeight">
                          <input
                            className="form-control form-control-sm"
                            style={{ width: 72, textAlign: "right" }}
                            type="number"
                            min={0}
                            max={100}
                            step={0.1}
                            value={String(sleeve.weight_pct)}
                            disabled={settingsSaving}
                            title={`${slotMark(sleeve.key)} 슬리브에 배분할 몫(%).`}
                            onChange={(event) => updateSleeve(index, { weight_pct: Number(event.target.value) })}
                          />
                          <span style={hintStyle}>%</span>
                        </span>
                        <span className="mixSleeveAmount" title="슬리브 배정액 (원화)">
                          {formatAllocation(sleeve.weight_pct)}
                        </span>
                        {/* 슬롯 삭제 — 최소 개수까지만. 지우면 남은 슬롯이 A·B 로 다시 매겨진다. */}
                        <button
                          type="button"
                          className="btn btn-sm btn-outline-secondary"
                          style={{ padding: "0 10px" }}
                          disabled={settingsSaving || draftSleeves.length <= minSleeves}
                          title={
                            draftSleeves.length <= minSleeves
                              ? `슬리브는 최소 ${minSleeves}개입니다.`
                              : "이 슬리브를 뺍니다."
                          }
                          onClick={() => removeSleeve(index)}
                        >
                          −
                        </button>
                        {/* 그 전략 화면에 저장된 설정 — 읽기 전용. 여기서 고치지 않는다.
                            합성은 각 전략의 저장 설정을 그대로 돌리므로, 무엇으로 도는지
                            이 화면에서 바로 보여야 한다. */}
                        {settingsOf(strategy, pool, sleeve.key)}
                      </div>
                    );
                  })}
                  {/* 사고팔기 — 슬리브 다음 기호로 맨 아래. 현금 몫 안에서 쓰는 금액(현재 보유 평가액)이라 입력이 아니라 표시만 한다.
                      사고팔기 매수는 계좌 예수금을 그대로 쓰므로 오늘 현금 목표를 넘으면 빨갛게 경고한다. */}
                  {tradeUsage && (() => {
                    const warn: React.CSSProperties = tradeUsage.over ? { color: "var(--up-color, #d64545)", fontWeight: 700 } : {};
                    return (
                      <div className="mixSleeveRow">
                        <span className="mixSleeveMark" style={warn}>
                          {tradeMarkAfter(draftSleeves.map((sleeve) => sleeve.key))}
                        </span>
                        {/* 슬리브 줄과 같은 칸을 쓴다 — 전략·종목풀·비중은 잠그고 표시 이름만 고친다. */}
                        <select className="form-select form-select-sm" style={{ width: "auto" }} disabled value="trade">
                          <option value="trade">{TRADE_DEFAULT_NAME}</option>
                        </select>
                        <select className="form-select form-select-sm" style={{ width: "auto" }} disabled value="">
                          <option value="">계좌 등록 종목</option>
                        </select>
                        <input
                          className="form-control form-control-sm"
                          style={{ width: 140 }}
                          type="text"
                          maxLength={20}
                          value={draftTradeName}
                          disabled={settingsSaving}
                          placeholder={TRADE_DEFAULT_NAME}
                          title="비우면 사고팔기로 보입니다."
                          onChange={(event) => setDraftTradeName(event.target.value)}
                        />
                        <span className="mixSleeveWeight">
                          <input
                            className="form-control form-control-sm"
                            style={{ width: 72, textAlign: "right", ...warn }}
                            type="text"
                            readOnly
                            value={tradeUsage.pct == null ? "-" : tradeUsage.pct.toFixed(1)}
                            title="사고팔기 보유 평가액이 계좌에서 차지하는 비중 — 입력이 아니라 현재 값이다."
                          />
                          <span style={hintStyle}>%</span>
                        </span>
                        <span className="mixSleeveAmount" style={warn} title="사고팔기 보유 평가액 (원화)">
                          {formatCurrencyPrice(tradeUsage.held, "KRW")}
                        </span>
                        <span />
                        <span className="mixSleeveSettings" style={{ ...hintStyle, ...warn }}>
                          {formatTradeCashDetail(tradeUsage)}
                        </span>
                      </div>
                    );
                  })()}
                </div>
              ) : (
                <span style={hintStyle}>계좌 설정에서 «합성» 을 켠 계좌가 여기 보입니다.</span>
              )}
            </div>
          </div>
        </section>

        <section className="appSection">
          <div className="card appCard">
            <div className="card-header appCardHeader">
              <span style={{ fontWeight: 700, fontSize: "var(--fs-base)" }}>
                운용 현황
              </span>
              {/* 과거 날짜 셀렉트는 두지 않는다 — 계좌 수량이 현재 기준이라 과거 목표와
                  섞이면 액션·수량이 틀린 값이 된다 (판정 기록은 각 전략 화면에서 본다). */}
              <span style={{ ...hintStyle, fontWeight: 500 }}>
                {positions ? formatDateWithWeekday(positions.as_of) : ""}
              </span>
            </div>
            <div className="card-body appCardBodyTight">
              <StrategyNotes items={CURRENT_NOTES} />
              {metaError || positionsError ? (
                <div className="alert alert-danger" style={{ marginBottom: 0 }}>
                  {metaError ?? positionsError}
                </div>
              ) : positionsLoading || !positions ? (
                <AppLoadingProgress
                  title="운용 현황 계산 중..."
                  progress={positionsProgress}
                />
              ) : (
                <div
                  style={{ display: "flex", flexDirection: "column", gap: 14 }}
                >
                  {/* ① 요약 바 — 오늘 주식·현금을 얼마씩 둬야 하는지. */}
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 18,
                      flexWrap: "wrap",
                    }}
                  >
                    <span style={{ fontSize: "var(--fs-lg)", fontWeight: 800 }}>
                      기준금액 대비 목표 주식 {positions.summary.actual_stock_pct.toFixed(1)}% · 현금{" "}
                      {positions.summary.actual_cash_pct.toFixed(1)}%
                      {positions.account && totalAsset
                        ? // 고정 자산(IS)도 주식으로 센다 — 목표 주식%에 그 몫이 들어 있어
                          // 빼면 목표와 현재가 짝이 안 맞는다.
                          ` (현재 ${(
                            ((positions.account.stock_value + (positions.account.fixed_asset_value ?? 0)) /
                              totalAsset) *
                            100
                          ).toFixed(1)}% · ${((positions.account.cash_balance / totalAsset) * 100).toFixed(1)}%)`
                        : ""}
                    </span>
                    {/* 백테스트가 정한 목표 — 단주로 못 채운 만큼 위의 '실제목표'와 벌어진다. */}
                    <span style={{ ...hintStyle }}>
                      기준금액 배정은 주식 {positions.summary.stock_pct.toFixed(1)}% · 현금{" "}
                      {positions.summary.cash_pct.toFixed(1)}% — 차이는 1주 값을 못 채워 남는 몫입니다
                    </span>
                    {/* 적용 계좌 — 목표 금액의 기준이 되는 실제 잔고. */}
                    {positions.account ? (
                      <span
                        style={{ fontSize: "var(--fs-base)", fontWeight: 700 }}
                      >
                        {accountLabel} 총자산{" "}
                        {formatAmount(positions.account.total_assets)}
                        <span
                          style={{
                            ...hintStyle,
                            marginLeft: 8,
                            fontWeight: 500,
                          }}
                        >
                          (주식 {formatAmount(positions.account.stock_value)} ·
                          현금 {formatAmount(positions.account.cash_balance)})
                        </span>
                      </span>
                    ) : (
                      <span style={hintStyle}>
                        적용 계좌 없음 — 계좌를 저장하면 목표 금액·주수가
                        나옵니다
                      </span>
                    )}
                    <span style={hintStyle}>
                      {slotKeys
                        .map((slot) => {
                          const summary = positions.summary.slots[slot];
                          if (!summary) return null;
                          return `${slotLabel(slot)} 목표 ${summary.slots_used}/${summary.top_n} (보유 ${summary.held_count})`;
                        })
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  </div>

                  {/* ② 보유 목록 — 현금까지 한 표로, 비중 합 100%. */}
                  <NavTabs
                    items={HOLDINGS_TABS}
                    value={holdingsTab}
                    onChange={setHoldingsTab}
                    label="보유 목록 보기"
                    style={{ marginBottom: 8 }}
                  />
                  {holdingsTab === "chart" ? (
                    <StrategyHoldingCharts
                      charts={charts}
                      loading={chartsLoading || positionsLoading}
                      error={chartsError}
                      emptyMessage="보유 종목이 없습니다."
                      hint="이평선은 그 종목 슬리브의 기준선 — 모멘텀은 단기·장기, 신고가는 이탈선입니다."
                      months={chartMonths}
                      chartProps={(item) => {
                        const row = chartRows.find((candidate) => candidate.ticker === item.ticker);
                        // 슬리브별 슬롯 값 중 이 종목이 걸린 첫 슬롯 — 전략 수익률·보유 기간 배지.
                        const slot = row ? Object.values(row.slots ?? {}).find((value) => value?.held_label || value?.return_pct != null) : undefined;
                        // 진입 화살표는 편입일을 가진 슬롯에서 찾는다 — 위 슬롯은 수익률·보유기간 기준이라
                        // 편입일이 없는 슬리브(포트폴리오)가 걸릴 수 있다.
                        const entrySlot = row ? Object.values(row.slots ?? {}).find((value) => value?.entry_date) : undefined;
                        return {
                          entryDate: entrySlot?.entry_date,
                          entryPrice: entrySlot?.entry_price,
                          returnPct: slot?.return_pct ?? row?.return_pct ?? null,
                          daysLabel: slot?.held_label ?? null,
                        };
                      }}
                    />
                  ) : (
                  <AppAgGrid<PositionRow>
                    rowData={positionRows}
                    columnDefs={positionColumns}
                    theme={gridTheme}
                    minHeight="auto"
                    getRowId={(p) => p.data.row_key ?? p.data.ticker}
                    // 아직 체결 전인 행(진입 예정)과 곧 나갈 행(매도 예정)은 확정 보유와
                    // 구분되게 회색으로 눌러 둔다 — 추세 이탈 행과 같은 공용 클래스.
                    getRowClass={(params) => {
                      // 합계·슬리브 그룹 행 — 자산 화면 그룹 구분선과 같은 공용 클래스.
                      if (params.data?.is_total || params.data?.is_group) return "assetsGroupRow";
                      // 고정 자산은 사고팔 수 없는 줄이라 전체를 노랗게 구분한다.
                      if (params.data?.is_fixed_asset) return FIXED_ASSET_ROW_CLASS;
                      const held = Number(params.data?.held_quantity ?? 0) > 0;
                      // 사고팔기 종목은 목표에 없어도 전량 매도 대상이 아니다 — 회색으로 누르지 않는다.
                      if (params.data?.is_trade_strategy) return stockRowClass({ held });
                      if (params.data?.is_sell_all) return stockRowClass({ held, trendBroken: true });
                      const status = slotKeys
                        .map((slot) => params.data?.slots?.[slot]?.status ?? "")
                        .join(" ");
                      // 들어오는 줄과 빠지는 줄을 색으로 가른다 — 회색은 「빠짐」으로 읽힌다.
                      if (status.includes("진입 예정")) return `${stockRowClass({ held })} momentumPendingRow`.trim();
                      if (status.includes("예정")) return stockRowClass({ held, trendBroken: true });
                      // 추세 이탈 — 전 화면 공통 표시(행 전체 회색, ❗ 배지 대체). 현금 행은 종목이 아니라 제외.
                      if (!params.data?.is_cash && isTrendBroken(params.data?.current_short_pct, params.data?.current_long_pct)) {
                        return stockRowClass({ held, trendBroken: true });
                      }
                      return stockRowClass({ held });
                    }}
                    gridOptions={{
                      domLayout: "autoHeight",
                      suppressMovableColumns: true,
                    }}
                  />
                  )}

                  {/* (예전 ③ 슬리브별 배분 요약 줄은 제거 — 같은 정보가 보유 표의
                      슬리브 그룹 헤더 행(금액·몫·슬롯·슬리브 현금)에 들어갔다.) */}

                  {/* ④ 오늘의 액션 — 실행일이 그 시장의 현지 오늘인 묶음(보유 표와 같은 종목 순서). */}
                  <div>
                    <div style={{ fontWeight: 700, marginBottom: 6 }}>
                      오늘의 액션
                      <span style={{ ...hintStyle, marginLeft: 8, fontWeight: 500 }}>
                        계좌 평가액 기준 목표와 실제 보유를 비교한 매매 지시 —
                        초과 비중 매도·보유 종목 추가 매수 설정 적용
                      </span>
                    </div>
                    {todayActionGroups.length === 0 ? (
                      <div style={hintStyle}>
                        오늘은 할 일이 없습니다 — 보유 목록을 그대로 유지하세요.
                      </div>
                    ) : (
                      <ActionGroupList groups={todayActionGroups} {...actionSignalProps} />
                    )}
                    {/* 월초 슬리브 리밸런싱 안내문은 제거했다 — 실제 할 일은 위 지시 목록에
                        이미 나오는데 "다시 맞추세요" 명령문이 별도 수동 작업처럼 읽혔다. */}
                  </div>

                  {/* ⑤ 내일의 액션 — 다음 거래일 주문. 장중에는 잠정 판정이라 마감까지 바뀔 수
                      있고, 자동 슬랙 알림은 실행일이 오늘이 되는 아침에 발송된다. 버튼 발송은 오늘과 같다. */}
                  {laterActionGroups.length > 0 ? (
                    <div>
                      <div style={{ fontWeight: 700, marginBottom: 6 }}>
                        내일의 액션
                        <span style={{ ...hintStyle, marginLeft: 8, fontWeight: 500 }}>
                          다음 거래일 주문 — 장중에는 잠정 판정이라 마감까지 바뀔 수 있습니다 · 자동 슬랙 알림은 실행일 아침에 발송(버튼으로 미리 발송 가능)
                        </span>
                      </div>
                      <ActionGroupList groups={laterActionGroups} {...actionSignalProps} />
                    </div>
                  ) : null}
                </div>
              )}
            </div>
          </div>
        </section>

      </div>
      <AppModal
        open={selectedAction !== null}
        title={`${selectedAction?.item.side === "sell" ? "매도" : "매수"} 주문 확인`}
        onClose={() => { if (!sendingAction) setSelectedAction(null); }}
        footer={<div style={{ display: "flex", justifyContent: "flex-end", gap: 8, width: "100%" }}>
          <button type="button" className="btn" disabled={sendingAction} onClick={() => setSelectedAction(null)}>취소</button>
          <button type="button" className="btn btn-primary"
            disabled={sendingAction || selectedAction?.accountId !== accountId}
            onClick={() => void sendSelectedAction()}>
            {sendingAction ? "주문 중…" : "주문 내기"}
          </button>
        </div>}
      >
        {selectedAction ? <>
          <dl style={{ display: "grid", gridTemplateColumns: "80px 1fr", gap: 8 }}>
            <dt>계좌</dt><dd>{selectedAction.accountLabel}</dd>
            <dt>액션</dt><dd>{selectedAction.item.title} — {selectedAction.item.text}</dd>
            <dt>예상 수량</dt><dd>{selectedAction.item.quantity.toLocaleString()}주</dd>
          </dl>
          <p>확인하면 같은 쪽 1호가 지정가로 바로 주문하고, 미체결 잔량은 최초 주문가 ±1% 범위에서 같은 쪽 1호가를 따라 정정합니다.</p>
          {sendActionError ? (
            <p role="alert" className="mb-0">
              <FormattedAlertMessage message={sendActionError} />
            </p>
          ) : null}
        </> : null}
      </AppModal>
      <SlackSignalActionModal
        target={managingSignal?.accountId === accountId ? managingSignal : null}
        onClose={() => setManagingSignal(null)}
        onChanged={() => setPositionsReloadKey((key) => key + 1)}
      />
    </PageFrame>
  );
}
