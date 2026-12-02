/** 종목명 하이라이트 표준.
 *
 * 레버리지 등 위험·특성 키워드가 있으면 종목명 전체를 강조하고 뒤에 이모지를 붙인다.
 * 여러 화면(종목풀 순위·자산 헬퍼 등)이 같은 규칙을 쓰도록 여기서만 정의한다.
 * 신규상장(백테스트 기간 미달) 종목은 호출부가 isNew 를 넘기면 맨 뒤에 🆕 를 붙인다.
 */

import type { ReactNode } from "react";
import leverageName from "./leverage_name.json";

// 레버리지 여부는 3배·2배·인버스 규칙을 합쳐 본다(백엔드 `config.LEVERAGE_NAME_RE` 와 같은 파일).
const LEVERAGE_NAME_RE = new RegExp([leverageName.triple, leverageName.double, leverageName.inverse].join("|"), "i");
const LEVERAGE_TICKERS = new Set(leverageName.double_tickers);

const NEW_LISTING_BADGE = "🆕";

/** 장기·단기 이격 중 하나라도 음수면 보유 대상이 될 수 없다고 본다.
 *
 * 값이 없으면 판단 자체가 불가하므로 같이 이탈로 둔다(상장 직후 등 이평선 계산 불가).
 * 백엔드 `utils/holdings_alarm_service._ma_status` 의 이동선 이탈 판정과 같은 기준이다.
 * 표시는 배지가 아니라 **행 전체 회색**(`appTrendBrokenRow`) 하나로 통일한다 —
 * 이 함수의 결과를 각 화면의 getRowClass 가 그 클래스로 바꾼다.
 */
export function isTrendBroken(
  shortDisparity: number | null | undefined,
  longDisparity: number | null | undefined,
): boolean {
  if (shortDisparity == null || longDisparity == null) return true;
  return shortDisparity < 0 || longDisparity < 0;
}

export const ENTRY_DAILY_MOVE_HELP =
  "진입 문턱은 배수 × 최근 20거래일의 일평균 변동폭입니다. 장기 이격은 문턱을 넘어야 하고, 단기 이격은 문턱 이상이어야 합니다.";

/** 진입 문턱 판정 — 백엔드 `core/strategy/momentum/signals.entry_signal` 와 **같은 수식**.
 *
 * 순위 화면이 보유 여부와 무관하게 밝은 회색 행 판정(0선 위·문턱 미달)에 쓴다.
 * 문턱 없음(null)이면 항상 참(진입 = 보유 자격 = 0선 그대로 → 밝은 회색 없음),
 * 이격·변동폭을 모르면 거짓 — 값을 추정하지 않는다.
 */
export function entryGapOk(
  longDisparity: number | null | undefined,
  shortDisparity: number | null | undefined,
  dailyMovePct: number | null | undefined,
  entryVolMult: number | null,
): boolean {
  if (entryVolMult == null) return true;
  if (dailyMovePct == null || longDisparity == null || shortDisparity == null) return false;
  const floor = entryVolMult * dailyMovePct;
  return longDisparity > floor && shortDisparity >= floor;
}

export function isLeveragedSecurity(
  name: string | null | undefined,
  ticker: string | null | undefined,
): boolean {
  return LEVERAGE_TICKERS.has(ticker?.trim().toUpperCase() ?? "") || LEVERAGE_NAME_RE.test(name ?? "");
}

export type StockNameOptions = {
  ticker?: string | null;
  /** 실제 계좌 보유 종목이면 종목명 뒤 배지의 맨 앞에 ✅를 붙인다. */
  isHeld?: boolean;
  /** 상장 기간이 백테스트 기준 창보다 짧은 종목 */
  isNew?: boolean;
  /** 상장 후 경과 개월(내림) — 있으면 🆕(N개월)로 표기한다. */
  newMonths?: number | null;
  /** 티커·종목명 검색어 — 일치하는 글자만 굵게 표시한다. */
  searchQuery?: string;
};

export function renderTextWithSearchHighlight(text: string, query: string | null | undefined): ReactNode {
  const needle = String(query ?? "").trim().toLocaleLowerCase();
  if (!needle) return text;

  const normalizedText = text.toLocaleLowerCase();
  const parts: ReactNode[] = [];
  let cursor = 0;
  let matchIndex = normalizedText.indexOf(needle, cursor);
  while (matchIndex >= 0) {
    if (matchIndex > cursor) parts.push(text.slice(cursor, matchIndex));
    const matchEnd = matchIndex + needle.length;
    parts.push(
      <strong key={`${matchIndex}:${matchEnd}`} style={{ fontWeight: 800 }}>
        {text.slice(matchIndex, matchEnd)}
      </strong>,
    );
    cursor = matchEnd;
    matchIndex = normalizedText.indexOf(needle, cursor);
  }
  if (cursor === 0) return text;
  if (cursor < text.length) parts.push(text.slice(cursor));
  return <>{parts}</>;
}

export function renderNameWithLeverageHighlight(
  name: string,
  options?: StockNameOptions,
): ReactNode {
  const leveraged = isLeveragedSecurity(name, options?.ticker);
  const badges = [options?.isHeld ? "✅" : null, leveraged ? "💣" : null]
    .filter(Boolean)
    .join("");
  const newBadge = options?.isNew ? (
    <span title="신규상장 — 백테스트 기준 기간(12개월)보다 상장 기간이 짧습니다">
      {` ${NEW_LISTING_BADGE}${options?.newMonths != null ? `(${options.newMonths}개월)` : ""}`}
    </span>
  ) : null;

  const highlightedName = renderTextWithSearchHighlight(name, options?.searchQuery);
  const displayName = leveraged ? <span className="appLeverageName">{highlightedName}</span> : highlightedName;
  return <>{displayName}{badges ? ` ${badges}` : null}{newBadge}</>;
}

/** 그리드 종목명 셀 표준. 말줄임 스타일·툴팁·배지를 한곳에서 정한다.
 *
 * 종목명을 보여주는 화면은 전부 이걸 쓴다 — 화면마다 배지가 붙었다 말았다 하지 않도록.
 */
export function renderStockNameCell(
  name: string | null | undefined,
  options?: StockNameOptions & {
    /** 보유종목 알람 배지 등 화면 고유의 꼬리표. 종목명 맨 뒤에 붙는다. */
    badge?: string;
  },
): ReactNode {
  const value = String(name ?? "-") || "-";
  return (
    <span className="appNameCellText" title={value}>
      {renderNameWithLeverageHighlight(value, options)}
      {options?.badge ? <span> {options.badge}</span> : null}
    </span>
  );
}
