"use client";

import { IconMaximize } from "@tabler/icons-react";
import type { ReactNode } from "react";
import { useTickerDetailModal } from "./TickerDetailModalProvider";

type TickerDetailLinkProps = {
  ticker: string | null | undefined;
  displayTicker?: string | null;
  displayContent?: ReactNode;
  className?: string;
};

function normalizeTickerForDetailRoute(ticker: string | null | undefined): string {
  const upper = String(ticker || "").trim().toUpperCase();
  // 호주 시장 접두사(ASX:)만 보존. 미국 티커는 접두사 없이 사용.
  if (upper.startsWith("ASX:")) {
    return upper;
  }
  if (upper.endsWith(".AX")) {
    return `ASX:${upper.slice(0, -3)}`;
  }
  if (upper.endsWith(".KS") || upper.endsWith(".KQ")) {
    return upper.split(".")[0];
  }
  return upper;
}

/**
 * 호주 종목 티커에 `ASX:` 를 붙인다. `IVV` / `IVV.AX` / `ASX:IVV` 어느 형태로 들어와도
 * `ASX:IVV` 를 돌려준다. 백엔드 `utils/asx_ticker.ensure_asx_prefix` 와 같은 규칙이다.
 *
 * 호주 종목임을 **호출자가 아는 경우에만** 쓴다 — 티커 모양만 보고 판단하지 않는다.
 * 미국에도 같은 티커가 있어(예: IVV) 접두사가 곧 구분자다.
 */
export function ensureAsxPrefix(ticker: string | null | undefined): string {
  const text = String(ticker ?? "").trim().toUpperCase();
  if (!text) return "";
  if (text.startsWith("ASX:")) return text;
  return `ASX:${text.endsWith(".AX") ? text.slice(0, -3) : text}`;
}

/** 외부 조회용 — `ASX:` 접두사를 벗긴 티커. 화면 표시에는 쓰지 않는다. */
export function stripAsxPrefix(ticker: string | null | undefined): string {
  const text = String(ticker ?? "").trim();
  return text.startsWith("ASX:") ? text.slice(4) : text;
}

/** 상세 열기 원형 버튼 — 티커 컬럼과 같은 모양. 그리드 행 클릭·선택으로 번지지 않게 막는다. */
export function DetailOpenButton({ label, onOpen }: { label: string; onOpen: () => void }) {
  return (
    <button
      type="button"
      className="tickerDetailLinkButton"
      aria-label={label}
      title="상세 보기"
      onMouseDown={(event) => event.stopPropagation()}
      onClick={(event) => {
        event.stopPropagation();
        onOpen();
      }}
    >
      <IconMaximize size={12} stroke={2.2} />
    </button>
  );
}

export function TickerDetailLink({ ticker, displayTicker, displayContent, className }: TickerDetailLinkProps) {
  const openTicker = useTickerDetailModal();
  const routeTicker = normalizeTickerForDetailRoute(ticker);
  // 호주 종목은 `ASX:` 를 붙인 채로 보여준다 — 미국에 같은 티커가 있어 구분이 필요하다.
  // (docs/developer_guide.md "호주 티커(ASX) 식별 규칙")
  const text = String(displayTicker ?? ticker ?? "-").trim() || "-";
  // IS(International Shares)는 실제 상장 종목이 아니라 /assets 에서 수동 입력하는 고정자산이라
  // 상세 화면이 없다. 접두사가 붙은 `ASX:IS` 로 와도 똑같이 링크를 걸지 않는다.
  const disabled =
    !routeTicker ||
    routeTicker === "-" ||
    routeTicker === "IS" ||
    routeTicker === "ASX:IS" ||
    routeTicker === "__CASH__";
  if (disabled) {
    return (
      <span className={className ? `appCodeText ${className}` : "appCodeText"}>
        {text === "__CASH__" ? "-" : (displayContent ?? text)}
      </span>
    );
  }

  return (
    <span className={className ? `tickerDetailLink ${className}` : "tickerDetailLink"}>
      <span className="appCodeText tickerDetailLinkText">{displayContent ?? text}</span>
      <DetailOpenButton label={`${text} 상세 보기`} onOpen={() => openTicker(routeTicker)} />
    </span>
  );
}
