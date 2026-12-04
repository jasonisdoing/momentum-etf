import { StatusBadge } from "./StatusBadge";
import { SlackSignalBadge } from "./SlackSignalControls";

/** 액션 줄의 슬랙 주문 신호 상태 — 합성 화면만 넘긴다. */
export type ActionSignals = Record<string, { state: "sent" | "sending" | "filled_pending_sync"; withdraw_key: string | null }>;

/** 오늘의 액션 한 줄. 같은 체결 시점끼리 묶고 묶음 안에서는 보유 표와 같은 종목 순서다. */
export type ActionItem = {
  key: string;
  side: "sell" | "buy";
  title: string;
  text: string;
  quantity: number;
  /** 정렬용 — 표(티커 순)와 같은 기준으로 세운다. */
  ticker: string;
};
export type ActionGroup = {
  key: string;
  title: string;
  items: ActionItem[];
  funding_warning?: string;
  // "today" = 실행일이 그 시장의 현지 오늘(오늘의 액션), "later" = 다음 거래일(내일의 액션).
  section?: "today" | "later";
};

/** 액션 그룹 목록 — 합성·코어 사고팔기의 오늘의 액션이 같은 모양으로 그린다. */
export function ActionGroupList({ groups, signals, onSelect, onManageSignal }: {
  groups: ActionGroup[];
  signals?: ActionSignals;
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
            <span style={{ color: "var(--text-muted)", fontSize: "var(--fs-sm)", marginLeft: 8, fontWeight: 500 }}>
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
