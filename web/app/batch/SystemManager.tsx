"use client";

import { useEffect, useState, useTransition } from "react";
import type { CellStyle, ColDef } from "ag-grid-community";

import { AppAgGrid } from "../components/AppAgGrid";
import { useToast } from "../components/ToastProvider";
import { createAppGridTheme } from "../components/app-grid-theme";

type SystemScheduleRow = {
  key: string;
  job: string;
  // 성격이 비슷한 배치 묶음 이름. 표에서 구분줄로 쓴다 (백엔드 SCHEDULE_ROWS 가 정한다).
  group?: string;
  target: string;
  run_location?: string;
  // 큐 레인(data·light·local) — 레인마다 동시에 1건만 돈다. 백엔드 batch_queue.lane_of 가 단일 소스.
  lane: string;
  cadence: string;
  command: string;
  blocked_reason?: string | null;
};

type SystemLastRunInfo = {
  status?: string | null;
  display?: string | null;
  owner_app_type?: string | null;
  started_at?: string | null;
  ended_at?: string | null;
  slack_url?: string | null;
  is_clickable?: boolean;
};

type SystemRunningJobDetail = {
  started_at?: string | null;
  estimated_seconds?: number | null;
  remaining_seconds?: number | null;
  estimated_display?: string | null;
  remaining_display?: string | null;
  owner_app_type?: string | null;
  is_mine?: boolean;
  cancel_requested?: boolean;
};

type SystemNextRunInfo = {
  at?: string | null;
  display?: string | null;
};

/** 배치 action 키. 목록은 백엔드 `SystemAction` 이 단일 소스다 — 여기에 복사본을 두면
 *  배치를 추가할 때마다 어긋난다(실제로 `market_breadth` 가 빠진 채 방치돼 있었다).
 *  화면은 `SCHEDULE_ROWS` 가 내려준 `key` 를 그대로 넘기고, 검증은 서버가 한다. */
type SystemJobKey = string;

type BatchQueueItem = {
  id: string;
  job_name: string;
  status: "pending" | "running" | "done" | "failed";
  triggered_by: "manual" | "schedule" | string;
  triggered_at: string | null;
  started_at: string | null;
  ended_at: string | null;
  exit_code: number | null;
  error: string | null;
};

type SystemResponse = {
  schedule_rows?: SystemScheduleRow[];
  schedule_note?: string;
  running_jobs?: string[];
  is_deploying?: boolean;
  last_run_by_job?: Record<string, SystemLastRunInfo>;
  running_job_details?: Record<string, SystemRunningJobDetail>;
  next_run_by_job?: Record<string, SystemNextRunInfo>;
  estimated_by_job?: Record<string, {
    seconds: number | null;
    display: string | null;
    /** 큐에 들어간 뒤 실행이 시작되기까지의 평균. 앞선 배치가 돌면 그만큼 늘어난다. */
    wait_display?: string | null;
    /** 서버·로컬 각각의 평균 실행 시간 — 두 환경의 성능 차이를 본다. */
    server_display?: string | null;
    local_display?: string | null;
  }>;
  batch_queue?: BatchQueueItem[];
  error?: string;
};

type SystemScheduleGridRow = SystemScheduleRow & {
  id: string;
  // 표시 번호 — 백엔드 배치 정의(`utils/system_service.SCHEDULE_ROWS`)의 `no` 가 단일 소스다.
  // 목록 순서로 매기면 중간에 배치를 추가할 때 뒤 번호가 전부 밀린다.
  no?: number | null;
  running: boolean;
  anyRunning: boolean;
  isDeploying: boolean;
  lastRunDisplay: string;
  lastRunOwner: string | null;       // "Server" | "Local" | null — 어디서 실행됐나
  lastRunClickable: boolean;          // 현재 인스턴스에서 다운로드 가능?
  lastRunStartedAt: string | null;    // ISO — 로그 다운로드 파라미터
  lastRunEndedAt: string | null;
  lastRunSlackUrl: string | null;     // 슬랙 오류 로그 permalink
  waitDisplay: string;
  serverDisplay: string;
  localDisplay: string;
  runningCommandPrefix: string;
  runningCancellable: boolean; // 같은 인스턴스의 worker 가 처리 중이라 중단 가능
  runningCancelRequested: boolean; // 이미 중단 요청 보냈는지
  nextRunAt: string | null;
  nextRunDisplay: string;
  pendingPosition: number; // 0 = 대기 없음, 1~ = N번째 대기
  pendingDisplay?: string; // 대기 중인 모든 항목 상세 나열 (예: "⏳ 대기 1: 미국 ETF | ⏳ 대기 2: 호주 ETF")
};

function formatRelativeUntil(iso: string | null | undefined, nowMs: number): string | null {
  if (!iso) return null;
  const target = new Date(iso).getTime();
  if (Number.isNaN(target)) return null;
  const deltaSec = Math.floor((target - nowMs) / 1000);
  if (deltaSec <= 0) return "곧";
  if (deltaSec < 60) return `${deltaSec}초 후`;
  if (deltaSec < 3600) return `${Math.floor(deltaSec / 60)}분 후`;
  if (deltaSec < 86400) {
    const hours = Math.floor(deltaSec / 3600);
    const minutes = Math.floor((deltaSec % 3600) / 60);
    return minutes ? `${hours}시간 ${minutes}분 후` : `${hours}시간 후`;
  }
  const days = Math.floor(deltaSec / 86400);
  const hours = Math.floor((deltaSec % 86400) / 3600);
  return hours ? `${days}일 ${hours}시간 후` : `${days}일 후`;
}

function formatDurationSeconds(seconds: number): string {
  const totalSec = Math.max(0, Math.round(seconds));
  if (totalSec < 60) return `${totalSec}초`;
  const minutes = Math.floor(totalSec / 60);
  const remainSeconds = totalSec % 60;
  if (minutes < 60) return remainSeconds ? `${minutes}분 ${remainSeconds}초` : `${minutes}분`;
  const hours = Math.floor(minutes / 60);
  const remainMinutes = minutes % 60;
  return remainMinutes ? `${hours}시간 ${remainMinutes}분` : `${hours}시간`;
}

function formatRunningCommandPrefix(detail: SystemRunningJobDetail | undefined, nowMs: number): string {
  // 어느 인스턴스(서버 scheduler / 로컬 worker)가 처리 중인지를 항상 표시한다.
  // owner_app_type 이 있으면 is_mine 여부와 무관하게 [SERVER] / [LOCAL] 라벨을 붙인다.
  const ownerLabel =
    detail && detail.owner_app_type
      ? `[${detail.owner_app_type.toUpperCase()}] `
      : "";
  // 취소 요청이 들어온 상태는 라벨을 "중단 중" 으로 바꿔 사용자가 명확히 인지하도록 한다.
  const stateLabel = detail?.cancel_requested ? "중단 중" : "실행 중";

  const estimatedSeconds = detail?.estimated_seconds;
  const estimatedDisplay = detail?.estimated_display;
  if (typeof estimatedSeconds !== "number" || estimatedSeconds <= 0 || !detail?.started_at) {
    // 성공 이력이 없어 예상시간을 모르는 잡 — 최초 실행임을 표시한다 (중단 중이면 그대로).
    if (!detail?.cancel_requested && (typeof estimatedSeconds !== "number" || estimatedSeconds <= 0)) {
      return `▶ ${ownerLabel}실행 중 (최초 실행이라 예상시간 없음)... `;
    }
    return `▶ ${ownerLabel}${stateLabel}... `;
  }
  const startedMs = new Date(detail.started_at).getTime();
  if (Number.isNaN(startedMs)) {
    return estimatedDisplay
      ? `▶ ${ownerLabel}${stateLabel}(예상시간 ${estimatedDisplay})... `
      : `▶ ${ownerLabel}${stateLabel}... `;
  }
  const elapsedSeconds = Math.max(0, Math.floor((nowMs - startedMs) / 1000));
  const remainingSeconds = Math.max(0, Math.round(estimatedSeconds - elapsedSeconds));
  // 예상시간 초과 시: "+12초 초과" 처럼 얼만큼 초과했는지 표시. 2배 초과시 곧 lock 자동 제거됨.
  const overrunSeconds = Math.max(0, Math.round(elapsedSeconds - estimatedSeconds));
  const remainingText =
    remainingSeconds > 0
      ? `${formatDurationSeconds(remainingSeconds)} 남음`
      : `+${formatDurationSeconds(overrunSeconds)} 초과`;
  return `▶ ${ownerLabel}${stateLabel}(${remainingText}, 예상시간 ${formatDurationSeconds(estimatedSeconds)})... `;
}

const appGridTheme = createAppGridTheme();

/** 그룹 구분줄 — 실제 배치가 아니라 표시용 행이다. */
type ScheduleGroupRow = { key: string; isGroup: true; group: string };
type ScheduleGridRow = SystemScheduleGridRow | ScheduleGroupRow;

function isGroupRow(row: ScheduleGridRow | undefined): row is ScheduleGroupRow {
  return Boolean(row && (row as ScheduleGroupRow).isGroup);
}

/** 실행 명령 복사 버튼 — 작업 이름 오른쪽에 둔다(명령 칸 클릭은 배치 실행이라 복사는 따로 둔다). */
function CopyCommandButton({ command }: { command: string }) {
  const toast = useToast();
  return (
    <button
      type="button"
      className="btn btn-outline-secondary btn-sm py-0 px-1"
      title="실행 명령 복사"
      onClick={(event) => {
        event.stopPropagation();
        navigator.clipboard.writeText(command).then(
          () => toast.success("실행 명령을 복사했습니다."),
          (error: unknown) => toast.error(`복사에 실패했습니다: ${error instanceof Error ? error.message : String(error)}`),
        );
      }}
    >
      📋
    </button>
  );
}

const scheduleColumns: ColDef<ScheduleGridRow>[] = [
  {
    headerName: "#",
    minWidth: 48,
    width: 56,
    maxWidth: 64,
    sortable: false,
    suppressMovable: true,
    type: "rightAligned",
    // 구분줄에는 번호가 없다. 배치 번호는 백엔드 정의의 `no` 를 그대로 쓴다.
    valueGetter: (params) => (isGroupRow(params.data) ? "" : (params.data?.no ?? "")),
  },
  // 가장 긴 작업명이 "종목 가격지표 업데이트"(11자)에 복사 버튼까지 들어가게 고정 폭으로 두고, 남는 폭은 실행 명령이 가져간다.
  {
    field: "job",
    headerName: "작업",
    minWidth: 180,
    width: 200,
    maxWidth: 220,
    cellRenderer: (params: { value: string; data?: ScheduleGridRow }) =>
      isGroupRow(params.data) || !params.data ? (
        params.value
      ) : (
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          {params.value}
          <CopyCommandButton command={params.data.command} />
        </span>
      ),
  },
  {
    field: "lane",
    headerName: "레인",
    width: 72,
    headerTooltip: "큐 레인 — 같은 레인은 동시에 1건만 돌고(서버·로컬 합산), 다른 레인끼리는 동시에 돈다.",
    cellStyle: { textAlign: "center" },
    valueGetter: (params) => (isGroupRow(params.data) ? "" : (params.data?.lane ?? "")),
  },
  {
    field: "run_location",
    headerName: "실행 위치",
    width: 80,
    headerTooltip: "이 잡을 잡을 수 있는 워커 — LOCAL 전용은 큐의 LOCAL_ONLY_JOBS(백엔드)가 단일 소스",
    cellStyle: { textAlign: "center" },
    cellRenderer: (p: { value?: string }) =>
      p.value === "LOCAL" ? (
        <span style={{ fontWeight: 700, color: "#b45309" }}>로컬 전용</span>
      ) : p.value === "SERVER" ? (
        <span style={{ color: "var(--text-muted)" }}>서버</span>
      ) : p.value === "SERVER/LOCAL" ? (
        <span style={{ color: "var(--text-muted)" }}>서버·로컬</span>
      ) : (
        ""
      ),
  },
  {
    field: "cadence",
    headerName: "자동 주기",
    minWidth: 320,
    width: 340,
    cellRenderer: (params: { value?: string }) => {
      const text = params.value ?? "";
      return text || "-";
    },
  },
  {
    field: "nextRunDisplay",
    headerName: "다음 실행",
    minWidth: 100,
    width: 110,
    cellRenderer: (params: { value: string }) => params.value || "-",
  },
  {
    field: "lastRunDisplay",
    headerName: "마지막 실행",
    minWidth: 180,
    width: 200,
    tooltipValueGetter: (params) => {
      const row = params.data as SystemScheduleGridRow | undefined;
      if (!row || !row.lastRunOwner) return "";
      if (row.lastRunSlackUrl) {
        return "클릭하면 슬랙에 올라간 오류 로그를 새 창에서 엽니다.";
      }
      if (row.lastRunClickable) {
        return `클릭하면 [${row.lastRunOwner.toUpperCase()}] 의 실행 로그를 다운로드합니다.`;
      }
      return `이 작업은 [${row.lastRunOwner.toUpperCase()}] 에서 실행되었습니다. 해당 인스턴스의 시스템 페이지에서 다운로드할 수 있습니다.`;
    },
    cellStyle: (params): CellStyle => {
      const row = params.data as SystemScheduleGridRow | undefined;
      return row && row.lastRunClickable && (row.lastRunSlackUrl || row.lastRunStartedAt)
        ? { cursor: "pointer", textDecoration: "underline" }
        : { cursor: "default" };
    },
    onCellClicked: async (event) => {
      const row = event.data as SystemScheduleGridRow | undefined;
      if (!row || !row.lastRunClickable) return;
      if (row.lastRunSlackUrl) {
        window.open(row.lastRunSlackUrl, "_blank", "noopener,noreferrer");
        return;
      }
      if (!row.lastRunStartedAt) return;
      const params = new URLSearchParams({ key: row.key, started_at: row.lastRunStartedAt });
      if (row.lastRunEndedAt) params.set("ended_at", row.lastRunEndedAt);
      try {
        const resp = await fetch(`/api/system/job-logs?${params.toString()}`, { cache: "no-store" });
        if (!resp.ok) {
          const payload = await resp.json().catch(() => ({}));
          alert(`로그 다운로드 실패: ${payload.error ?? resp.status}`);
          return;
        }
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        const disposition = resp.headers.get("Content-Disposition") || "";
        const match = disposition.match(/filename="([^"]+)"/);
        a.download = match?.[1] ?? `${row.key}.log`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      } catch (err) {
        alert(`로그 다운로드 실패: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    cellRenderer: (params: { value: string; data?: SystemScheduleGridRow }) => {
      const row = params.data;
      if (!row || !row.lastRunDisplay || row.lastRunDisplay === "-") return "-";
      const ownerLabel = row.lastRunOwner ? ` [${row.lastRunOwner.toUpperCase()}]` : "";
      return `${row.lastRunDisplay}${ownerLabel}`;
    },
  },
  {
    field: "serverDisplay",
    headerName: "예상시간(서버)",
    minWidth: 110,
    width: 118,
    tooltipValueGetter: () => "서버에서 성공한 최근 30일의 평균 실행 시간. 출처: batch_queue",
    cellRenderer: (params: { value: string }) => params.value || "-",
  },
  {
    field: "localDisplay",
    headerName: "예상시간(로컬)",
    minWidth: 110,
    width: 118,
    tooltipValueGetter: () => "로컬에서 성공한 최근 30일의 평균 실행 시간. 출처: batch_queue",
    cellRenderer: (params: { value: string }) => params.value || "-",
  },
  {
    field: "waitDisplay",
    headerName: "대기시간",
    minWidth: 85,
    width: 95,
    tooltipValueGetter: () =>
      "크론이 걸거나 사람이 누른 뒤 실제 실행이 시작되기까지의 평균 (최근 30일). 앞선 배치가 돌고 있으면 그만큼 늘어난다. 출처: batch_queue",
    cellRenderer: (params: { value: string }) => params.value || "-",
  },
  {
    field: "command",
    headerName: "실행 명령 (클릭하여 백그라운드 실행)",
    minWidth: 540,
    flex: 2.6,
    // 실행 중인 행은 prefix(▶ [SERVER] 실행 중...) + ✕ 버튼이 길어서 명령어가 잘림.
    // autoHeight + wrapText 로 실행 중인 행만 2줄이 되도록 한다 (다른 행은 콘텐츠가 짧아 1줄 유지).
    autoHeight: true,
    wrapText: true,
    cellStyle: (params): CellStyle => {
      const row = params.data as SystemScheduleGridRow | undefined;
      if (!row) return { cursor: "default" };
      if (row.running) return { cursor: "default", backgroundColor: "#fff8e1" };
      if (row.blocked_reason) return { cursor: "not-allowed", color: "var(--text-muted)" };
      // 큐 기반: 다른 배치가 실행 중이어도 클릭 가능 (대기 큐에 추가됨)
      // 실행 중이 아닌 행은 명령어만 있어 한 줄로 둔다 — 2줄은 실행 중 prefix 가 붙을 때만.
      return { cursor: "pointer", whiteSpace: "nowrap" };
    },
    tooltipValueGetter: (params) => {
      const row = params.data as SystemScheduleGridRow | undefined;
      if (!row) return "";
      if (row.blocked_reason) return row.blocked_reason;
      if (row.running) return "현재 실행 중입니다.";
      return `클릭 시 "${row.job}" 배치를 큐에 추가합니다 (워커가 순서대로 실행).`;
    },
    cellRenderer: (params: { value: string; data?: SystemScheduleGridRow }) => {
      const row = params.data;
      if (row?.blocked_reason && !row.running) return <span aria-disabled="true">{row.blocked_reason}</span>;
      let badge: React.ReactNode = null;
      let cancelBtn: React.ReactNode = null;
      if (row?.running) {
        const pendingPart = row.pendingDisplay ? ` | ${row.pendingDisplay}` : "";
        badge = <span style={{ color: "#d97706", fontWeight: 700, marginRight: 6 }}>{row.runningCommandPrefix}{pendingPart}</span>;
        if (row.runningCancellable) {
          const alreadyRequested = row.runningCancelRequested;
          cancelBtn = (
            <button
              type="button"
              style={{
                marginLeft: 8,
                padding: "0 4px",
                fontSize: "var(--fs-xl)",
                fontWeight: 700,
                lineHeight: 1,
                color: alreadyRequested ? "var(--text-muted)" : "#dc2626",
                background: "transparent",
                border: "none",
                cursor: alreadyRequested ? "not-allowed" : "pointer",
              }}
              disabled={alreadyRequested}
              title={alreadyRequested ? "이미 중단 요청을 보냈습니다." : "이 배치를 중단합니다."}
              onClick={async (e) => {
                e.stopPropagation();
                if (!window.confirm(`"${row.job}" 배치를 중단할까요? (현재 진행 중인 데이터가 일부만 반영됩니다)`)) return;
                try {
                  const resp = await fetch("/api/system/cancel", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ key: row.key }),
                  });
                  const data = await resp.json().catch(() => ({}));
                  if (!resp.ok) {
                    window.alert(`중단 실패: ${data.error ?? `HTTP ${resp.status}`}`);
                  } else {
                    window.alert(data.message ?? "중단 요청을 보냈습니다.");
                  }
                } catch (err) {
                  window.alert(`중단 실패: ${err instanceof Error ? err.message : String(err)}`);
                }
              }}
            >
              {alreadyRequested ? "⏳" : "✕"}
            </button>
          );
        }
      } else if (row && row.pendingDisplay) {
        badge = (
          <span style={{ color: "#2563eb", fontWeight: 700, marginRight: 6 }}>
            {row.pendingDisplay} ▶
          </span>
        );
      }
      // 실행 중: 2줄(첫 줄 prefix + ✕ / 둘째 줄 명령어) — 명령어가 잘리지 않도록.
      if (row?.running) {
        return (
          <div className="appCodeText" style={{ whiteSpace: "normal", lineHeight: 1.4, padding: "4px 0" }}>
            <div style={{ display: "flex", alignItems: "center" }}>
              {badge}
              {cancelBtn}
            </div>
            <div style={{ marginTop: 2 }}>{params.value}</div>
          </div>
        );
      }
      // 실행 중 아님: 기존 1줄 표시 유지.
      return (
        <span className="appCodeText">
          {badge}
          {cancelBtn}
          {params.value}
        </span>
      );
    },
  },
];

export function SystemManager({
  onHeaderSummaryChange,
}: {
  onHeaderSummaryChange?: (summary: { scheduleCount: number }) => void;
}) {
  const [scheduleRows, setScheduleRows] = useState<SystemScheduleRow[]>([]);
  const [scheduleNote, setScheduleNote] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [runningJobs, setRunningJobs] = useState<string[]>([]);
  const [isDeploying, setIsDeploying] = useState(false);
  const [lastRunByJob, setLastRunByJob] = useState<Record<string, SystemLastRunInfo>>({});
  const [runningJobDetails, setRunningJobDetails] = useState<Record<string, SystemRunningJobDetail>>({});
  const [nextRunByJob, setNextRunByJob] = useState<Record<string, SystemNextRunInfo>>({});
  const [estimatedByJob, setEstimatedByJob] = useState<Record<string, {
    seconds: number | null;
    display: string | null;
    /** 큐에 들어간 뒤 실행이 시작되기까지의 평균. 앞선 배치가 돌면 그만큼 늘어난다. */
    wait_display?: string | null;
    /** 서버·로컬 각각의 평균 실행 시간 — 두 환경의 성능 차이를 본다. */
    server_display?: string | null;
    local_display?: string | null;
  }>>({});
  const [batchQueue, setBatchQueue] = useState<BatchQueueItem[]>([]);
  const [nowTick, setNowTick] = useState(() => Date.now());
  const [, startTransition] = useTransition();
  const toast = useToast();
  const isJobRunning = (jobKey: string) => {
    return runningJobs.some((j) => j === jobKey || j.startsWith(`${jobKey}:`));
  };
  const anyRunning = runningJobs.length > 0;
  // 대기 중 (pending) 큐 항목 — 오래된 순. FIFO 처리 순번 매핑.
  const pendingOrder = new Map<string, number>();
  batchQueue
    .filter((q) => q.status === "pending")
    .sort((a, b) => String(a.triggered_at ?? "").localeCompare(String(b.triggered_at ?? "")))
    .forEach((q, idx) => {
      const baseJobName = q.job_name.split(":")[0];
      if (!pendingOrder.has(baseJobName)) {
        pendingOrder.set(baseJobName, idx + 1);
      }
    });

  const buildPendingQueueDisplay = (jobKey: string) => {
    const POOL_NAME_MAP: Record<string, string> = {
      kor_kr: "한국 ETF",
      kor_us: "한국 미국주식",
      aus: "호주 ETF",
      us: "미국 ETF",
      kor: "한국 개별주",
    };
    const matchedPendings = batchQueue
      .filter((q) => q.status === "pending" && (q.job_name === jobKey || q.job_name.startsWith(`${jobKey}:`)))
      .sort((a, b) => String(a.triggered_at ?? "").localeCompare(String(b.triggered_at ?? "")));

    if (matchedPendings.length === 0) return "";

    const parts = matchedPendings.map((q, idx) => {
      const suffix = q.job_name.includes(":") ? q.job_name.split(":")[1] : "";
      const label = POOL_NAME_MAP[suffix] || suffix;
      return `⏳ 대기 ${idx + 1}${label ? `: ${label}` : ""}`;
    });
    return parts.join(" | ");
  };

  const scheduleGridRows: SystemScheduleGridRow[] = scheduleRows.map((row) => {
    const nextRunAt = nextRunByJob[row.key]?.at ?? null;
    const fallbackDisplay = String(nextRunByJob[row.key]?.display ?? "-");
    const isRunning = isJobRunning(row.key);
    const runningDetailKey = Object.keys(runningJobDetails).find(
      (k) => k === row.key || k.startsWith(`${row.key}:`)
    ) ?? row.key;
    const suffix = runningDetailKey.includes(":") ? runningDetailKey.split(":")[1] : "";
    const POOL_NAME_MAP: Record<string, string> = {
      kor_kr: "한국 ETF",
      kor_us: "한국 미국주식",
      aus: "호주 ETF",
      us: "미국 ETF",
      kor: "한국 개별주",
    };
    const suffixLabel = suffix ? `(${POOL_NAME_MAP[suffix] || suffix})` : "";
    const rawPrefix = formatRunningCommandPrefix(runningJobDetails[runningDetailKey], nowTick);
    const runningCommandPrefix = suffixLabel && rawPrefix.includes("실행 중")
      ? rawPrefix.replace("실행 중", `실행 중${suffixLabel}`)
      : rawPrefix;
    return {
      ...row,
      id: row.key,
      running: isRunning,
      anyRunning,
      isDeploying,
      lastRunDisplay: String(lastRunByJob[row.key]?.display ?? "-"),
      lastRunOwner: lastRunByJob[row.key]?.owner_app_type ?? null,
      lastRunClickable: Boolean(lastRunByJob[row.key]?.is_clickable),
      lastRunStartedAt: lastRunByJob[row.key]?.started_at ?? null,
      lastRunEndedAt: lastRunByJob[row.key]?.ended_at ?? null,
      lastRunSlackUrl: lastRunByJob[row.key]?.slack_url ?? null,
      waitDisplay: String(estimatedByJob[row.key]?.wait_display ?? "-"),
      serverDisplay: String(estimatedByJob[row.key]?.server_display ?? "-"),
      localDisplay: String(estimatedByJob[row.key]?.local_display ?? "-"),
      runningCommandPrefix,
      runningCancellable:
        isRunning && Boolean(runningJobDetails[runningDetailKey]?.is_mine),
      runningCancelRequested: Boolean(runningJobDetails[runningDetailKey]?.cancel_requested),
      nextRunAt,
      nextRunDisplay: formatRelativeUntil(nextRunAt, nowTick) ?? fallbackDisplay,
      pendingPosition: pendingOrder.get(row.key) ?? 0,
      pendingDisplay: buildPendingQueueDisplay(row.key),
    };
  });

  // 그룹이 바뀌는 자리에 구분줄을 끼운다. 순서·묶음은 백엔드 SCHEDULE_ROWS 가 정한다.
  const scheduleRowsWithGroups: ScheduleGridRow[] = [];
  let lastGroup: string | undefined;
  for (const row of scheduleGridRows) {
    if (row.group && row.group !== lastGroup) {
      lastGroup = row.group;
      scheduleRowsWithGroups.push({ key: `__group__${row.group}`, isGroup: true, group: row.group });
    }
    scheduleRowsWithGroups.push(row);
  }

  useEffect(() => {
    const id = window.setInterval(() => setNowTick(Date.now()), anyRunning ? 1000 : 30_000);
    return () => window.clearInterval(id);
  }, [anyRunning]);

  useEffect(() => {
    onHeaderSummaryChange?.({
      scheduleCount: scheduleRows.length,
    });
  }, [onHeaderSummaryChange, scheduleRows.length]);

  useEffect(() => {
    let alive = true;
    let timer: number | null = null;

    async function load(initial: boolean) {
      try {
        if (initial) setLoading(true);
        const response = await fetch("/api/system", { cache: "no-store" });
        const payload = (await response.json()) as SystemResponse;
        if (!response.ok) {
          throw new Error(payload.error ?? "시스템정보 데이터를 불러오지 못했습니다.");
        }

        if (!alive) return;

        setScheduleRows(payload.schedule_rows ?? []);
        setScheduleNote(payload.schedule_note ?? "");
        setRunningJobs(payload.running_jobs ?? []);
        setBatchQueue(payload.batch_queue ?? []);
        setIsDeploying(Boolean(payload.is_deploying));
        setLastRunByJob(payload.last_run_by_job ?? {});
        setRunningJobDetails(payload.running_job_details ?? {});
        setNextRunByJob(payload.next_run_by_job ?? {});
        setEstimatedByJob(payload.estimated_by_job ?? {});
        if (initial) setError(null);
      } catch (loadError) {
        if (alive && initial) {
          setError(loadError instanceof Error ? loadError.message : "시스템정보 데이터를 불러오지 못했습니다.");
        }
      } finally {
        if (alive && initial) setLoading(false);
      }
      // 다음 tick 예약 — 3초 통일(getRowId 로 깜박임 없으니 평상시도 빠르게).
      if (!alive) return;
      timer = window.setTimeout(() => load(false), 3000);
    }

    load(true);
    return () => {
      alive = false;
      if (timer != null) window.clearTimeout(timer);
    };
  }, []);

  function handleTriggerJob(action: SystemJobKey, label: string) {
    if (isJobRunning(action)) {
      toast.success(`${label} 은(는) 현재 실행 중입니다.`);
      return;
    }
    const pendingPos = pendingOrder.get(action) ?? 0;
    if (pendingPos > 0) {
      toast.success(`${label} 은(는) 이미 큐에서 ${pendingPos}번째로 대기 중입니다.`);
      return;
    }
    // 큐 기반: 다른 배치 실행 중이어도 거부하지 않고 enqueue (백엔드가 중복 enqueue 만 차단)
    startTransition(async () => {
      try {
        const response = await fetch("/api/system", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action }),
        });
        const payload = (await response.json()) as { message?: string; error?: string };
        if (!response.ok) {
          throw new Error(payload.error ?? "배치 큐 추가에 실패했습니다.");
        }
        toast.success(String(payload.message ?? `[배치] ${label} 큐에 추가됨`));
      } catch (actionError) {
        // 실행 요청 실패는 토스트로만 알린다. 상단 배너는 목록 조회 실패 전용이라
        // 여기서도 쓰면 같은 문장이 두 곳에 겹쳐 뜬다.
        toast.error(actionError instanceof Error ? actionError.message : "배치 큐 추가에 실패했습니다.");
      }
    });
  }

  return (
    <div className="appPageStack batchPage">
      {error ? (
        <div className="appBannerStack">
          <div className="bannerError">{error}</div>
        </div>
      ) : null}


      <section className="appSection">
        <div className="card appCard">
          <div className="card-header">
            <div className="appMainHeader">
              <div className="appMainHeaderLeft">
                <span className="appHeaderMetricValue">배치</span>
              </div>
            </div>
          </div>
          <div className="card-body appCardBodyTight px-0">
            <AppAgGrid
              rowData={scheduleRowsWithGroups}
              columnDefs={scheduleColumns}
              loading={loading}
              minHeight="18rem"
              theme={appGridTheme}
              // 행 단위 diff 업데이트 — polling 시 전체 그리드 재마운트 방지(깜박임 제거).
              getRowId={(params) => params.data.key}
              gridOptions={{
                suppressMovableColumns: true,
                domLayout: "autoHeight",
                isFullWidthRow: (params) => isGroupRow(params.rowNode.data ?? undefined),
                fullWidthCellRenderer: (params: { data?: ScheduleGridRow }) =>
                  isGroupRow(params.data) ? (
                    <div className="batchGroupRow">{params.data.group}</div>
                  ) : null,
                getRowHeight: (params) => (isGroupRow(params.data ?? undefined) ? 32 : undefined),
                onCellClicked: (event) => {
                  if (event.colDef.field !== "command") return;
                  const row = event.data as ScheduleGridRow | undefined;
                  if (!row || isGroupRow(row) || !row.key) return;
                  if (row.blocked_reason) return;
                  // 큐 기반: 모든 작업 클릭 허용. running/pending 중복은 handleTriggerJob 내부에서 토스트 안내.
                  handleTriggerJob(row.key as SystemJobKey, row.job);
                },
              }}
            />
            {(() => {
              // 백엔드 schedule_note(타임아웃 안내 포함)는 한 줄이 한 항목이다.
              const sentences = (scheduleNote ?? "")
                .split("\n")
                .map((sentence) => sentence.trim())
                .filter((sentence) => sentence.length > 0);
              if (sentences.length === 0) return null;
              return (
                // 표 하단 메타(.tableFooterMeta)는 우측 정렬이라 긴 안내문에는 쓰지 않는다 — 안내 박스로 왼쪽 정렬한다.
                <div className="alert alert-info mb-0 mt-2">
                  <ul className="mb-0 ps-3" style={{ lineHeight: 1.7 }}>
                    {sentences.map((line, idx) => (
                      <li key={idx}>
                        {/* 백틱으로 감싼 부분은 코드 표기로 보여준다. */}
                        {line.split(/(`[^`]+`)/).map((part, partIdx) =>
                          part.startsWith("`") && part.endsWith("`") ? (
                            <code key={partIdx}>{part.slice(1, -1)}</code>
                          ) : (
                            <span key={partIdx}>{part}</span>
                          ),
                        )}
                      </li>
                    ))}
                  </ul>
                </div>
              );
            })()}
          </div>
        </div>
      </section>

    </div>
  );
}
