import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";

const proxy = createFastApiProxy({
  GET: {
    path: "/internal/strategy-trade/signal-action",
    error: "슬랙 발송 주문 상태를 조회하지 못했습니다.",
    forwardQuery: ["account_id", "thread_ts", "side", "round_no", "ticker"],
  },
  POST: {
    path: "/internal/strategy-trade/signal-action",
    error: "슬랙 발송 주문 요청을 처리하지 못했습니다.",
    forwardBody: true,
    // 슬랙 신호 주문·정정·취소도 원장 재계산·증권사 호출·상태 재조회로 30초 기본값을 넘길 수 있다.
    timeoutMs: 120_000,
  },
});

export const GET = proxy.GET!;
export const POST = proxy.POST!;
