import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  POST: {
    path: "/internal/strategy-trade/manual-order",
    error: "수동 주문을 처리하지 못했습니다.",
    forwardBody: true,
    // 수동 주문은 원장 재계산·호가 조회·증권사 주문·슬랙 발송이 연속 실행돼 30초 기본값을 넘길 수 있다.
    timeoutMs: 120_000,
  },
});
export const POST = proxy.POST!;
