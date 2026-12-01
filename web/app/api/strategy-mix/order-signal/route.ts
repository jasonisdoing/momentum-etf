import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";

const proxy = createFastApiProxy({
  POST: {
    path: "/internal/strategy-mix/order-signal",
    error: "합성 주문을 내지 못했습니다.",
    forwardBody: true,
    timeoutMs: 120_000,
  },
});

export const POST = proxy.POST!;
