import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";

const proxy = createFastApiProxy({
  GET: { path: "/internal/strategy-trade", error: "운용 현황을 불러오지 못했습니다.", forwardQuery: ["account_id"] },
  PUT: {
    path: "/internal/strategy-trade/settings",
    error: "설정을 저장하지 못했습니다.",
    forwardBody: true,
    // 미국 신규 종목 저장 시 거래소 판정(종목당 메리츠 3회 조회)으로 30초 기본값을 넘길 수 있다.
    timeoutMs: 180_000,
  },
});

export const GET = proxy.GET!;
export const PUT = proxy.PUT!;
