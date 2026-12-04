import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";

const proxy = createFastApiProxy({
  GET: { path: "/internal/strategy-core-trade", error: "코어 사고팔기 현황을 불러오지 못했습니다.", forwardQuery: ["account_id"] },
  PUT: { path: "/internal/strategy-core-trade/settings", error: "코어 설정을 저장하지 못했습니다.", forwardBody: true },
});

export const GET = proxy.GET!;
export const PUT = proxy.PUT!;
