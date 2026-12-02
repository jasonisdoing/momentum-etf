import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  GET: {
    path: "/internal/watchlists/market-cap",
    error: "시총 상위 목록을 가져오지 못했습니다.",
    timeoutMs: 30000,
    forwardQuery: ["country"],
  },
});
export const GET = proxy.GET!;
