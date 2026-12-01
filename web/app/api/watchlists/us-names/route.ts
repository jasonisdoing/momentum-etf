import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  GET: { path: "/internal/watchlists/us-names", error: "미국 종목명을 가져오지 못했습니다.", timeoutMs: 95000, forwardQuery: ["tickers"] },
});
export const GET = proxy.GET!;
