import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  GET: { path: "/internal/watchlists/names", error: "종목명을 가져오지 못했습니다.", timeoutMs: 95000, forwardQuery: ["country", "tickers"] },
});
export const GET = proxy.GET!;
