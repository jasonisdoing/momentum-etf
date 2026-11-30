import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  GET: { path: "/internal/watchlists/resolve", error: "종목코드를 확인하지 못했습니다.", forwardQuery: ["ticker", "country"] },
});
export const GET = proxy.GET!;
