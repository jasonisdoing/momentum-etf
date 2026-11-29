import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  GET: { path: "/internal/watchlists/resolve", error: "미국 티커를 확인하지 못했습니다.", forwardQuery: ["ticker"] },
});
export const GET = proxy.GET!;
