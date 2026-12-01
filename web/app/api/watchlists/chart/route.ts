import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  GET: { path: "/internal/watchlists/chart", error: "차트를 가져오지 못했습니다.", forwardQuery: ["country", "ticker"] },
});
export const GET = proxy.GET!;
