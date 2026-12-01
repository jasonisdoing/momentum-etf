import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  GET: { path: "/internal/watchlists/editor-options", error: "편집용 종목풀을 불러오지 못했습니다.", forwardQuery: ["country"] },
});
export const GET = proxy.GET!;
