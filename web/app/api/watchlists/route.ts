import { createFastApiProxy } from "@/lib/fastapi-proxy";

export const dynamic = "force-dynamic";
const proxy = createFastApiProxy({
  GET: { path: "/internal/watchlists", error: "관심목록을 불러오지 못했습니다." },
  PUT: { path: "/internal/watchlists", error: "관심목록을 저장하지 못했습니다.", forwardBody: true },
});
export const GET = proxy.GET!;
export const PUT = proxy.PUT!;
