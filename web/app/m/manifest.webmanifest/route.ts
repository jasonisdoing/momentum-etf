import { createAppManifest } from "@/lib/pwa";

export const dynamic = "force-static";

/** 중첩 미니앱의 설치 파일은 명시적 공개 라우트로 제공한다. */
export function GET() {
  const manifest = createAppManifest({
    id: "/m",
    startUrl: "/m",
    name: "Jason Invest 미니앱",
    description: "관심종목 시세와 자산 현황",
  });
  return new Response(JSON.stringify(manifest), {
    headers: {
      "Content-Type": "application/manifest+json; charset=utf-8",
      "Cache-Control": "public, max-age=0, must-revalidate",
    },
  });
}
