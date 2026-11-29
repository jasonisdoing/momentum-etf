// 자산·시세·인증 응답과 앱 코드를 오프라인 저장하지 않는다.
// 페이지 이동의 네트워크 실패만 안내하고 API·JS 요청은 가로채지 않는다.
self.addEventListener("install", (event) => {
  event.waitUntil(self.skipWaiting());
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET" || event.request.mode !== "navigate") return;
  event.respondWith(
    fetch(event.request, { cache: "no-store" }).catch(() => new Response(
      `<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><title>연결 확인 · Invest</title></head>
      <body style="font-family:system-ui,sans-serif;text-align:center;padding:2rem;margin:0">
      <h1>네트워크 연결을 확인해주세요</h1><p>최신 시세와 자산 정보를 불러오려면 인터넷 연결이 필요합니다.</p><p><a href="">다시 시도</a></p></body></html>`,
      { status: 503, headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" } },
    )),
  );
});
