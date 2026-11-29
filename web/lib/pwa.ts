import type { MetadataRoute } from "next";

export const PWA_THEME_COLOR = "#206bc4";

/** 데스크톱·미니앱의 설치 자산과 기본 표시 설정은 한 곳에서 관리한다. */
export function createAppManifest(options: { id: string; startUrl: string; name: string; description: string }): MetadataRoute.Manifest {
  return {
    id: options.id,
    name: options.name,
    short_name: "Invest",
    description: options.description,
    start_url: options.startUrl,
    scope: "/",
    display: "standalone",
    orientation: "portrait",
    background_color: "#ffffff",
    theme_color: PWA_THEME_COLOR,
    lang: "ko",
    icons: [
      { src: "/icon-192.png", sizes: "192x192", type: "image/png", purpose: "any" },
      { src: "/icon-512.png", sizes: "512x512", type: "image/png", purpose: "any" },
      { src: "/icon-512.png", sizes: "512x512", type: "image/png", purpose: "maskable" },
    ],
  };
}
