import type { Metadata } from "next";
import type { ReactNode } from "react";

import { MiniAppUpdateGate } from "./MiniAppUpdateGate";
import { MobileMaskProvider } from "./MobileFrame";
import { MobileThemeProvider } from "./MobileTheme";
import { WatchlistProvider } from "./watchlist/WatchlistState";

export const metadata: Metadata = {
  title: "Jason Invest 미니앱",
  manifest: "/m/manifest.webmanifest",
  appleWebApp: { capable: true, title: "Invest", statusBarStyle: "default" },
};

/** `/m` 하위 공통 — 금액 가림 상태를 화면 이동 사이에 유지한다(앱을 다시 열면 초기화). */
export default function MobileLayout({ children }: { children: ReactNode }) {
  return <MobileThemeProvider><MobileMaskProvider><WatchlistProvider>{children}</WatchlistProvider><MiniAppUpdateGate /></MobileMaskProvider></MobileThemeProvider>;
}
