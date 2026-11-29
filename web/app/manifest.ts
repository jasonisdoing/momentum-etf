import { createAppManifest } from "@/lib/pwa";

export default function manifest() {
  return createAppManifest({ id: "/", startUrl: "/", name: "Jason Invest", description: "자산 현황과 전략 운영 상태" });
}
