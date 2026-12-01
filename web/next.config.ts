import path from "node:path";
import { readFileSync } from "node:fs";

import type { NextConfig } from "next";

// 기존 APP_VERSION을 단일 소스로 사용하며 같은 값을 서버·브라우저 번들에 넣는다.
const versionMatch = readFileSync(path.join(__dirname, "../utils/logger.py"), "utf8")
  .match(/^APP_VERSION\s*=\s*["']([^"']+)["']/m);
if (!versionMatch?.[1]) throw new Error("utils/logger.py에 APP_VERSION이 필요합니다.");
const appVersion = versionMatch[1];

const nextConfig: NextConfig = {
  env: { NEXT_PUBLIC_APP_VERSION: appVersion },
  reactStrictMode: true,
  async headers() {
    return [{ source: "/sw.js", headers: [{ key: "Cache-Control", value: "no-store, max-age=0" }] }];
  },
  devIndicators: false,
  experimental: {
    // 개발 디스크 캐시가 8GB까지 쌓여 시작 때 서버가 응답 없이 멈춘 적이 있어 끈다.
    turbopackFileSystemCacheForDev: false,
  },
  turbopack: {
    root: path.join(__dirname),
  },
};

export default nextConfig;
