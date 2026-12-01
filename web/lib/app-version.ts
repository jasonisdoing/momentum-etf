/** utils/logger.py의 APP_VERSION을 next.config.ts가 서버·브라우저에 함께 주입한다. */
export function appVersion(): string {
  const value = process.env.NEXT_PUBLIC_APP_VERSION;
  if (!value) throw new Error("앱 APP_VERSION이 없습니다.");
  return value;
}

export const APP_VERSION_CHECK_INTERVAL_MS = 60000;
