"use client";

import { createContext, useContext, useEffect, useState, useSyncExternalStore, type ReactNode } from "react";

const THEME_STORAGE_KEY = "momentum-etf:miniapp:theme";
const SYSTEM_DARK_QUERY = "(prefers-color-scheme: dark)";
const THEME_OPTIONS = [
  { value: "auto", label: "자동" },
  { value: "light", label: "밝게" },
  { value: "dark", label: "어둡게" },
] as const;
type MobileTheme = (typeof THEME_OPTIONS)[number]["value"];

function isMobileTheme(value: string): value is MobileTheme {
  return THEME_OPTIONS.some((option) => option.value === value);
}

function subscribeToSystemTheme(onChange: () => void): () => void {
  const media = window.matchMedia(SYSTEM_DARK_QUERY);
  media.addEventListener("change", onChange);
  return () => media.removeEventListener("change", onChange);
}

const systemIsDark = () => window.matchMedia(SYSTEM_DARK_QUERY).matches;
const serverIsDark = () => false;

const MobileThemeContext = createContext<{
  preference: MobileTheme;
  resolvedTheme: "light" | "dark";
  changePreference: (value: MobileTheme) => void;
  error: string | null;
} | null>(null);

export function MobileThemeProvider({ children }: { children: ReactNode }) {
  const [preference, setPreference] = useState<MobileTheme>("auto");
  const [error, setError] = useState<string | null>(null);
  const dark = useSyncExternalStore(subscribeToSystemTheme, systemIsDark, serverIsDark);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === null) return;
      if (!isMobileTheme(saved)) throw new Error("잘못된 테마 설정");
      setPreference(saved);
    } catch {
      setError("저장된 테마를 불러오지 못했습니다.");
    }
  }, []);

  const changePreference = (value: MobileTheme) => {
    setPreference(value);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, value);
      setError(null);
    } catch {
      setError("이 브라우저에서 테마를 저장할 수 없습니다.");
    }
  };
  const resolvedTheme = preference === "auto" ? (dark ? "dark" : "light") : preference;
  return <MobileThemeContext.Provider value={{ preference, resolvedTheme, changePreference, error }}>
    {children}
  </MobileThemeContext.Provider>;
}

export function useMobileTheme() {
  const theme = useContext(MobileThemeContext);
  if (theme === null) throw new Error("미니앱 테마 설정이 없습니다.");
  return theme;
}

export function MobileThemeSelect({ className }: { className: string }) {
  const { preference, changePreference } = useMobileTheme();
  return <select className={className} aria-label="미니앱 테마" value={preference} onChange={(event) => {
    const value = event.target.value;
    if (isMobileTheme(value)) changePreference(value);
  }}>
    {THEME_OPTIONS.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
  </select>;
}
