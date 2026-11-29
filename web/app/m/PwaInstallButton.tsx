"use client";

import { useEffect, useState } from "react";
import { IconDownload } from "@tabler/icons-react";
import { AppModal } from "../components/AppModal";
import styles from "./mobile.module.css";

interface InstallPrompt extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

/** 설치된 창에서는 숨기고, 브라우저가 제공하는 설치 방식만 안내한다. */
export function PwaInstallButton() {
  const [visible, setVisible] = useState(false);
  const [prompt, setPrompt] = useState<InstallPrompt | null>(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [ios, setIos] = useState(false);
  const [secure, setSecure] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const media = window.matchMedia("(display-mode: standalone)");
    const update = () => setVisible(!(media.matches || (navigator as Navigator & { standalone?: boolean }).standalone));
    const beforeInstall = (event: Event) => { event.preventDefault(); setPrompt(event as InstallPrompt); };
    const installed = () => { setVisible(false); setPrompt(null); setOpen(false); };
    setIos(/iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1));
    setSecure(window.isSecureContext);
    update();
    media.addEventListener("change", update);
    window.addEventListener("beforeinstallprompt", beforeInstall);
    window.addEventListener("appinstalled", installed);
    return () => {
      media.removeEventListener("change", update);
      window.removeEventListener("beforeinstallprompt", beforeInstall);
      window.removeEventListener("appinstalled", installed);
    };
  }, []);
  const install = async () => {
    setError(null);
    if (!prompt) { setOpen(true); return; }
    setBusy(true);
    try { await prompt.prompt(); await prompt.userChoice; }
    catch { setError("설치를 시작하지 못했습니다. 브라우저 메뉴에서 다시 시도해주세요."); setOpen(true); }
    finally { setPrompt(null); setBusy(false); }
  };
  if (!visible) return null;
  return <>
    <button type="button" className={styles.installButton} title="앱 설치" aria-label="홈 화면에 앱 설치" disabled={busy} onClick={() => void install()}><IconDownload size={20} /></button>
    <AppModal open={open} title="미니앱 설치" onClose={() => setOpen(false)} footer={<button type="button" className="btn btn-primary" onClick={() => setOpen(false)}>확인</button>}>
      {error ? <p role="alert">{error}</p> : null}
      {!secure ? <p>앱 설치는 보안 연결(HTTPS)에서 사용할 수 있습니다. 운영 사이트의 미니앱 주소로 접속해주세요.</p>
        : ios ? <p>Safari의 공유 메뉴에서 <strong>홈 화면에 추가</strong>를 선택하세요. 추가한 아이콘을 누르면 종목 화면이 앱으로 열립니다.</p>
        : <p>브라우저 메뉴에서 <strong>앱 설치</strong> 또는 <strong>홈 화면에 추가</strong>를 선택하세요.</p>}
      <p>최신 시세·자산 조회와 관심목록 저장에는 인터넷 연결이 필요합니다.</p>
    </AppModal>
  </>;
}
