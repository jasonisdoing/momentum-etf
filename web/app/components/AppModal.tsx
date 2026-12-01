"use client";

import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

const ModalDepthContext = createContext(0);
const MODAL_LAYER_STEP = 20;

type AppModalProps = {
  open: boolean;
  title: ReactNode;
  subtitle?: string;
  /** "full" 은 화면을 거의 채우는 최대창 — 자식 표처럼 내용 높이가 유동적인 화면용. */
  size?: "md" | "xl" | "full";
  onClose: () => void;
  /** 업데이트처럼 배경 조작·닫기를 허용하지 않고 명시적 조작만 받는 창. */
  blocking?: boolean;
  footer?: ReactNode;
  /** 테두리·배지 색 — 실제 돈이 나가는 창(danger)과 시험 창(success)을 한눈에 가른다. */
  tone?: "danger" | "success";
  /** 제목 옆 배지 글자 — 색만으로 구분하지 않게 `tone` 과 함께 쓴다. */
  badge?: string;
  children: ReactNode;
};

export function AppModal({
  open,
  title,
  subtitle,
  size = "md",
  onClose,
  blocking,
  footer,
  tone,
  badge,
  children,
}: AppModalProps) {
  const depth = useContext(ModalDepthContext);
  const [portalHost, setPortalHost] = useState<HTMLElement | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  useEffect(() => { setPortalHost(document.body); }, []);
  useEffect(() => {
    if (!open || !blocking || !portalHost || !dialogRef.current) return;
    const dialog = dialogRef.current;
    const previousFocus = document.activeElement;
    const previousOverflow = document.body.style.overflow;
    const siblings = Array.from(document.body.children).filter((element): element is HTMLElement =>
      element instanceof HTMLElement && element !== dialog && !element.classList.contains("modal-backdrop"));
    const inertStates = siblings.map((element) => [element, element.inert] as const);
    for (const [element] of inertStates) element.inert = true;
    document.body.style.overflow = "hidden";
    const focusFirst = () => (dialog.querySelector<HTMLElement>("button:not(:disabled), [tabindex='0']") ?? dialog).focus();
    focusFirst();
    const keydown = (event: KeyboardEvent) => {
      if (event.key === "Escape") { event.preventDefault(); event.stopImmediatePropagation(); }
      if (event.key === "Tab") { event.preventDefault(); focusFirst(); }
    };
    const focusin = (event: FocusEvent) => { if (!dialog.contains(event.target as Node)) focusFirst(); };
    document.addEventListener("keydown", keydown, true);
    document.addEventListener("focusin", focusin);
    return () => {
      document.removeEventListener("keydown", keydown, true);
      document.removeEventListener("focusin", focusin);
      document.body.style.overflow = previousOverflow;
      for (const [element, wasInert] of inertStates) element.inert = wasInert;
      if (previousFocus instanceof HTMLElement && previousFocus.isConnected) previousFocus.focus();
    };
  }, [open, blocking, portalHost]);
  if (!open || !portalHost) {
    return null;
  }

  const dialogClassName =
    size === "full"
      ? "modal-dialog modal-dialog-centered appModalFull"
      : size === "xl"
        ? "modal-dialog modal-xl modal-dialog-centered"
        : "modal-dialog modal-dialog-centered";

  // 고정 셀·스크롤 영역의 쌓임 맥락을 벗어나며, 자식 모달은 부모의 배경보다 위에 둔다.
  return createPortal(
    <ModalDepthContext.Provider value={depth + 1}>
      <div ref={dialogRef} tabIndex={-1} className="modal modal-blur fade show d-block" role="dialog" aria-modal="true"
        style={{ zIndex: `calc(var(--tblr-modal-zindex) + ${blocking ? 10000 : depth * MODAL_LAYER_STEP})` }}>
        <div className={dialogClassName}>
          <div className={tone ? `modal-content appModalTone appModalTone-${tone}` : "modal-content"}>
            <div className="modal-header">
              <div>
                <h5 className="modal-title">
                  {title}
                  {badge ? <span className={`appModalBadge appModalBadge-${tone}`}>{badge}</span> : null}
                </h5>
                {subtitle ? <div className="tableMuted">{subtitle}</div> : null}
              </div>
              {!blocking ? <button type="button" className="btn-close" aria-label="닫기" onClick={onClose} /> : null}
            </div>
            <div className="modal-body">{children}</div>
            {footer ? <div className="modal-footer">{footer}</div> : null}
          </div>
        </div>
      </div>
      <div className="modal-backdrop fade show" onClick={blocking ? undefined : onClose}
        style={{ zIndex: `calc(var(--tblr-backdrop-zindex) + ${blocking ? 10000 : depth * MODAL_LAYER_STEP})` }} />
    </ModalDepthContext.Provider>,
    portalHost,
  );
}
