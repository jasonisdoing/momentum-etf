import { MobileFrame } from "./MobileFrame";
import styles from "./mobile.module.css";

export default function MiniAppStocksPage() {
  return (
    <MobileFrame title="종목" showHeader={false} showMaskToggle={false}>
      <div className={styles.emptyState}>
        <h1 className={styles.emptyTitle}>관심종목</h1>
        <p>등록된 관심종목이 없습니다.</p>
      </div>
    </MobileFrame>
  );
}
