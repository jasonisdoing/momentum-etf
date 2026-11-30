"use client";

import { useId, useState } from "react";
import { IconMoodSmile, IconX } from "@tabler/icons-react";
import styles from "./watchlist.module.css";

const EMOJI_GROUPS = [
  { label: "투자", icon: "🚀", items: ["🚀", "📈", "📉", "💰", "💵", "💎", "🏦", "🪙", "💼", "🎯", "🔥", "⭐", "🌟", "🏆", "🥇", "🔔", "📊", "💡", "🛡️", "⚡", "🧭"] },
  { label: "표정", icon: "😀", items: ["😀", "😃", "😄", "😁", "😆", "😅", "😂", "🤣", "😊", "😇", "🙂", "😉", "😍", "🥰", "😘", "🤔", "😎", "🤩", "🥳", "🤑", "🤖"] },
  { label: "자연", icon: "🌳", items: ["🌳", "🌱", "🌿", "🌵", "🌻", "🍀", "🌸", "🌞", "🌙", "🌈", "🌊", "🌎", "🦄", "🐂", "🐻", "🦅", "🐯", "🦁", "🐼", "🦊", "🐬"] },
  { label: "활동", icon: "🏀", items: ["🏀", "⚽", "⚾", "🎾", "🏈", "🏁", "🚗", "✈️", "🚢", "🛰️", "💻", "📱", "🔬", "🧬", "💊", "🏠", "🏭", "🔋", "🛢️", "☕", "🍔"] },
  { label: "기호", icon: "❤️", items: ["❤️", "🧡", "💛", "💚", "💙", "💜", "🖤", "🤍", "✅", "❗", "❓", "🔴", "🔵", "🟢", "🟡", "0️⃣", "1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟"] },
  { label: "국기", icon: "🇺🇸", items: ["🇺🇸", "🇰🇷", "🇦🇺", "🇨🇦", "🇬🇧", "🇯🇵", "🇨🇳", "🇹🇼", "🇭🇰", "🇩🇪", "🇫🇷", "🇮🇳", "🇸🇬", "🇨🇭"] },
];

/** 국기·피부색·결합 이모지도 한 글자로 취급하고 기존 이름의 접두사를 분리한다. */
export function splitName(value: string): { emoji: string; text: string } {
  const first = new Intl.Segmenter("ko", { granularity: "grapheme" }).segment(value)[Symbol.iterator]().next().value?.segment ?? "";
  if (first && /\p{Extended_Pictographic}|\p{Regional_Indicator}|\u20e3/u.test(first)) {
    return { emoji: first, text: value.slice(first.length).trimStart() };
  }
  return { emoji: "", text: value };
}

/** 관심목록과 소그룹에서 같은 이름·이모지 입력을 사용한다. */
export function EmojiNameInput({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [category, setCategory] = useState(0);
  const { emoji, text } = splitName(value);
  const choose = (next: string) => { onChange(next ? `${next} ${text}` : text); setOpen(false); };
  return <div className={styles.field}>
    <label htmlFor={id}>이름</label>
    <div className={styles.emojiNameRow}>
      <button type="button" className={styles.emojiTrigger} aria-label="이모지 선택" aria-expanded={open} aria-controls={`${id}-picker`} onClick={() => setOpen((current) => !current)}>
        {emoji || <IconMoodSmile size={24} />}
      </button>
      <input id={id} autoFocus className="form-control" value={text} placeholder="이름 입력" onChange={(event) => onChange(emoji ? `${emoji} ${event.target.value}` : event.target.value)} />
    </div>
    {open ? <div id={`${id}-picker`} className={styles.emojiPicker} role="group" aria-label="이모지 선택 목록">
      <div className={styles.emojiCategories}>
        {EMOJI_GROUPS.map((group, index) => <button key={group.label} type="button" aria-label={group.label} aria-pressed={index === category} onClick={() => setCategory(index)}>{group.icon}</button>)}
        <button type="button" aria-label="이모지 제거" onClick={() => choose("")}><IconX size={21} /></button>
      </div>
      <div className={styles.emojiGrid}>
        {EMOJI_GROUPS[category].items.map((item) => <button type="button" key={item} aria-label={item} aria-pressed={emoji === item} onClick={() => choose(item)}>{item}</button>)}
      </div>
    </div> : null}
  </div>;
}
