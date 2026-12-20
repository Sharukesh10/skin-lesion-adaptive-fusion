import { History } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import { CLASS_TONE, cx } from "../lib/format";

export interface HistoryItem { key: string; thumb: string; code: string; confidence: number; label: string; count: number }

export function HistoryStrip({ items, activeKey, onPick }: { items: HistoryItem[]; activeKey: string | null; onPick: (k: string) => void }) {
  if (!items.length) return null;
  return (
    <section className="card p-4">
      <div className="mb-2.5 flex items-center gap-1.5"><History className="h-3.5 w-3.5 text-accent" /><span className="label">Session history · this browser tab only</span></div>
      <div className="flex gap-2 overflow-x-auto pb-1">
        <AnimatePresence initial={false}>
          {items.map((h) => (
            <motion.button key={h.key} layout initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.18 }}
              onClick={() => onPick(h.key)} title={h.label}
              className={cx("relative w-[76px] shrink-0 overflow-hidden rounded-xl border bg-surface text-left", activeKey === h.key ? "border-accent ring-2 ring-accent/25" : "border-line hover:border-faint")}>
              <img src={h.thumb} alt="" className="aspect-square w-full object-cover" />
              <div className="flex items-center justify-between px-1.5 py-1">
                <span className="num text-[10px] font-bold" style={{ color: CLASS_TONE[h.code] }}>{h.code.toUpperCase()}</span>
                <span className="num text-[10px] text-muted">{Math.round(h.confidence * 100)}%</span>
              </div>
              <span className="num absolute right-1 top-1 rounded bg-slate-950/60 px-1 text-[9px] text-white">{h.count}/3</span>
            </motion.button>
          ))}
        </AnimatePresence>
      </div>
    </section>
  );
}
