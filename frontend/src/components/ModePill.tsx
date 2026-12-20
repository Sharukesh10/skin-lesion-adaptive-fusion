import { AnimatePresence, motion } from "framer-motion";
import { Layers, ImageIcon, CircleDashed } from "lucide-react";
import type { InputMode } from "../lib/api";
import { MODE_LABEL } from "../lib/format";

const STYLE: Record<InputMode, string> = {
  complete: "bg-accent/10 text-accent border-accent/30",
  partial: "bg-warn/10 text-warn border-warn/30",
  image_only: "bg-faint/15 text-muted border-line",
};
const ICON = { complete: Layers, partial: CircleDashed, image_only: ImageIcon };

export function ModePill({ mode, count }: { mode: InputMode; count: number }) {
  const Icon = ICON[mode];
  return (
    <motion.span layout transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
      className={`inline-flex shrink-0 items-center gap-1.5 overflow-hidden whitespace-nowrap rounded-full border px-2.5 py-1 text-xs font-semibold ${STYLE[mode]}`}>
      <Icon className="h-3.5 w-3.5 shrink-0" />
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.span key={mode} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.16 }}>
          {MODE_LABEL[mode]}
        </motion.span>
      </AnimatePresence>
      <span className="num opacity-70">· {count}/3</span>
    </motion.span>
  );
}
