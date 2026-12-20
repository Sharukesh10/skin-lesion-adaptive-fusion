import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import { useEffect, type ReactNode } from "react";

interface Props { open: boolean; onClose: () => void; title: string; subtitle?: string; icon?: ReactNode; width?: string; children: ReactNode }

export function Drawer({ open, onClose, title, subtitle, icon, width = "max-w-[980px]", children }: Props) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", onKey); document.body.style.overflow = ""; };
  }, [open, onClose]);

  return (
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-50" role="dialog" aria-modal="true" aria-label={title}>
          <motion.div className="absolute inset-0 bg-slate-950/40 backdrop-blur-[2px]" onClick={onClose}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.2 }} />
          <motion.aside
            className={`absolute right-0 top-0 flex h-full w-full ${width} flex-col border-l border-line bg-canvas shadow-2xl`}
            initial={{ x: "100%" }} animate={{ x: 0 }} exit={{ x: "100%" }} transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
          >
            <div className="flex h-16 shrink-0 items-center gap-3 border-b border-line bg-surface px-6">
              {icon}
              <div className="min-w-0 flex-1">
                <h2 className="truncate text-[15px] font-semibold">{title}</h2>
                {subtitle && <p className="truncate text-xs text-muted">{subtitle}</p>}
              </div>
              <button className="btn-ghost h-9 w-9 px-0" onClick={onClose} aria-label="Close"><X className="h-4 w-4" /></button>
            </div>
            <div className="flex-1 overflow-y-auto p-6">{children}</div>
          </motion.aside>
        </div>
      )}
    </AnimatePresence>
  );
}
