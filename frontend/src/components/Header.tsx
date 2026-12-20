import { ChevronDown, Check, BookOpenText, Moon, Sun, Loader2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import type { Health } from "../lib/api";
import { cx } from "../lib/format";
import { BrandMark } from "./BrandMark";

interface Props {
  health: Health | null;
  switching: boolean;
  dark: boolean;
  onToggleTheme: () => void;
  onSwitch: (name: string) => void;
  onOpenModelCard: () => void;
}

export function Header({ health, switching, dark, onToggleTheme, onSwitch, onOpenModelCard }: Props) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  const loaded = health?.model_loaded;
  const status = !health ? "Connecting…" : loaded
    ? `${health.device.toUpperCase()} · ${health.params_millions?.toFixed(2)}M params`
    : "No model";

  return (
    <header className="sticky top-0 z-40 h-14 border-b border-line bg-canvas/80 backdrop-blur-xl">
      <div className="mx-auto flex h-full max-w-[1480px] items-center gap-3 px-4 lg:px-6">
        <div className="flex items-center gap-2.5">
          <BrandMark />
          <span className="whitespace-nowrap text-[15px] font-semibold tracking-tight">DermaFuse AI</span>
          <span className="hidden rounded-md border border-line bg-surface px-2 py-0.5 text-[11px] font-medium text-muted md:inline">
            Adaptive Image–Metadata Fusion
          </span>
        </div>

        <div className="ml-auto flex items-center gap-1.5 sm:gap-2">
          <div ref={ref} className="relative">
            <button
              className="btn h-9 border border-line bg-surface px-3 text-ink hover:bg-sunken"
              onClick={() => setOpen((o) => !o)}
              disabled={!health || health.checkpoints.length === 0}
              aria-haspopup="listbox" aria-expanded={open}
            >
              {switching ? <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" /> : null}
              <span className="num max-w-[96px] truncate text-xs sm:max-w-[240px]">{health?.active_checkpoint ?? "no checkpoint"}</span>
              <ChevronDown className="h-3.5 w-3.5 text-faint" />
            </button>
            <AnimatePresence>
              {open && health && (
                <motion.ul
                  role="listbox"
                  initial={{ opacity: 0, y: -4, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: -4, scale: 0.98 }}
                  transition={{ duration: 0.15 }}
                  className="absolute right-0 mt-1.5 w-72 overflow-hidden rounded-xl border border-line bg-surface p-1 shadow-lift"
                >
                  <li className="label px-2.5 pb-1 pt-1.5">Checkpoints · artifacts/checkpoints</li>
                  {health.checkpoints.map((c) => (
                    <li key={c}>
                      <button
                        role="option" aria-selected={c === health.active_checkpoint}
                        onClick={() => { setOpen(false); if (c !== health.active_checkpoint) onSwitch(c); }}
                        className={cx("flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs hover:bg-sunken",
                          c === health.active_checkpoint && "text-accent")}
                      >
                        <span className="num flex-1 truncate">{c}</span>
                        {c === "best_adaptive.pt" && <span className="rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-semibold text-accent">BEST</span>}
                        {c === health.active_checkpoint && <Check className="h-3.5 w-3.5" />}
                      </button>
                    </li>
                  ))}
                </motion.ul>
              )}
            </AnimatePresence>
          </div>

          <div className="hidden items-center gap-2 rounded-lg px-2 text-xs text-muted sm:flex" title={health?.error ?? undefined}>
            <span className="relative flex h-2 w-2">
              {loaded && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-ok opacity-40" />}
              <span className={cx("relative inline-flex h-2 w-2 rounded-full", loaded ? "bg-ok" : health ? "bg-warn" : "bg-faint")} />
            </span>
            <span className="num">{status}</span>
          </div>

          <button className="btn-ghost h-9 border border-line bg-surface" onClick={onOpenModelCard}>
            <BookOpenText className="h-4 w-4" /> <span className="hidden md:inline">Model Card</span>
          </button>
          <button className="btn-ghost h-9 w-9 border border-line bg-surface px-0" onClick={onToggleTheme} aria-label="Toggle dark mode">
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </header>
  );
}
