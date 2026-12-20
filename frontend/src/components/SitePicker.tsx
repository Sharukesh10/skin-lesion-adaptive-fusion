import { AnimatePresence, motion } from "framer-motion";
import { Check, ChevronDown, MapPin, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { SiteGroup } from "../lib/api";
import { cx, titleCase } from "../lib/format";

export function SitePicker({ groups, value, onChange }: { groups: SiteGroup[]; value: string | null; onChange: (v: string | null) => void }) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const ref = useRef<HTMLDivElement>(null);
  const search = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  useEffect(() => { if (open) { setQ(""); setTimeout(() => search.current?.focus(), 30); } }, [open]);
  const filtered = useMemo(() => groups
    .map((g) => ({ ...g, options: g.options.filter((o) => o.includes(q.trim().toLowerCase())) }))
    .filter((g) => g.options.length), [groups, q]);
  const pick = (v: string | null) => { onChange(v); setOpen(false); };

  return (
    <div ref={ref} className="relative">
      <button type="button" onClick={() => setOpen((o) => !o)} aria-haspopup="listbox" aria-expanded={open}
        className="flex h-10 w-full items-center gap-2 rounded-xl border border-line bg-surface px-3 text-left text-sm hover:bg-sunken">
        <MapPin className={cx("h-4 w-4", value ? "text-accent" : "text-faint")} />
        <span className={cx("flex-1 truncate", !value && "text-muted")}>{value ? titleCase(value) : "Unknown / Not provided"}</span>
        <ChevronDown className="h-4 w-4 text-faint" />
      </button>
      <AnimatePresence>
        {open && (
          <motion.div initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }} transition={{ duration: 0.15 }}
            className="absolute z-30 mt-1.5 w-full overflow-hidden rounded-xl border border-line bg-surface shadow-lift">
            <div className="flex items-center gap-2 border-b border-line px-3">
              <Search className="h-3.5 w-3.5 text-faint" />
              <input ref={search} value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search anatomical site…"
                className="h-9 flex-1 bg-transparent text-sm outline-none placeholder:text-faint"
                onKeyDown={(e) => { if (e.key === "Enter" && filtered[0]) pick(filtered[0].options[0]); if (e.key === "Escape") setOpen(false); }} />
            </div>
            <ul role="listbox" className="max-h-72 overflow-y-auto p-1">
              <li>
                <button onClick={() => pick(null)} className="flex w-full items-center rounded-lg px-2.5 py-1.5 text-sm text-muted hover:bg-sunken">
                  <span className="flex-1 text-left">Unknown / Not provided</span>{!value && <Check className="h-3.5 w-3.5 text-accent" />}
                </button>
              </li>
              {filtered.map((g) => (
                <li key={g.label}>
                  <div className="label px-2.5 pb-1 pt-2.5">{g.label}</div>
                  {g.options.map((o) => (
                    <button key={o} role="option" aria-selected={value === o} onClick={() => pick(o)}
                      className={cx("flex w-full items-center rounded-lg px-2.5 py-1.5 text-sm hover:bg-sunken", value === o && "text-accent")}>
                      <span className="flex-1 text-left">{titleCase(o)}</span>{value === o && <Check className="h-3.5 w-3.5" />}
                    </button>
                  ))}
                </li>
              ))}
              {!filtered.length && <li className="px-3 py-4 text-center text-xs text-muted">No matching site</li>}
            </ul>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
