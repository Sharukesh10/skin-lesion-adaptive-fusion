import { FlaskConical } from "lucide-react";
import type { Sample } from "../lib/api";
import { CLASS_TONE, cx } from "../lib/format";

export function SampleStrip({ samples, activeFile, busy, onPick }: { samples: Sample[]; activeFile: string | null; busy: boolean; onPick: (s: Sample) => void }) {
  if (!samples.length) return null;
  return (
    <div>
      <div className="mb-2 flex items-center gap-1.5">
        <FlaskConical className="h-3.5 w-3.5 text-accent" />
        <span className="label">One-click demo samples · unseen test lesions</span>
      </div>
      <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-7 lg:grid-cols-4 xl:grid-cols-7">
        {samples.map((s) => (
          <button key={s.filename} disabled={busy} onClick={() => onPick(s)}
            title={`${s.name ?? s.filename}${s.age != null ? ` · ${s.age} y` : ""}${s.sex ? ` · ${s.sex}` : ""}${s.localization ? ` · ${s.localization}` : ""}`}
            className={cx("group relative overflow-hidden rounded-xl border bg-surface transition-all duration-150 hover:-translate-y-0.5 hover:shadow-lift disabled:opacity-60",
              activeFile === s.filename ? "border-accent ring-2 ring-accent/25" : "border-line")}>
            <img src={s.thumb_url} alt={s.dx ?? s.filename} loading="lazy" className="aspect-square w-full object-cover" />
            <span className="num absolute inset-x-1 bottom-1 rounded-md bg-slate-950/65 py-0.5 text-center text-[10px] font-semibold uppercase tracking-wide text-white backdrop-blur"
              style={{ boxShadow: `inset 0 -2px 0 ${CLASS_TONE[s.dx ?? ""] ?? "transparent"}` }}>
              {s.dx ?? "?"}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
