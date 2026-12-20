import { motion } from "framer-motion";
import { Stethoscope } from "lucide-react";
import type { Metadata, Sex, SiteGroup } from "../lib/api";
import { countFields, cx, modeOf } from "../lib/format";
import { ModePill } from "./ModePill";
import { SitePicker } from "./SitePicker";

interface Props {
  meta: Metadata;
  lastAge: number;
  siteGroups: SiteGroup[];
  onChange: (m: Metadata) => void;
  onLastAge: (a: number) => void;
}
const SEXES: { v: Sex; label: string }[] = [{ v: "unknown", label: "Unknown" }, { v: "female", label: "Female" }, { v: "male", label: "Male" }];

export function ClinicalContext({ meta, lastAge, siteGroups, onChange, onLastAge }: Props) {
  const n = countFields(meta);
  const ageUnknown = meta.age === null;
  const setAge = (a: number) => { const v = Math.max(1, Math.min(100, Math.round(a || 1))); onLastAge(v); onChange({ ...meta, age: v }); };

  return (
    <section className="card p-4">
      <div className="mb-4 flex items-center gap-2">
        <Stethoscope className="h-4 w-4 text-accent" />
        <h3 className="text-sm font-semibold">Patient clinical context</h3>
        <span className="ml-auto"><ModePill mode={modeOf(n)} count={n} /></span>
      </div>

      <div className="space-y-4">
        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-xs font-medium text-muted">Age</span>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-muted">
              <input type="checkbox" className="h-3.5 w-3.5 rounded accent-[rgb(var(--accent))]" checked={ageUnknown}
                onChange={(e) => onChange({ ...meta, age: e.target.checked ? null : lastAge })} />
              Unknown / Not provided
            </label>
          </div>
          <div className={cx("flex items-center gap-3 transition-opacity duration-150", ageUnknown && "pointer-events-none opacity-40")}>
            <input type="range" min={1} max={100} value={meta.age ?? lastAge} onChange={(e) => setAge(Number(e.target.value))}
              className="h-1.5 flex-1 cursor-pointer" aria-label="Age slider" disabled={ageUnknown} />
            <div className="flex h-9 items-center rounded-lg border border-line bg-surface pr-2">
              <input type="number" min={1} max={100} value={meta.age ?? lastAge} disabled={ageUnknown}
                onChange={(e) => setAge(Number(e.target.value))}
                className="num h-full w-12 bg-transparent text-right text-sm outline-none" aria-label="Age in years" />
              <span className="ml-1 text-xs text-faint">yrs</span>
            </div>
          </div>
        </div>

        <div>
          <span className="mb-1.5 block text-xs font-medium text-muted">Sex</span>
          <div className="seg" role="radiogroup" aria-label="Sex">
            {SEXES.map((s) => (
              <button key={s.v} role="radio" aria-checked={meta.sex === s.v} data-active={meta.sex === s.v}
                className="seg-btn" onClick={() => onChange({ ...meta, sex: s.v })}>
                {meta.sex === s.v && (
                  <motion.span layoutId="sex-seg" className="absolute inset-0 -z-10 rounded-lg border border-line bg-surface shadow-card"
                    transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }} />
                )}
                {s.label}
              </button>
            ))}
          </div>
        </div>

        <div>
          <span className="mb-1.5 block text-xs font-medium text-muted">Anatomical site</span>
          <SitePicker groups={siteGroups} value={meta.localization} onChange={(v) => onChange({ ...meta, localization: v })} />
        </div>
      </div>
    </section>
  );
}
