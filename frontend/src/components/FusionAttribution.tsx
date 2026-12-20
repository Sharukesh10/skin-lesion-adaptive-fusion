import { motion } from "framer-motion";
import { GitMerge, ImageIcon, ClipboardList } from "lucide-react";
import type { PredictResponse } from "../lib/api";
import { ModePill } from "./ModePill";

export function FusionAttribution({ result }: { result: PredictResponse }) {
  const iw = result.image_weight;
  const ease = [0.22, 1, 0.36, 1] as const;
  return (
    <section className="card p-5">
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <GitMerge className="h-4 w-4 text-accent" />
        <h3 className="text-sm font-semibold">Adaptive fusion attribution</h3>
        <span className="text-xs text-faint">learned gate g vs 1 − g</span>
        <span className="ml-auto"><ModePill mode={result.input_mode} count={result.active_count} /></span>
      </div>
      {iw === null ? (
        <div className="rounded-xl border border-dashed border-line bg-sunken px-4 py-5 text-sm text-muted">{result.gate_explanation}</div>
      ) : (
        <>
          <div className="flex h-11 overflow-hidden rounded-xl border border-line bg-sunken">
            <motion.div className="flex items-center gap-2 overflow-hidden whitespace-nowrap bg-accent px-3 text-white dark:text-slate-900"
              initial={false} animate={{ width: `${iw * 100}%` }} transition={{ duration: 0.5, ease }}>
              <ImageIcon className="h-4 w-4 shrink-0" />{iw > 0.18 && <span className="text-sm font-semibold">Image <span className="num">{(iw * 100).toFixed(1)}%</span></span>}
            </motion.div>
            <motion.div className="flex items-center justify-end gap-2 overflow-hidden whitespace-nowrap bg-meta px-3 text-white dark:text-slate-900"
              initial={false} animate={{ width: `${(1 - iw) * 100}%` }} transition={{ duration: 0.5, ease }}>
              {1 - iw > 0.18 && <span className="text-sm font-semibold">Metadata <span className="num">{((1 - iw) * 100).toFixed(1)}%</span></span>}
              {1 - iw > 0.04 && <ClipboardList className="h-4 w-4 shrink-0" />}
            </motion.div>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-1 text-xs">
            <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-sm bg-accent" />Image branch <span className="num font-semibold">g = {iw.toFixed(3)}</span></span>
            <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-sm bg-meta" />Clinical metadata <span className="num font-semibold">1 − g = {(1 - iw).toFixed(3)}</span></span>
            <span className="num text-faint">
              fields: {(["age", "sex", "localization"] as const).map((k) => (result.active_fields[k] ? k : null)).filter(Boolean).join(" · ") || "none"}
            </span>
          </div>
          <p className="mt-3 text-sm leading-relaxed text-muted">{result.gate_explanation}</p>
        </>
      )}
    </section>
  );
}
