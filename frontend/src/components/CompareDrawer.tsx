import { motion } from "framer-motion";
import { Columns3, ArrowDownRight, ArrowUpRight, Minus, AlertTriangle } from "lucide-react";
import type { CompareResponse } from "../lib/api";
import { CLASS_TONE, cx, ms } from "../lib/format";
import { Drawer } from "./Drawer";
import { GateBar } from "./GateBar";
import { ModePill } from "./ModePill";

interface Props { open: boolean; onClose: () => void; data: CompareResponse | null; loading: boolean; error: string | null; preview: string | null }

export function CompareDrawer({ open, onClose, data, loading, error, preview }: Props) {
  const complete = data?.results.find((r) => r.mode === "complete");
  const ref = complete?.prediction.code;
  const base = data?.results.find((r) => r.mode === "image_only");
  const pOf = (r: CompareResponse["results"][number], code?: string) => r.probabilities.find((p) => p.code === code)?.probability ?? 0;
  const consistent = data ? new Set(data.results.map((r) => r.prediction.code)).size === 1 : false;

  return (
    <Drawer open={open} onClose={onClose} title="3-mode live comparison" subtitle="Same image · Image-only → Partial → Complete metadata"
      icon={<span className="flex h-9 w-9 items-center justify-center rounded-xl bg-accent-soft text-accent"><Columns3 className="h-[18px] w-[18px]" /></span>}>
      {error && <div className="mb-4 flex items-center gap-2 rounded-xl border border-danger/30 bg-danger/10 px-4 py-3 text-sm text-danger"><AlertTriangle className="h-4 w-4" />{error}</div>}
      <div className="mb-5 flex items-center gap-4">
        {preview && <img src={preview} alt="" className="h-16 w-16 rounded-xl border border-line object-cover" />}
        <p className="text-sm text-muted">
          The same lesion is passed through the model three times with progressively more clinical context. Watch the
          prediction confidence and the gate routing move as metadata becomes available.
          {data && <span className={cx("ml-1 font-medium", consistent ? "text-ok" : "text-warn")}>{consistent ? "Prediction is stable across all modes." : "Prediction changes with metadata."}</span>}
        </p>
      </div>
      <div className="grid gap-4 lg:grid-cols-3">
        {(loading || !data ? [0, 1, 2] : data.results).map((r, i) =>
          typeof r === "number" ? (
            <div key={i} className="card space-y-3 p-5"><div className="skeleton h-5 w-28" /><div className="skeleton h-8 w-40" /><div className="skeleton h-3 w-full" /><div className="skeleton h-24 w-full" /></div>
          ) : (
            <motion.div key={r.mode} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.07, duration: 0.25 }}
              className={cx("card p-5", r.mode === "complete" && "ring-1 ring-accent/30")}>
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold">{r.label}</span>
                <ModePill mode={r.effective_mode} count={r.active_count} />
              </div>
              <p className="mt-1 text-xs text-faint">{r.note}</p>
              <div className="mt-4 flex items-baseline gap-2">
                <span className="num rounded-md px-1.5 py-0.5 text-sm font-bold text-white" style={{ background: CLASS_TONE[r.prediction.code] }}>{r.prediction.code.toUpperCase()}</span>
                <span className="truncate text-sm font-medium">{r.prediction.name}</span>
              </div>
              <div className="num mt-2 text-3xl font-semibold tracking-tight">{(r.prediction.confidence * 100).toFixed(1)}<span className="text-base text-muted">%</span></div>
              {ref && base && (
                <div className="mt-1 flex items-center gap-1 text-xs text-muted">
                  {(() => {
                    const d = (pOf(r, ref) - pOf(base, ref)) * 100;
                    const Icon = Math.abs(d) < 0.05 ? Minus : d > 0 ? ArrowUpRight : ArrowDownRight;
                    return (<><Icon className={cx("h-3.5 w-3.5", d > 0.05 ? "text-ok" : d < -0.05 ? "text-danger" : "")} />
                      <span className="num">P({ref.toUpperCase()}) {(pOf(r, ref) * 100).toFixed(1)}% · {d >= 0 ? "+" : ""}{d.toFixed(1)} pts vs image-only</span></>);
                  })()}
                </div>
              )}
              <div className="mt-5">
                <div className="mb-1.5 flex justify-between text-[11px]"><span className="text-muted">Gate routing</span>
                  <span className="num text-faint">{r.image_weight === null ? "n/a" : `${(r.image_weight * 100).toFixed(0)}% img · ${((1 - r.image_weight) * 100).toFixed(0)}% meta`}</span></div>
                <GateBar iw={r.image_weight} />
              </div>
              <div className="mt-5 space-y-1.5">
                {[...r.probabilities].sort((a, b) => b.probability - a.probability).slice(0, 4).map((p) => (
                  <div key={p.code} className="flex items-center gap-2 text-xs">
                    <span className="num w-11 font-semibold" style={{ color: CLASS_TONE[p.code] }}>{p.code.toUpperCase()}</span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-sunken">
                      <motion.div className="h-full rounded-full" style={{ background: CLASS_TONE[p.code] }} initial={{ width: 0 }} animate={{ width: `${p.probability * 100}%` }} transition={{ duration: 0.5 }} />
                    </div>
                    <span className="num w-12 text-right text-muted">{(p.probability * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
              <div className="num mt-4 text-[11px] text-faint">{ms(r.inference_ms)}</div>
            </motion.div>
          ),
        )}
      </div>
    </Drawer>
  );
}
