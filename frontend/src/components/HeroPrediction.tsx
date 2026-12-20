import { motion } from "framer-motion";
import { CheckCircle2, XCircle, ShieldAlert } from "lucide-react";
import type { PredictResponse, Sample } from "../lib/api";
import { CLASS_TONE } from "../lib/format";
import { ConfidenceRing } from "./ConfidenceRing";

export function HeroPrediction({ result, sample }: { result: PredictResponse; sample: Sample | null }) {
  const p = result.prediction;
  const tone = CLASS_TONE[p.code] ?? "rgb(var(--accent))";
  const gt = sample?.dx ?? null;
  const match = gt !== null && gt === p.code;
  const runner = [...result.probabilities].sort((a, b) => b.probability - a.probability)[1];
  return (
    <motion.section key={result.image_id + result.checkpoint} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
      className="card relative overflow-hidden p-6">
      <div className="pointer-events-none absolute -right-24 -top-24 h-64 w-64 rounded-full opacity-[0.08] blur-2xl" style={{ background: tone }} />
      <div className="flex flex-col gap-6 sm:flex-row sm:items-center">
        <ConfidenceRing value={p.confidence} color={tone} />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="label">Top prediction</span>
            <span className="inline-flex items-center gap-1 rounded-full border border-warn/30 bg-warn/10 px-2 py-0.5 text-[10px] font-semibold text-warn">
              <ShieldAlert className="h-3 w-3" /> Research Demo · Non-Clinical
            </span>
            {gt && (
              <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${match ? "border-ok/30 bg-ok/10 text-ok" : "border-danger/30 bg-danger/10 text-danger"}`}>
                {match ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                <span className="num">Ground Truth: {gt.toUpperCase()}</span> {match ? "Match" : "Mismatch"}
              </span>
            )}
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <h2 className="text-[28px] font-semibold leading-tight tracking-tight">{p.name}</h2>
            <span className="num rounded-lg px-2 py-1 text-sm font-semibold text-white" style={{ background: tone }}>{p.code.toUpperCase()}</span>
          </div>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted">{p.description}</p>
          {runner && (
            <p className="mt-3 text-xs text-faint">
              Runner-up: <span className="num font-medium text-muted">{runner.code.toUpperCase()}</span> {runner.name} ·{" "}
              <span className="num">{(runner.probability * 100).toFixed(1)}%</span>
            </p>
          )}
        </div>
      </div>
    </motion.section>
  );
}
