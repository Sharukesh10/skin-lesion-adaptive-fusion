import { motion } from "framer-motion";
import { ImageUp, ClipboardList, ScanSearch, ChevronRight } from "lucide-react";

const STEPS = [
  { icon: ImageUp, title: "Upload dermoscopic image", body: "Drop a JPG/PNG or pick a demo sample." },
  { icon: ClipboardList, title: "Add optional metadata", body: "Age, sex, site — any subset, or none." },
  { icon: ScanSearch, title: "Inspect prediction & Grad-CAM", body: "See the class, the gate routing and the evidence." },
];

export function EmptyState() {
  return (
    <div className="card flex min-h-[520px] flex-col items-center justify-center px-6 py-14 text-center">
      <h2 className="text-xl font-semibold tracking-tight">Diagnostic Intelligence & Explainability Studio</h2>
      <p className="mt-2 max-w-md text-sm text-muted">One EfficientNet-B0 fused with clinical context through a learnable gate — robust to complete, partial or missing metadata.</p>
      <div className="mt-10 flex flex-col items-stretch gap-3 md:flex-row md:items-center">
        {STEPS.map((s, i) => (
          <div key={s.title} className="flex items-center gap-3">
            <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.06 * i, duration: 0.25 }}
              className="flex w-64 items-start gap-3 self-stretch rounded-2xl border border-line bg-canvas p-4 text-left md:h-[168px] md:w-56 md:flex-col">
              <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-accent-soft text-accent"><s.icon className="h-[18px] w-[18px]" /></span>
              <div>
                <div className="num text-[10px] font-semibold text-faint">STEP {i + 1}</div>
                <div className="text-sm font-medium">{s.title}</div>
                <div className="mt-0.5 text-xs text-muted">{s.body}</div>
              </div>
            </motion.div>
            {i < STEPS.length - 1 && <ChevronRight className="hidden h-4 w-4 shrink-0 text-faint md:block" />}
          </div>
        ))}
      </div>
    </div>
  );
}

export function ResultSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Analyzing">
      <div className="card flex gap-6 p-6">
        <div className="skeleton h-[132px] w-[132px] rounded-full" />
        <div className="flex-1 space-y-3 pt-2">
          <div className="skeleton h-4 w-24" /><div className="skeleton h-7 w-2/3" /><div className="skeleton h-3 w-full" /><div className="skeleton h-3 w-4/5" />
        </div>
      </div>
      <div className="card space-y-3 p-5"><div className="skeleton h-4 w-48" /><div className="skeleton h-8 w-full" /></div>
      <div className="grid gap-4 xl:grid-cols-[1.15fr_1fr]">
        <div className="card p-5"><div className="skeleton aspect-square w-full" /></div>
        <div className="card space-y-3 p-5">{Array.from({ length: 7 }).map((_, i) => <div key={i} className="skeleton h-6 w-full" />)}</div>
      </div>
    </div>
  );
}
