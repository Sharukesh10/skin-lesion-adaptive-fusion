import { AnimatePresence, motion } from "framer-motion";
import { Crosshair, Loader2, MoveHorizontal, ScanEye } from "lucide-react";
import { useCallback, useRef, useState, type PointerEvent } from "react";
import type { ClassProbability, Colormap, GradCamImages } from "../lib/api";
import { CLASS_TONE, cx } from "../lib/format";

type View = "original" | "heatmap" | "overlay" | "split";
const VIEWS: { v: View; label: string }[] = [
  { v: "original", label: "Original" }, { v: "heatmap", label: "Heatmap" }, { v: "overlay", label: "Overlay" }, { v: "split", label: "Split Compare" },
];
const MAPS: Colormap[] = ["turbo", "inferno", "jet"];
const MAP_CSS: Record<Colormap, string> = {
  turbo: "linear-gradient(90deg,#30123b,#4686fb,#1ae4b6,#a2fc3c,#faba39,#e4460a,#7a0403)",
  inferno: "linear-gradient(90deg,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4)",
  jet: "linear-gradient(90deg,#00007f,#0000ff,#00ffff,#7fff7f,#ffff00,#ff0000,#7f0000)",
};

interface Props {
  images: GradCamImages;
  probabilities: ClassProbability[];
  top: string;
  target: string;
  colormap: Colormap;
  opacity: number;
  loading: boolean;
  onTarget: (c: string) => void;
  onColormap: (c: Colormap) => void;
  onOpacity: (o: number) => void;
}

export function GradCamStudio(p: Props) {
  const [view, setView] = useState<View>("overlay");
  const [split, setSplit] = useState(50);
  const box = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);
  const move = useCallback((e: PointerEvent) => {
    if (!dragging.current || !box.current) return;
    const r = box.current.getBoundingClientRect();
    setSplit(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100)));
  }, []);
  const prob = (c: string) => p.probabilities.find((x) => x.code === c)?.probability ?? 0;

  const Heat = ({ clip }: { clip?: string }) => (
    <img src={p.images.heatmap} alt="" draggable={false} className="absolute inset-0 h-full w-full"
      style={{ opacity: p.opacity, clipPath: clip, transition: "opacity 120ms ease-out" }} />
  );

  return (
    <section className="card p-5">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <ScanEye className="h-4 w-4 text-accent" />
        <h3 className="text-sm font-semibold">Grad-CAM explainability studio</h3>
        {p.loading && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
        <span className="ml-auto text-[11px] text-faint">final conv block · gradients through the fusion head</span>
      </div>

      <div className="seg mb-3">
        {VIEWS.map((v) => (
          <button key={v.v} data-active={view === v.v} className="seg-btn whitespace-nowrap px-2 text-xs sm:text-[13px]" onClick={() => setView(v.v)}>
            {view === v.v && <motion.span layoutId="cam-view" className="absolute inset-0 -z-10 rounded-lg border border-line bg-surface shadow-card" transition={{ duration: 0.22 }} />}
            {v.label}
          </button>
        ))}
      </div>

      <div ref={box} className={cx("relative mx-auto aspect-square w-full max-w-[560px] select-none overflow-hidden rounded-xl border border-line bg-slate-950", view === "split" && "cursor-ew-resize")}
        onPointerDown={(e) => { if (view !== "split") return; dragging.current = true; (e.target as Element).setPointerCapture?.(e.pointerId); move(e); }}
        onPointerMove={move} onPointerUp={() => { dragging.current = false; }}>
        <AnimatePresence mode="wait" initial={false}>
          <motion.div key={view} className="absolute inset-0" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
            {view === "heatmap" ? (
              <img src={p.images.heatmap} alt="Grad-CAM heatmap" draggable={false} className="h-full w-full" />
            ) : (
              <>
                <img src={p.images.original} alt="Model input" draggable={false} className="absolute inset-0 h-full w-full" />
                {view === "overlay" && <Heat />}
                {view === "split" && (
                  <>
                    <Heat clip={`inset(0 0 0 ${split}%)`} />
                    <div className="absolute inset-y-0 w-0.5 bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.25)]" style={{ left: `${split}%` }}>
                      <div className="absolute top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-white text-slate-900 shadow-lift">
                        <MoveHorizontal className="h-4 w-4" />
                      </div>
                    </div>
                    <span className="absolute left-2 top-2 rounded bg-slate-950/60 px-1.5 py-0.5 text-[10px] font-semibold text-white">ORIGINAL</span>
                    <span className="absolute right-2 top-2 rounded bg-slate-950/60 px-1.5 py-0.5 text-[10px] font-semibold text-white">GRAD-CAM</span>
                  </>
                )}
              </>
            )}
          </motion.div>
        </AnimatePresence>
        <span className="num absolute bottom-2 left-2 rounded-md bg-slate-950/65 px-2 py-1 text-[11px] font-semibold text-white backdrop-blur">
          explaining {p.target.toUpperCase()} · {(prob(p.target) * 100).toFixed(1)}%
        </span>
      </div>

      <div className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-1 2xl:grid-cols-2">
        <div>
          <div className="mb-1.5 flex justify-between text-xs"><span className="font-medium text-muted">Overlay opacity</span><span className="num text-faint">{Math.round(p.opacity * 100)}%</span></div>
          <input type="range" min={0} max={1} step={0.05} value={p.opacity} onChange={(e) => p.onOpacity(Number(e.target.value))} className="w-full" aria-label="Overlay opacity" />
        </div>
        <div>
          <span className="mb-1.5 block text-xs font-medium text-muted">Colormap</span>
          <div className="flex gap-1.5">
            {MAPS.map((m) => (
              <button key={m} onClick={() => p.onColormap(m)}
                className={cx("flex-1 rounded-lg border px-2 py-1.5 text-xs font-medium capitalize transition-colors", p.colormap === m ? "border-accent text-ink ring-2 ring-accent/20" : "border-line text-muted hover:bg-sunken")}>
                <span className="mb-1 block h-1.5 rounded-full" style={{ background: MAP_CSS[m] }} />{m}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="mt-4">
        <div className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-muted"><Crosshair className="h-3.5 w-3.5" />Target class — why this class?</div>
        <div className="flex flex-wrap gap-1.5">
          {[...p.probabilities].sort((a, b) => b.probability - a.probability).map((c) => (
            <button key={c.code} onClick={() => p.onTarget(c.code)} title={c.name}
              className={cx("num inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-xs font-semibold transition-colors",
                p.target === c.code ? "border-ink bg-ink text-canvas" : "border-line text-muted hover:bg-sunken")}>
              <span className="h-1.5 w-1.5 rounded-full" style={{ background: CLASS_TONE[c.code] }} />
              {c.code.toUpperCase()}<span className="font-normal opacity-70">{(c.probability * 100).toFixed(1)}</span>
              {c.code === p.top && <span className="text-[9px] opacity-70">TOP</span>}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
