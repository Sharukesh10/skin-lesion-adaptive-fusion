import { motion, AnimatePresence } from "framer-motion";
import { ImagePlus, RefreshCw, X, Info } from "lucide-react";
import { useRef, useState, type DragEvent } from "react";
import { cx } from "../lib/format";

interface Props {
  previewUrl: string | null;
  fileName: string | null;
  dims: [number, number] | null;
  onFile: (f: File) => void;
  onClear: () => void;
  onError: (msg: string) => void;
}
const ACCEPT = ["image/jpeg", "image/png"];
const MAX_MB = 20;

export function Dropzone({ previewUrl, fileName, dims, onFile, onClear, onError }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  const take = (f: File | undefined) => {
    if (!f) return;
    if (!ACCEPT.includes(f.type) && !/\.(jpe?g|png)$/i.test(f.name)) return onError("Please choose a JPG or PNG dermoscopic image.");
    if (f.size > MAX_MB * 1024 * 1024) return onError(`That file is over ${MAX_MB} MB.`);
    onFile(f);
  };
  const onDrop = (e: DragEvent) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files?.[0]); };

  return (
    <div>
      <input ref={input} type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" className="hidden"
        onChange={(e) => { take(e.target.files?.[0]); e.target.value = ""; }} />
      <motion.div
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        animate={{ scale: over ? 1.01 : 1 }}
        transition={{ duration: 0.15 }}
        className={cx(
          "group relative overflow-hidden rounded-2xl border transition-[box-shadow,border-color] duration-200",
          previewUrl ? "border-line bg-sunken" : "border-dashed border-line bg-surface hover:border-accent/50",
          over && "border-accent shadow-[0_0_0_4px_rgb(var(--accent)/0.15)]",
        )}
      >
        <AnimatePresence mode="wait" initial={false}>
          {previewUrl ? (
            <motion.div key={previewUrl} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.18 }} className="relative">
              <img src={previewUrl} alt="Selected lesion" className="aspect-[16/10] w-full object-cover" />
              <div className="absolute inset-x-0 bottom-0 flex items-center gap-2 bg-gradient-to-t from-slate-950/70 to-transparent px-3 pb-2.5 pt-8 text-white">
                <span className="min-w-0 flex-1 truncate text-xs font-medium">{fileName}</span>
                {dims && <span className="num rounded bg-white/15 px-1.5 py-0.5 text-[10px]">{dims[0]}×{dims[1]}</span>}
              </div>
              <div className="absolute right-2 top-2 flex gap-1.5 opacity-90">
                <button className="btn h-8 rounded-lg bg-slate-950/55 px-2.5 text-xs text-white backdrop-blur hover:bg-slate-950/75" onClick={() => input.current?.click()}>
                  <RefreshCw className="h-3.5 w-3.5" /> Replace
                </button>
                <button className="btn h-8 w-8 rounded-lg bg-slate-950/55 px-0 text-white backdrop-blur hover:bg-slate-950/75" onClick={onClear} aria-label="Clear image">
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </motion.div>
          ) : (
            <motion.button key="empty" type="button" onClick={() => input.current?.click()}
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="flex aspect-[16/10] w-full flex-col items-center justify-center gap-3 px-6 text-center">
              <span className={cx("flex h-12 w-12 items-center justify-center rounded-2xl bg-accent-soft text-accent transition-transform duration-200",
                over ? "scale-110" : "group-hover:scale-105")}>
                <ImagePlus className="h-6 w-6" />
              </span>
              <span className="text-sm font-medium">{over ? "Drop to load the image" : "Drop a dermoscopic image"}</span>
              <span className="text-xs text-muted">or <span className="font-medium text-accent">browse files</span> · JPG / PNG · up to {MAX_MB} MB</span>
            </motion.button>
          )}
        </AnimatePresence>
      </motion.div>
      <p className="mt-2 flex items-start gap-1.5 text-[11px] leading-snug text-faint">
        <Info className="mt-px h-3 w-3 shrink-0" />
        Trained on HAM10000 dermoscopic close-ups (not standard phone photos).
      </p>
    </div>
  );
}
