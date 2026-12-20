import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, Columns3, Loader2, ScanLine, ServerCrash, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Colormap, type CompareResponse, type GradCamImages, type Health, type Metadata, type ModelInfo, type PredictResponse, type Sample, type Sex } from "./lib/api";
import { countFields } from "./lib/format";
import { ClinicalContext } from "./components/ClinicalContext";
import { CompareDrawer } from "./components/CompareDrawer";
import { Dropzone } from "./components/Dropzone";
import { EmptyState, ResultSkeleton } from "./components/EmptyState";
import { FusionAttribution } from "./components/FusionAttribution";
import { GradCamStudio } from "./components/GradCamStudio";
import { Header } from "./components/Header";
import { HeroPrediction } from "./components/HeroPrediction";
import { HistoryStrip, type HistoryItem } from "./components/HistoryStrip";
import { ModelCardDrawer } from "./components/ModelCardDrawer";
import { ProbabilityChart } from "./components/ProbabilityChart";
import { SampleStrip } from "./components/SampleStrip";
import { Telemetry } from "./components/Telemetry";

const EMPTY_META: Metadata = { age: null, sex: "unknown", localization: null };

interface ImageState { file: File; url: string; name: string; dims: [number, number] | null; sample: Sample | null }
interface Snapshot { image: ImageState; meta: Metadata; result: PredictResponse; cam: GradCamImages | null; target: string; pinned: boolean }

const readDims = (url: string) => new Promise<[number, number] | null>((res) => {
  const img = new Image();
  img.onload = () => res([img.naturalWidth, img.naturalHeight]);
  img.onerror = () => res(null);
  img.src = url;
});

export default function App() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [switching, setSwitching] = useState(false);
  const [samples, setSamples] = useState<Sample[]>([]);

  const [image, setImage] = useState<ImageState | null>(null);
  const [imageId, setImageId] = useState<string | null>(null);
  const [meta, setMeta] = useState<Metadata>(EMPTY_META);
  const [lastAge, setLastAge] = useState(50);

  const [result, setResult] = useState<PredictResponse | null>(null);
  const [resultFor, setResultFor] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [cam, setCam] = useState<GradCamImages | null>(null);
  const [target, setTarget] = useState<string>("");
  const [pinned, setPinned] = useState(false);
  const [colormap, setColormap] = useState<Colormap>("turbo");
  const [opacity, setOpacity] = useState(0.5);
  const [camLoading, setCamLoading] = useState(false);
  const [camMs, setCamMs] = useState<number | null>(null);
  const [camCached, setCamCached] = useState(false);

  const [toast, setToast] = useState<string | null>(null);
  const [history, setHistory] = useState<(HistoryItem & { snap: Snapshot })[]>([]);
  const [activeKey, setActiveKey] = useState<string | null>(null);

  const [compareOpen, setCompareOpen] = useState(false);
  const [compare, setCompare] = useState<CompareResponse | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [cardOpen, setCardOpen] = useState(false);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [infoLoading, setInfoLoading] = useState(false);

  const skipAuto = useRef(true);
  const reqSeq = useRef(0);
  const state = useRef({ image, imageId, meta, colormap, opacity, target, pinned });
  state.current = { image, imageId, meta, colormap, opacity, target, pinned };

  // ---------------------------------------------------------------- boot
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try { localStorage.setItem("dermafuse-theme", dark ? "dark" : "light"); } catch { /* private mode */ }
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", dark ? "#0B1120" : "#F8FAFC");
  }, [dark]);

  const loadHealth = useCallback(async () => {
    try { setHealth(await api.health()); setHealthError(null); } catch (e) { setHealthError((e as Error).message); }
  }, []);
  useEffect(() => {
    loadHealth();
    api.samples().then((r) => setSamples(r.samples)).catch(() => setSamples([]));
  }, [loadHealth]);
  useEffect(() => { if (!toast) return; const t = setTimeout(() => setToast(null), 5000); return () => clearTimeout(t); }, [toast]);

  // ---------------------------------------------------------------- analysis
  const analyze = useCallback(async (override?: { image?: ImageState; meta?: Metadata; imageId?: string | null; keepTarget?: boolean }) => {
    const s = state.current;
    const img = override?.image ?? s.image;
    if (!img) return;
    const m = override?.meta ?? s.meta;
    const iid = override && "imageId" in override ? override.imageId ?? null : s.imageId;
    const keep = override?.keepTarget ?? s.pinned;
    const seq = ++reqSeq.current;
    setLoading(true);
    try {
      const r = await api.predict({ file: img.file, imageId: iid, meta: m, colormap: s.colormap, target: keep ? s.target : null, alpha: s.opacity });
      if (seq !== reqSeq.current) return;
      setResult(r); setResultFor(img.file); setImageId(r.image_id);
      setCam(r.gradcam); setTarget(r.target_class); setCamMs(r.gradcam_ms); setCamCached(r.gradcam_cached);
      if (!keep) setPinned(false);
      const key = `${r.image_id}|${r.checkpoint}|${m.age}|${m.sex}|${m.localization}`;
      setActiveKey(key);
      setHistory((h) => [
        { key, thumb: img.url, code: r.prediction.code, confidence: r.prediction.confidence, label: `${img.name} · ${r.checkpoint}`, count: r.active_count,
          snap: { image: img, meta: m, result: r, cam: r.gradcam, target: r.target_class, pinned: keep } },
        ...h.filter((x) => x.key !== key),
      ].slice(0, 14));
    } catch (e) {
      if (seq === reqSeq.current) setToast((e as Error).message);
    } finally {
      if (seq === reqSeq.current) setLoading(false);
    }
  }, []);

  // Live re-analysis when the clinical context changes (debounced): the gate reacts in real time.
  useEffect(() => {
    if (skipAuto.current) { skipAuto.current = false; return; }
    if (!result || !image || resultFor !== image.file) return;
    const t = setTimeout(() => analyze(), 320);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta]);

  const refreshCam = useCallback(async (next: { target?: string; colormap?: Colormap }) => {
    const s = state.current;
    if (!s.image || !result) return;
    const t = next.target ?? s.target;
    const c = next.colormap ?? s.colormap;
    setCamLoading(true);
    try {
      const r = await api.gradcam({ file: s.image.file, imageId: s.imageId, meta: s.meta, colormap: c, target: t, alpha: s.opacity });
      setCam(r.gradcam); setTarget(r.target_class); setImageId(r.image_id); setCamMs(r.gradcam_ms); setCamCached(r.gradcam_cached);
    } catch (e) { setToast((e as Error).message); } finally { setCamLoading(false); }
  }, [result]);

  // ---------------------------------------------------------------- input handlers
  const setNewImage = async (file: File, sample: Sample | null = null) => {
    const url = URL.createObjectURL(file);
    const img: ImageState = { file, url, name: sample ? `${sample.image_id} (${(sample.dx ?? "").toUpperCase()})` : file.name, dims: await readDims(url), sample };
    setImage(img); setImageId(null); setPinned(false); setActiveKey(null);
    return img;
  };

  const onFile = async (f: File) => { await setNewImage(f); };

  const onSample = async (s: Sample) => {
    try {
      const blob = await (await fetch(s.url)).blob();
      const img = await setNewImage(new File([blob], s.filename, { type: blob.type || "image/jpeg" }), s);
      const sex: Sex = s.sex === "female" || s.sex === "male" ? s.sex : "unknown";
      const loc = s.localization && health?.localization_options.includes(s.localization) ? s.localization : null;
      const age = typeof s.age === "number" && s.age >= 1 && s.age <= 100 ? Math.round(s.age) : null;
      if (age !== null) setLastAge(age);
      const m: Metadata = { age, sex, localization: loc };
      skipAuto.current = true;
      setMeta(m);
      await analyze({ image: img, meta: m, imageId: null, keepTarget: false });
    } catch (e) { setToast(`Could not load sample: ${(e as Error).message}`); }
  };

  const onClear = () => { setImage(null); setImageId(null); setResult(null); setResultFor(null); setCam(null); setActiveKey(null); };

  const onSwitch = async (name: string) => {
    setSwitching(true);
    try {
      setHealth(await api.setCheckpoint(name));
      if (state.current.image) await analyze({ keepTarget: false });
      if (cardOpen) api.modelInfo().then(setInfo).catch(() => undefined);
    } catch (e) { setToast((e as Error).message); } finally { setSwitching(false); }
  };

  const openCompare = async () => {
    if (!image) return;
    setCompareOpen(true); setCompareLoading(true); setCompareError(null);
    try { setCompare(await api.compare({ file: image.file, imageId, meta })); } catch (e) { setCompareError((e as Error).message); } finally { setCompareLoading(false); }
  };
  const openCard = async () => {
    setCardOpen(true); setInfoLoading(true);
    try { setInfo(await api.modelInfo()); } catch (e) { setToast((e as Error).message); } finally { setInfoLoading(false); }
  };
  const restore = (key: string) => {
    const h = history.find((x) => x.key === key);
    if (!h) return;
    const s = h.snap;
    skipAuto.current = true;
    reqSeq.current++;
    setImage(s.image); setImageId(s.result.image_id); setMeta(s.meta); setResult(s.result); setResultFor(s.image.file);
    setCam(s.cam); setTarget(s.target); setPinned(s.pinned); setActiveKey(key); setLoading(false);
  };

  const pickTarget = (code: string) => { setPinned(true); setTarget(code); refreshCam({ target: code }); };
  const pickColormap = (c: Colormap) => { setColormap(c); refreshCam({ colormap: c }); };

  const showSkeleton = loading && (!result || resultFor !== image?.file);
  const showResult = result && image && resultFor === image.file;
  const n = countFields(meta);
  const modelReady = Boolean(health?.model_loaded);

  return (
    <div className="flex min-h-screen flex-col">
      <Header health={health} switching={switching} dark={dark} onToggleTheme={() => setDark((d) => !d)} onSwitch={onSwitch} onOpenModelCard={openCard} />
      <AnimatePresence>{loading && <motion.div className="fixed left-0 right-0 top-14 z-40 h-0.5 origin-left bg-accent" initial={{ scaleX: 0 }} animate={{ scaleX: 0.85 }} exit={{ scaleX: 1, opacity: 0 }} transition={{ duration: 0.9 }} />}</AnimatePresence>

      <main className="mx-auto grid w-full max-w-[1480px] flex-1 gap-6 px-4 py-6 lg:grid-cols-[400px_minmax(0,1fr)] lg:px-6">
        {/* ---------------- Input Studio ---------------- */}
        <aside className="flex flex-col gap-4 lg:sticky lg:top-[72px] lg:max-h-[calc(100vh-88px)] lg:self-start lg:overflow-y-auto lg:pr-1">
          <section className="card space-y-4 p-4">
            <div className="flex items-center gap-2"><ScanLine className="h-4 w-4 text-accent" /><h3 className="text-sm font-semibold">Dermoscopic image</h3></div>
            <Dropzone previewUrl={image?.url ?? null} fileName={image?.name ?? null} dims={image?.dims ?? null} onFile={onFile} onClear={onClear} onError={setToast} />
            <SampleStrip samples={samples} activeFile={image?.sample?.filename ?? null} busy={loading || !modelReady} onPick={onSample} />
          </section>

          <ClinicalContext meta={meta} lastAge={lastAge} siteGroups={health?.site_groups ?? []} onChange={setMeta} onLastAge={setLastAge} />

          <div className="space-y-2 relative z-20 lg:sticky lg:bottom-0 lg:-mt-2 lg:bg-gradient-to-t lg:from-canvas lg:from-80% lg:to-canvas/0 lg:pb-1 lg:pt-5">
            <button className="btn-primary w-full" disabled={!image || loading || !modelReady} onClick={() => analyze({ keepTarget: false })}>
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ScanLine className="h-4 w-4" />}
              {loading ? "Analyzing…" : "Analyze Lesion"}
            </button>
            <button className="btn-secondary w-full" disabled={!image || !modelReady} onClick={openCompare}>
              <Columns3 className="h-4 w-4" /> Compare All 3 Modes
            </button>
            <p className="num text-center text-[11px] text-faint">{n}/3 clinical fields · changes re-analyze live</p>
          </div>
        </aside>

        {/* ---------------- Diagnostic Intelligence ---------------- */}
        <div className="min-w-0 space-y-4">
          {(healthError || (health && !modelReady)) && (
            <div className="card flex items-start gap-3 border-warn/40 p-4">
              <ServerCrash className="mt-0.5 h-5 w-5 shrink-0 text-warn" />
              <div className="text-sm">
                <div className="font-semibold">{healthError ? "Server not reachable" : "No model loaded"}</div>
                <div className="mt-0.5 text-muted">{healthError ?? health?.error}</div>
                <button className="btn-ghost mt-2 h-8 border border-line px-2.5 text-xs" onClick={loadHealth}>Retry</button>
              </div>
            </div>
          )}

          {showSkeleton ? <ResultSkeleton /> : showResult ? (
            <motion.div className={`space-y-4 transition-opacity duration-200 ${loading ? "opacity-70" : ""}`} initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
              <HeroPrediction result={result} sample={image.sample} />
              <FusionAttribution result={result} />
              <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
                {cam && (
                  <GradCamStudio images={cam} probabilities={result.probabilities} top={result.prediction.code} target={target}
                    colormap={colormap} opacity={opacity} loading={camLoading} onTarget={pickTarget} onColormap={pickColormap} onOpacity={setOpacity} />
                )}
                <ProbabilityChart probabilities={result.probabilities} top={result.prediction.code} target={target} onSelect={pickTarget} />
              </div>
              <Telemetry result={result} health={health} camMs={camMs} camCached={camCached} />
            </motion.div>
          ) : <EmptyState />}

          <HistoryStrip items={history} activeKey={activeKey} onPick={restore} />
        </div>
      </main>

      <footer className="border-t border-line bg-surface/60">
        <div className="mx-auto flex max-w-[1480px] flex-col gap-1 px-4 py-4 text-[11px] leading-relaxed text-faint sm:flex-row sm:items-center sm:justify-between lg:px-6">
          <span><AlertTriangle className="mr-1 inline h-3 w-3 text-warn" />Academic research & educational demonstration only — not a medical device and not for clinical diagnosis or treatment decisions. Consult a qualified dermatologist.</span>
          <span className="num shrink-0">DermaFuse AI · HAM10000 · B.Tech final-year project</span>
        </div>
      </footer>

      <CompareDrawer open={compareOpen} onClose={() => setCompareOpen(false)} data={compare} loading={compareLoading} error={compareError} preview={image?.url ?? null} />
      <ModelCardDrawer open={cardOpen} onClose={() => setCardOpen(false)} info={info} loading={infoLoading} health={health} />

      <AnimatePresence>
        {toast && (
          <motion.div role="alert" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 12 }} transition={{ duration: 0.18 }}
            className="fixed bottom-5 right-5 z-[60] flex max-w-md items-start gap-3 rounded-xl border border-danger/30 bg-surface px-4 py-3 text-sm shadow-lift">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-danger" /><span className="flex-1">{toast}</span>
            <button onClick={() => setToast(null)} aria-label="Dismiss" className="text-faint hover:text-ink"><X className="h-4 w-4" /></button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
