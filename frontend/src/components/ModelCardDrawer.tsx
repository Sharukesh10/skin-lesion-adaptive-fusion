import { BookOpenText, FileWarning, Gauge, ShieldCheck, Split, Table2, Zap, Trophy } from "lucide-react";
import type { ReactNode } from "react";
import { Bar, BarChart, Cell, LabelList, ReferenceLine, ResponsiveContainer, XAxis, YAxis } from "recharts";
import type { Benchmark, Health, ModelInfo, Row } from "../lib/api";
import { cx } from "../lib/format";
import { Drawer } from "./Drawer";

interface Props { open: boolean; onClose: () => void; info: ModelInfo | null; loading: boolean; health: Health | null }

const REGIMES: [string, string][] = [
  ["full", "Full"], ["partial_age_only", "Age only"], ["partial_no_age", "No age"], ["partial_no_sex", "No sex"], ["partial_no_loc", "No site"], ["none", "Image-only"],
];
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const pctS = (v: unknown, d = 2) => (num(v) === null ? "—" : `${(num(v)! * 100).toFixed(d)}%`);
const f4 = (v: unknown) => (num(v) === null ? "—" : num(v)!.toFixed(4));

function Section({ icon, title, hint, children }: { icon: ReactNode; title: string; hint?: string; children: ReactNode }) {
  return (
    <section className="mb-8">
      <div className="mb-3 flex items-center gap-2">{icon}<h3 className="text-sm font-semibold">{title}</h3>{hint && <span className="text-xs text-faint">{hint}</span>}</div>
      {children}
    </section>
  );
}
function Missing({ file }: { file: string }) {
  return (
    <div className="flex items-center gap-2 rounded-xl border border-dashed border-line bg-sunken px-4 py-4 text-sm text-muted">
      <FileWarning className="h-4 w-4 text-warn" /> Not found: <code className="num text-xs">artifacts/results/{file}</code> — run <code className="num text-xs">python scripts/run_ablations.py</code>.
    </div>
  );
}

function bestBy(rows: Row[], key: string, lower = false): string | null {
  let best: Row | null = null;
  for (const r of rows) {
    const v = num(r[key]);
    if (v === null) continue;
    if (!best || (lower ? v < (num(best[key]) as number) : v > (num(best[key]) as number))) best = r;
  }
  return best ? String(best.run) : null;
}

const TONE: Record<string, string> = { accent: "text-accent", meta: "text-meta", ok: "text-ok" };
function Kpi({ label, value, run, tone = "accent" }: { label: string; value: string; run: string | null; tone?: "accent" | "meta" | "ok" }) {
  return (
    <div className="card p-4">
      <div className="label">{label}</div>
      <div className={`num mt-1 text-2xl font-semibold tracking-tight ${TONE[tone]}`}>{value}</div>
      <div className="num mt-1 truncate text-[11px] text-muted">{run ?? "—"}</div>
    </div>
  );
}

function AblationTable({ rows, selected }: { rows: Row[]; selected: string | null }) {
  const cols: { k: string; label: string; fmt: (v: unknown) => string; lower?: boolean }[] = [
    { k: "val_macro_f1", label: "Val F1", fmt: f4 },
    { k: "accuracy", label: "Acc", fmt: pctS },
    { k: "balanced_accuracy", label: "Bal-Acc", fmt: pctS },
    { k: "macro_f1", label: "Macro-F1", fmt: f4 },
    { k: "weighted_f1", label: "W-F1", fmt: f4 },
    { k: "macro_auc_ovr", label: "AUC", fmt: f4 },
    { k: "mel_recall", label: "MEL rec.", fmt: pctS },
    { k: "mel_nv_error", label: "MEL↔NV err", fmt: pctS, lower: true },
    { k: "bkl_nv_error", label: "BKL↔NV err", fmt: pctS, lower: true },
  ].filter((c) => rows.some((r) => c.k in r));
  const best = Object.fromEntries(cols.map((c) => [c.k, bestBy(rows, c.k, c.lower)]));
  return (
    <div className="overflow-x-auto rounded-xl border border-line bg-surface">
      <table className="w-full text-xs">
        <thead className="bg-sunken text-left">
          <tr>
            <th className="px-3 py-2.5 font-semibold text-muted">Run</th>
            {"masking" in (rows[0] ?? {}) && <th className="px-2 py-2.5 font-semibold text-muted">Mask</th>}
            {cols.map((c) => <th key={c.k} className="whitespace-nowrap px-3 py-2.5 text-right font-semibold text-muted">{c.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const run = String(r.run);
            const adaptive = String(r.fusion ?? run).includes("adaptive");
            return (
              <tr key={run} className={cx("border-t border-line", adaptive && "bg-accent/[0.04]")}>
                <td className="whitespace-nowrap px-3 py-2">
                  <span className={cx("num", adaptive && "font-semibold text-accent")}>{run}</span>
                  {run === selected && <span className="ml-1.5 rounded bg-accent px-1 py-px text-[9px] font-bold text-white dark:text-slate-900">BEST_ADAPTIVE</span>}
                </td>
                {"masking" in r && <td className="px-2 py-2 text-muted">{String(r.masking ?? "")}</td>}
                {cols.map((c) => (
                  <td key={c.k} className={cx("num whitespace-nowrap px-3 py-2 text-right", best[c.k] === run ? "font-bold text-ink" : "text-muted")}>
                    {c.fmt(r[c.k])}{best[c.k] === run && <span className="ml-0.5 text-accent">▲</span>}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Robustness({ rows, selected, imageOnlyRef }: { rows: Row[]; selected: string | null; imageOnlyRef: { run: string; f1: number } | null }) {
  const focus = rows.find((r) => r.run === selected) ?? rows.find((r) => String(r.run).includes("adaptive")) ?? rows[0];
  const data = REGIMES.filter(([k]) => num(focus?.[`${k}_macro_f1`]) !== null).map(([k, label]) => ({
    k, label, f1: num(focus[`${k}_macro_f1`])!, img: num(focus[`${k}_img_w`]),
  }));
  return (
    <>
      <div className="card mb-3 p-4">
        <div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
          <span className="num font-semibold text-accent">{String(focus?.run)}</span><span className="text-muted">macro-F1 on TEST by metadata regime</span>
          {imageOnlyRef && <span className="ml-auto flex items-center gap-1.5 text-faint"><span className="h-0 w-4 border-t-2 border-dashed border-danger" />image-only baseline ({imageOnlyRef.run}) {imageOnlyRef.f1.toFixed(4)}</span>}
        </div>
        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 22, right: 8, left: -18, bottom: 0 }}>
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: "rgb(var(--muted))" }} axisLine={false} tickLine={false} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "rgb(var(--faint))" }} axisLine={false} tickLine={false} />
              {imageOnlyRef && <ReferenceLine y={imageOnlyRef.f1} stroke="rgb(var(--danger))" strokeDasharray="5 4" />}
              <Bar dataKey="f1" radius={[6, 6, 0, 0]} animationDuration={600}>
                {data.map((d) => <Cell key={d.k} fill={d.k === "none" ? "rgb(var(--faint))" : d.k === "full" ? "rgb(var(--accent))" : "rgb(var(--meta))"} />)}
                <LabelList dataKey="f1" position="top" formatter={(v: number) => v.toFixed(3)} style={{ fontSize: 11, fontFamily: '"JetBrains Mono Variable", monospace', fill: "rgb(var(--ink))" }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="overflow-x-auto rounded-xl border border-line bg-surface">
        <table className="w-full text-xs">
          <thead className="bg-sunken"><tr><th className="px-3 py-2.5 text-left font-semibold text-muted">Run · macro-F1 (gate img-weight)</th>
            {REGIMES.map(([k, l]) => <th key={k} className="whitespace-nowrap px-3 py-2.5 text-right font-semibold text-muted">{l}</th>)}</tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={String(r.run)} className={cx("border-t border-line", r.run === focus?.run && "bg-accent/[0.04]")}>
                <td className="num px-3 py-2">{String(r.run)}</td>
                {REGIMES.map(([k]) => (
                  <td key={k} className="num whitespace-nowrap px-3 py-2 text-right text-muted">
                    {f4(r[`${k}_macro_f1`])}{num(r[`${k}_img_w`]) !== null && <span className="ml-1 text-faint">({(num(r[`${k}_img_w`])! * 100).toFixed(0)}%)</span>}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function Pairwise({ rows }: { rows: Row[] }) {
  const cols: [string, string, (v: unknown) => string][] = [
    ["n_true_A", "n A", (v) => String(v ?? "—")], ["n_true_B", "n B", (v) => String(v ?? "—")],
    ["A->B", "A→B", (v) => String(v ?? "—")], ["B->A", "B→A", (v) => String(v ?? "—")],
    ["recall_A", "Recall A", pctS], ["recall_B", "Recall B", pctS], ["precision_A", "Prec. A", pctS],
    ["pairwise_error_rate", "Pair error", pctS],
  ];
  const pairs = Array.from(new Set(rows.map((r) => String(r.pair))));
  return (
    <div className="grid gap-4">
      {pairs.map((pair) => {
        const sub = rows.filter((r) => String(r.pair) === pair);
        const best = bestBy(sub, "pairwise_error_rate", true);
        return (
          <div key={pair} className="overflow-x-auto rounded-xl border border-line bg-surface">
            <div className="flex items-center gap-2 border-b border-line px-3 py-2.5"><span className="num text-sm font-semibold">{pair}</span><span className="text-xs text-faint">A = first class · B = second</span></div>
            <table className="w-full text-xs">
              <thead className="bg-sunken"><tr><th className="px-3 py-2 text-left font-semibold text-muted">Run</th>{cols.map(([, l]) => <th key={l} className="whitespace-nowrap px-2 py-2 text-right font-semibold text-muted">{l}</th>)}</tr></thead>
              <tbody>
                {sub.map((r) => (
                  <tr key={String(r.run)} className="border-t border-line">
                    <td className={cx("num whitespace-nowrap px-3 py-1.5", best === r.run && "font-semibold text-accent")}>{String(r.run)}</td>
                    {cols.map(([k, l, f]) => <td key={l} className={cx("num whitespace-nowrap px-2 py-1.5 text-right", k === "pairwise_error_rate" && best === r.run ? "font-bold text-ink" : "text-muted")}>{f(r[k])}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      })}
    </div>
  );
}

function Efficiency({ b }: { b: Benchmark }) {
  const e = b.ensemble;
  const speed = b.speedup_cpu_x ?? (e?.cpu_mean_ms && b.cpu_mean_ms ? e.cpu_mean_ms / b.cpu_mean_ms : null);
  const reduction = b.param_reduction_x ?? (e?.params_total && b.params_total ? e.params_total / b.params_total : null);
  const rows: [string, string, string][] = [
    ["Parameters", `${b.params_millions?.toFixed(2) ?? "—"}M`, e ? `${e.params_millions?.toFixed(2)}M` : "—"],
    ["Weights (MB)", `${b.checkpoint_mb?.toFixed(1) ?? "—"}`, e ? `${e.fp32_weights_mb?.toFixed(1)}` : "—"],
    ["CPU latency / image", `${b.cpu_mean_ms?.toFixed(1) ?? "—"} ms`, e?.cpu_mean_ms ? `${e.cpu_mean_ms.toFixed(1)} ms` : "—"],
    ["GPU latency / image", b.gpu_mean_ms ? `${b.gpu_mean_ms.toFixed(2)} ms` : "—", e?.gpu_mean_ms ? `${e.gpu_mean_ms.toFixed(2)} ms` : "—"],
  ];
  return (
    <>
      <div className="mb-3 grid gap-3 sm:grid-cols-3">
        <Kpi label="Proposed model" value={`${b.params_millions?.toFixed(2) ?? "—"}M`} run={`${b.backbone ?? ""} + ${b.fusion_mode ?? ""}`} />
        <Kpi label="Fewer parameters" value={reduction ? `${reduction.toFixed(1)}×` : "—"} run={e ? `vs ${e.params_millions?.toFixed(2)}M 3-CNN ensemble` : "run benchmark --compare_ensemble"} tone="meta" />
        <Kpi label="Faster on CPU" value={speed ? `${speed.toFixed(1)}×` : "—"} run={e ? "same hardware, batch = 1" : "run benchmark --compare_ensemble"} tone="ok" />
      </div>
      <div className="overflow-hidden rounded-xl border border-line bg-surface">
        <table className="w-full text-xs">
          <thead className="bg-sunken"><tr><th className="px-3 py-2.5 text-left font-semibold text-muted">Metric</th><th className="px-3 py-2.5 text-right font-semibold text-accent">Proposed (B0 + gate)</th><th className="px-3 py-2.5 text-right font-semibold text-muted">Base paper (B3 + D201 + R101)</th></tr></thead>
          <tbody>{rows.map(([m, a, c]) => <tr key={m} className="border-t border-line"><td className="px-3 py-2 text-muted">{m}</td><td className="num px-3 py-2 text-right font-semibold">{a}</td><td className="num px-3 py-2 text-right text-muted">{c}</td></tr>)}</tbody>
        </table>
      </div>
      {b.gpu_name && <p className="mt-2 text-[11px] text-faint">GPU: {b.gpu_name} · source: {b.file}</p>}
    </>
  );
}

export function ModelCardDrawer({ open, onClose, info, loading, health }: Props) {
  const ablation = info?.ablation ?? null;
  const selected = info?.selected_run ?? null;
  const bench = info?.benchmarks?.find((b) => b.ensemble && b.run_name === selected) ?? info?.benchmarks?.find((b) => b.ensemble) ?? info?.benchmarks?.[0] ?? null;
  const imgOnly = ablation?.filter((r) => String(r.fusion ?? r.run).includes("image_only")) ?? [];
  const imgRefRun = imgOnly.length ? bestBy(imgOnly, "val_macro_f1") : null;
  const imgRefRow = imgOnly.find((r) => r.run === imgRefRun);
  const imageOnlyRef = imgRefRow && num(imgRefRow.macro_f1) !== null ? { run: String(imgRefRow.run), f1: num(imgRefRow.macro_f1)! } : null;
  const split = info?.split_stats as Record<string, { num_images?: number; num_lesions?: number }> | null;

  return (
    <Drawer open={open} onClose={onClose} title="Model card & evaluation" subtitle="Live from artifacts/results/ · held-out lesion-level TEST split" width="max-w-[1120px]"
      icon={<span className="flex h-9 w-9 items-center justify-center rounded-xl bg-accent-soft text-accent"><BookOpenText className="h-[18px] w-[18px]" /></span>}>
      {loading && !info ? (
        <div className="space-y-3">{Array.from({ length: 6 }).map((_, i) => <div key={i} className="skeleton h-12 w-full" />)}</div>
      ) : (
        <>
          <Section icon={<ShieldCheck className="h-4 w-4 text-accent" />} title="Model overview">
            <div className="grid gap-3 md:grid-cols-4">
              {[
                ["Architecture", `${health?.backbone ?? "EfficientNet-B0"} + metadata MLP + learnable gate`],
                ["Active checkpoint", health?.active_checkpoint ?? "—"],
                ["Data", "HAM10000 · 10,015 images · 7 classes"],
                ["Split", split?.train ? `Lesion-level 70/15/15 · ${split.train.num_images ?? "?"} / ${split.val?.num_images ?? "?"} / ${split.test?.num_images ?? "?"} img` : "Lesion-level 70/15/15 (seed 42)"],
              ].map(([k, v]) => (
                <div key={k} className="card p-3.5"><div className="label">{k}</div><div className="num mt-1 text-xs font-medium leading-snug">{v}</div></div>
              ))}
            </div>
            <p className="mt-3 text-xs leading-relaxed text-muted">
              Intended use: academic research & educational demonstration only. Not validated for clinical use. Trained on dermoscopic close-ups;
              out-of-distribution inputs (phone photos, other skin types under-represented in HAM10000) may yield unreliable predictions.
              Model selection used validation macro-F1 only; the test split was evaluated once.
            </p>
          </Section>

          <Section icon={<Table2 className="h-4 w-4 text-accent" />} title="Ablation summary" hint="▲ best per column · TEST set, full metadata">
            {ablation?.length ? (
              <>
                <div className="mb-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  {([["Best accuracy", "accuracy", pctS], ["Best macro AUC", "macro_auc_ovr", f4], ["Best macro-F1", "macro_f1", f4], ["Best balanced acc.", "balanced_accuracy", pctS]] as const).map(([label, k, fmt]) => {
                    const run = bestBy(ablation, k);
                    const row = ablation.find((r) => r.run === run);
                    return <Kpi key={k} label={label} value={row ? fmt(row[k]) : "—"} run={run} />;
                  })}
                </div>
                <AblationTable rows={ablation} selected={selected} />
              </>
            ) : <Missing file="ablation_summary.csv" />}
          </Section>

          <Section icon={<Gauge className="h-4 w-4 text-accent" />} title="3-mode robustness" hint="full → partial → image-only metadata">
            {info?.robustness?.length ? <Robustness rows={info.robustness} selected={selected} imageOnlyRef={imageOnlyRef} /> : <Missing file="robustness_summary.csv" />}
          </Section>

          <Section icon={<Split className="h-4 w-4 text-accent" />} title="MEL–NV / BKL–NV error audit" hint="clinically confusable pairs">
            {info?.pairwise?.length ? <Pairwise rows={info.pairwise} /> : <Missing file="pairwise_summary.csv" />}
          </Section>

          <Section icon={<Zap className="h-4 w-4 text-accent" />} title="Efficiency comparison" hint="single EfficientNet-B0 vs the base paper's 3-CNN ensemble">
            {bench ? <Efficiency b={bench} /> : <Missing file="benchmark_*.json" />}
          </Section>

          {selected && (
            <p className="flex items-center gap-1.5 text-xs text-faint"><Trophy className="h-3.5 w-3.5" />Selected proposed model (by validation macro-F1): <span className="num">{selected}</span> → best_adaptive.pt</p>
          )}
        </>
      )}
    </Drawer>
  );
}
