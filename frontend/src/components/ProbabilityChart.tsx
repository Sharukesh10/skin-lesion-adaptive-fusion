import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BarChart3, MousePointerClick } from "lucide-react";
import type { ClassProbability } from "../lib/api";
import { CLASS_TONE } from "../lib/format";
import { useReducedMotion } from "../lib/useReducedMotion";

interface Props { probabilities: ClassProbability[]; top: string; target: string; onSelect: (code: string) => void }

export function ProbabilityChart({ probabilities, top, target, onSelect }: Props) {
  const reduce = useReducedMotion();
  const data = [...probabilities].sort((a, b) => b.probability - a.probability).map((p) => ({ ...p, pct: p.probability * 100 }));
  const Tick = ({ x, y, payload }: { x?: number; y?: number; payload?: { value: string } }) => {
    const d = data.find((r) => r.code === payload?.value);
    if (!d) return null;
    const active = d.code === target;
    return (
      <g transform={`translate(${x},${y})`} style={{ cursor: "pointer" }} onClick={() => onSelect(d.code)}>
        <text x={-188} dy={-2} className="num" fontSize={11} fontWeight={700} fill={CLASS_TONE[d.code] ?? "currentColor"}>{d.code.toUpperCase()}</text>
        <text x={-188} dy={12} fontSize={11} fill={active ? "rgb(var(--ink))" : "rgb(var(--muted))"} fontWeight={active ? 600 : 400}>
          {d.name.length > 28 ? d.name.slice(0, 27) + "…" : d.name}
        </text>
      </g>
    );
  };
  return (
    <section className="card p-5">
      <div className="mb-2 flex items-center gap-2">
        <BarChart3 className="h-4 w-4 text-accent" />
        <h3 className="text-sm font-semibold">7-class probability distribution</h3>
        <span className="ml-auto flex items-center gap-1 text-[11px] text-faint"><MousePointerClick className="h-3 w-3" />click a bar to explain it</span>
      </div>
      <div className="h-[320px]">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ left: 196, right: 52, top: 4, bottom: 4 }} barCategoryGap={9}>
            <XAxis type="number" domain={[0, 100]} hide />
            <YAxis type="category" dataKey="code" tick={<Tick />} tickLine={false} axisLine={false} width={2} interval={0} />
            <Tooltip cursor={{ fill: "rgb(var(--sunken))" }}
              content={({ active, payload }) => active && payload?.[0] ? (
                <div className="rounded-lg border border-line bg-surface px-3 py-2 text-xs shadow-lift">
                  <div className="font-medium">{(payload[0].payload as ClassProbability).name}</div>
                  <div className="num text-muted">{Number(payload[0].value).toFixed(2)}%</div>
                </div>) : null} />
            <Bar dataKey="pct" radius={[0, 6, 6, 0]} isAnimationActive={!reduce} animationDuration={600} animationEasing="ease-out"
              background={{ fill: "rgb(var(--sunken))", radius: 6 }} onClick={(d: { code?: string }) => d.code && onSelect(d.code)} style={{ cursor: "pointer" }}>
              {data.map((d) => (
                <Cell key={d.code}
                  fill={d.code === top ? (CLASS_TONE[d.code] ?? "rgb(var(--accent))") : "rgb(var(--faint))"}
                  fillOpacity={d.code === top ? 1 : d.code === target ? 0.85 : 0.45}
                  stroke={d.code === target ? "rgb(var(--ink))" : "none"} strokeWidth={d.code === target ? 1.5 : 0} />
              ))}
              <LabelList dataKey="pct" position="right" formatter={(v: number) => `${v.toFixed(1)}%`}
                style={{ fontFamily: '"JetBrains Mono Variable", monospace', fontSize: 12, fill: "rgb(var(--ink))", fontVariantNumeric: "tabular-nums" }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
