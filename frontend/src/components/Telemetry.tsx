import { Activity, Cpu, Timer, Layers, Database } from "lucide-react";
import type { PredictResponse, Health } from "../lib/api";
import { ms } from "../lib/format";

export function Telemetry({ result, health, camMs, camCached }: { result: PredictResponse; health: Health | null; camMs: number | null; camCached: boolean }) {
  const items = [
    { icon: Timer, label: "Inference", value: ms(result.inference_ms) },
    { icon: Activity, label: "Grad-CAM", value: camCached ? "cached" : ms(camMs) },
    { icon: Cpu, label: "Backbone", value: health?.backbone ?? "—" },
    { icon: Database, label: "Checkpoint", value: result.checkpoint },
    { icon: Layers, label: "Metadata", value: `${result.active_count}/3` },
  ];
  return (
    <section className="card grid grid-cols-2 divide-line sm:grid-cols-5 sm:divide-x">
      {items.map((i) => (
        <div key={i.label} className="flex min-w-0 items-center gap-2.5 px-4 py-3">
          <i.icon className="h-4 w-4 shrink-0 text-faint" />
          <div className="min-w-0">
            <div className="label">{i.label}</div>
            <div className="num truncate text-sm font-medium" title={i.value}>{i.value}</div>
          </div>
        </div>
      ))}
    </section>
  );
}
