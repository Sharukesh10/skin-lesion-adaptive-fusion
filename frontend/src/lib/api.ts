// Typed client for the FastAPI backend (same origin in production, proxied in dev).

export type InputMode = "complete" | "partial" | "image_only";
export type Colormap = "turbo" | "inferno" | "jet";
export type Sex = "unknown" | "female" | "male";

export interface ClassInfo { code: string; name: string; description: string }
export interface SiteGroup { label: string; options: string[] }

export interface Health {
  status: string;
  model_loaded: boolean;
  device: string;
  torch_threads: number;
  checkpoints: string[];
  active_checkpoint: string | null;
  run_name?: string | null;
  backbone?: string | null;
  fusion_mode?: string | null;
  loss?: string | null;
  params_total?: number | null;
  params_millions?: number | null;
  checkpoint_mb?: number | null;
  input_size?: number | null;
  val_metrics?: Record<string, number | null> | null;
  error?: string | null;
  classes: ClassInfo[];
  sex_options: string[];
  localization_options: string[];
  site_groups: SiteGroup[];
  age_range?: number[] | null;
}

export interface ClassProbability { code: string; name: string; probability: number }
export interface TopPrediction { code: string; name: string; description?: string; confidence: number }
export interface GradCamImages { original: string; heatmap: string; overlay: string }
export interface ActiveFields { age: boolean; sex: boolean; localization: boolean }

export interface PredictResponse {
  image_id: string;
  checkpoint: string;
  fusion_mode: string;
  prediction: TopPrediction;
  probabilities: ClassProbability[];
  image_weight: number | null;
  meta_weight: number | null;
  gate_explanation: string;
  input_mode: InputMode;
  active_fields: ActiveFields;
  active_count: number;
  target_class: string;
  colormap: string;
  gradcam: GradCamImages | null;
  inference_ms: number;
  gradcam_ms: number | null;
  gradcam_cached: boolean;
  image_size: number[];
}

export interface GradCamResponse {
  image_id: string;
  target_class: string;
  colormap: string;
  gradcam: GradCamImages;
  gradcam_ms: number;
  gradcam_cached: boolean;
}

export interface ModeResult {
  mode: InputMode;
  label: string;
  note: string;
  prediction: TopPrediction;
  probabilities: ClassProbability[];
  image_weight: number | null;
  meta_weight: number | null;
  active_fields: ActiveFields;
  active_count: number;
  effective_mode: InputMode;
  inference_ms: number;
}
export interface CompareResponse { image_id: string; checkpoint: string; fusion_mode: string; results: ModeResult[] }

export interface Sample {
  filename: string;
  image_id: string;
  dx: string | null;
  name: string | null;
  age: number | null;
  sex: string | null;
  localization: string | null;
  metadata_source: string | null;
  split: string | null;
  url: string;
  thumb_url: string;
}

export type Row = Record<string, string | number | null>;
export interface Benchmark {
  run_name?: string;
  backbone?: string;
  fusion_mode?: string;
  params_total?: number;
  params_millions?: number;
  checkpoint_mb?: number;
  cpu_mean_ms?: number;
  gpu_mean_ms?: number | null;
  gpu_name?: string;
  speedup_cpu_x?: number;
  param_reduction_x?: number;
  ensemble?: { params_total?: number; params_millions?: number; fp32_weights_mb?: number; cpu_mean_ms?: number; gpu_mean_ms?: number | null };
  file?: string;
}
export interface ModelInfo {
  ablation: Row[] | null;
  robustness: Row[] | null;
  pairwise: Row[] | null;
  benchmarks: Benchmark[] | null;
  split_stats: Record<string, unknown> | null;
  selected_run: string | null;
  available: Record<string, boolean>;
}

export interface Metadata { age: number | null; sex: Sex; localization: string | null }

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new ApiError(0, "Cannot reach the DermaFuse server. Is `python -m backend.main` running?");
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); if (j?.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* not JSON */ }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

function metaForm(fd: FormData, m: Metadata) {
  if (m.age !== null) fd.append("age", String(m.age));
  fd.append("sex", m.sex);
  fd.append("localization", m.localization ?? "unknown");
}

function imageForm(fd: FormData, imageId: string | null, file: File | null) {
  if (imageId) fd.append("image_id", imageId);
  else if (file) fd.append("file", file);
}

/** Retry once with the file if the server's image session expired (410). */
async function withImage<T>(build: (useFile: boolean) => FormData, url: string): Promise<T> {
  try {
    return await request<T>(url, { method: "POST", body: build(false) });
  } catch (e) {
    if (e instanceof ApiError && e.status === 410) return request<T>(url, { method: "POST", body: build(true) });
    throw e;
  }
}

export const api = {
  health: () => request<Health>("/api/health"),
  setCheckpoint: (name: string) =>
    request<Health>("/api/checkpoint", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) }),
  modelInfo: () => request<ModelInfo>("/api/model-info"),
  samples: () => request<{ available: boolean; samples: Sample[] }>("/api/samples"),

  predict: (o: { file: File | null; imageId: string | null; meta: Metadata; colormap: Colormap; target?: string | null; alpha: number }) =>
    withImage<PredictResponse>((useFile) => {
      const fd = new FormData();
      imageForm(fd, useFile ? null : o.imageId, o.file);
      metaForm(fd, o.meta);
      fd.append("include_gradcam", "true");
      fd.append("colormap", o.colormap);
      fd.append("alpha", String(o.alpha));
      if (o.target) fd.append("target_class", o.target);
      return fd;
    }, "/api/predict"),

  gradcam: (o: { file: File | null; imageId: string | null; meta: Metadata; colormap: Colormap; target: string; alpha: number }) =>
    withImage<GradCamResponse>((useFile) => {
      const fd = new FormData();
      imageForm(fd, useFile ? null : o.imageId, o.file);
      metaForm(fd, o.meta);
      fd.append("colormap", o.colormap);
      fd.append("alpha", String(o.alpha));
      fd.append("target_class", o.target);
      return fd;
    }, "/api/gradcam"),

  compare: (o: { file: File | null; imageId: string | null; meta: Metadata }) =>
    withImage<CompareResponse>((useFile) => {
      const fd = new FormData();
      imageForm(fd, useFile ? null : o.imageId, o.file);
      metaForm(fd, o.meta);
      return fd;
    }, "/api/compare-modes"),
};
