import type { InputMode, Metadata } from "./api";

export const pct = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(digits)}%`;
export const ms = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${v < 10 ? v.toFixed(1) : Math.round(v)} ms`);
export const fixed = (v: unknown, digits = 4) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—");
export const titleCase = (s: string) => s.replace(/\b\w/g, (c) => c.toUpperCase());

export function countFields(m: Metadata): number {
  return Number(m.age !== null) + Number(m.sex !== "unknown") + Number(m.localization !== null);
}
export function modeOf(n: number): InputMode {
  return n === 3 ? "complete" : n === 0 ? "image_only" : "partial";
}
export const MODE_LABEL: Record<InputMode, string> = { complete: "Complete", partial: "Partial", image_only: "Image-Only" };

/** Class-specific tones for code badges (clinical, low-saturation). */
export const CLASS_TONE: Record<string, string> = {
  mel: "#DC2626", nv: "#0D9488", bkl: "#B45309", bcc: "#7C3AED", akiec: "#DB2777", df: "#0369A1", vasc: "#BE123C",
};

export function cx(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(" ");
}
