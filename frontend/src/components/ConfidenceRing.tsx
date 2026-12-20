import { animate, motion, useMotionValue, useTransform } from "framer-motion";
import { useEffect, useState } from "react";
import { useReducedMotion } from "../lib/useReducedMotion";

export function ConfidenceRing({ value, color, size = 132 }: { value: number; color: string; size?: number }) {
  const reduce = useReducedMotion();
  const stroke = 10;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const mv = useMotionValue(0);
  const offset = useTransform(mv, (v) => c * (1 - v));
  const [display, setDisplay] = useState(0);
  useEffect(() => {
    const ctrl = animate(mv, value, { duration: reduce ? 0 : 0.7, ease: [0.22, 1, 0.36, 1], onUpdate: (v) => setDisplay(v) });
    return () => ctrl.stop();
  }, [value, mv, reduce]);
  return (
    <div className="relative shrink-0" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="rgb(var(--line))" strokeWidth={stroke} />
        <motion.circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth={stroke} strokeLinecap="round"
          strokeDasharray={c} style={{ strokeDashoffset: offset }} />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="num text-[26px] font-semibold leading-none tracking-tight">{(display * 100).toFixed(1)}<span className="text-base text-muted">%</span></span>
        <span className="label mt-1.5">confidence</span>
      </div>
    </div>
  );
}
