import { motion } from "framer-motion";

export function GateBar({ iw, height = "h-2.5" }: { iw: number | null; height?: string }) {
  if (iw === null) return <div className={`${height} rounded-full bg-sunken`} />;
  return (
    <div className={`flex ${height} overflow-hidden rounded-full bg-sunken`}>
      <motion.div className="bg-accent" initial={{ width: 0 }} animate={{ width: `${iw * 100}%` }} transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }} />
      <motion.div className="bg-meta" initial={{ width: 0 }} animate={{ width: `${(1 - iw) * 100}%` }} transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }} />
    </div>
  );
}
