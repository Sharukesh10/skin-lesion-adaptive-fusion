import { useReducedMotion as useFM } from "framer-motion";
export const useReducedMotion = () => Boolean(useFM());
export const EASE = [0.22, 1, 0.36, 1] as const;
