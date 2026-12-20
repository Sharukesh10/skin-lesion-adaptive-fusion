export function BrandMark({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="9" className="fill-accent" />
      <circle cx="13" cy="16" r="6.6" fill="none" stroke="white" strokeWidth="2.3" />
      <circle cx="19" cy="16" r="6.6" fill="none" stroke="white" strokeWidth="2.3" strokeOpacity="0.6" />
      <circle cx="16" cy="16" r="1.6" fill="white" />
    </svg>
  );
}
