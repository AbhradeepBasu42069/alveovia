/**
 * Landing hero: transparent pulmonary twin + sample legend hotspots.
 * No black card — image floats on page background.
 */

type DemoSpot = {
  cx: number;
  cy: number;
  /** Base radius in viewBox units; scaled up by intensity */
  r: number;
  t: number;
  core?: boolean;
  label?: string;
};

const DEMO_SPOTS: DemoSpot[] = [
  { cx: 50, cy: 10, r: 9, t: 0.95, core: true, label: "ET" },
  { cx: 50, cy: 31, r: 10, t: 0.55, core: true, label: "BB" },
  { cx: 41, cy: 35, r: 6.5, t: 0.4 },
  { cx: 59, cy: 35, r: 6.5, t: 0.42 },
  { cx: 50, cy: 49, r: 11, t: 0.28, core: true, label: "bb" },
  { cx: 37, cy: 53, r: 6, t: 0.22 },
  { cx: 63, cy: 53, r: 6, t: 0.24 },
  { cx: 32, cy: 41, r: 11, t: 0.35, core: true, label: "RUL" },
  { cx: 68, cy: 41, r: 11, t: 0.32, core: true, label: "LUL" },
  { cx: 27, cy: 56, r: 8.5, t: 0.2 },
  { cx: 33, cy: 74, r: 12, t: 0.48, core: true, label: "RLL" },
  { cx: 67, cy: 74, r: 12, t: 0.5, core: true, label: "LLL" },
  { cx: 28, cy: 69, r: 7, t: 0.3 },
  { cx: 72, cy: 69, r: 7, t: 0.33 },
];

/** Min floor + strong scale with relative dose. */
function spotRadius(base: number, t: number) {
  return Math.max(7.5, base * (0.85 + 1.15 * t));
}

function doseRgb(t: number, alpha = 0.55): string {
  const u = Math.max(0, Math.min(1, t));
  if (u < 0.33) return `rgba(13, 148, 136, ${alpha * (0.45 + u * 0.8)})`;
  if (u < 0.66) return `rgba(217, 119, 6, ${alpha * (0.5 + (u - 0.33) * 1.2)})`;
  return `rgba(220, 38, 38, ${alpha * (0.65 + (u - 0.66) * 0.9)})`;
}

export default function HeroLungSketch() {
  return (
    <figure className="relative w-full max-w-[440px] mx-auto flex flex-col items-center">
      <div className="relative w-full aspect-[4/5]">
        <img
          src="/lungs-full-twin.png?v=5"
          alt="Pulmonary digital twin — trachea, bronchial tree, and lobes"
          className="absolute inset-0 w-full h-full object-contain object-center"
          draggable={false}
        />

        <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full" aria-hidden>
          <defs>
            {DEMO_SPOTS.map((s, i) => (
              <radialGradient key={`hero-dose-${i}`} id={`hero-dose-${i}`} cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor={doseRgb(s.t, 0.88)} />
                <stop offset="45%" stopColor={doseRgb(s.t, 0.38)} />
                <stop offset="100%" stopColor="rgba(0,0,0,0)" />
              </radialGradient>
            ))}
            {DEMO_SPOTS.map((s, i) => (
              <radialGradient key={`hero-glow-${i}`} id={`hero-glow-${i}`} cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor={doseRgb(s.t, 0.28)} />
                <stop offset="75%" stopColor={doseRgb(s.t, 0.05)} />
                <stop offset="100%" stopColor="rgba(0,0,0,0)" />
              </radialGradient>
            ))}
            <radialGradient id="hero-damage" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="rgba(185, 28, 28, 0.55)" />
              <stop offset="50%" stopColor="rgba(127, 29, 29, 0.22)" />
              <stop offset="100%" stopColor="rgba(0,0,0,0)" />
            </radialGradient>
          </defs>

          {DEMO_SPOTS.map((s, i) => {
            const radius = spotRadius(s.r, s.t);
            return (
              <g key={`spot-${i}`}>
                <circle cx={s.cx} cy={s.cy} r={radius * 1.4} fill={`url(#hero-glow-${i})`} />
                <circle cx={s.cx} cy={s.cy} r={radius} fill={`url(#hero-dose-${i})`} />
                {s.core && (
                  <circle
                    cx={s.cx}
                    cy={s.cy}
                    r={Math.max(1.6, radius * 0.2)}
                    fill={doseRgb(s.t, 0.95)}
                    stroke="rgba(255,255,255,0.65)"
                    strokeWidth="0.3"
                  />
                )}
                {s.label && (
                  <text
                    x={s.cx}
                    y={s.cy + radius * 0.55 + 3.2}
                    textAnchor="middle"
                    fontSize="2.2"
                    fill="rgba(40,40,40,0.75)"
                    fontFamily="system-ui, sans-serif"
                    fontWeight="600"
                  >
                    {s.label}
                  </text>
                )}
              </g>
            );
          })}

          {/* Large chronic / phenotype-sensitive demo ring at ET */}
          <circle cx={50} cy={10} r={18} fill="url(#hero-damage)" />
          <circle
            cx={50}
            cy={10}
            r={15.5}
            fill="none"
            stroke="rgba(153, 27, 27, 0.9)"
            strokeWidth="0.7"
            strokeDasharray="1.6 0.9"
          />
          <circle
            cx={50}
            cy={10}
            r={3.2}
            fill="rgba(220, 38, 38, 0.85)"
            stroke="rgba(254, 202, 202, 0.8)"
            strokeWidth="0.25"
          />
        </svg>
      </div>
      <figcaption className="mt-2 text-[10px] uppercase tracking-widest text-[#666] text-center leading-relaxed">
        Route-level pulmonary twin · deposition hotspots
      </figcaption>
    </figure>
  );
}
