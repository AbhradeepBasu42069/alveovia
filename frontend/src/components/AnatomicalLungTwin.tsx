import { damageFor, type LungZone } from "../lib/phenotypeAnatomy";

interface AnatomicalLungTwinProps {
  phenotype: string;
  regionalUg: Record<string, number>;
  riskIndex?: number;
}

function clamp01(x: number) {
  return Math.max(0, Math.min(1, x));
}

/** Legend colours: teal → amber → red by relative trip dose. */
function doseRgb(t: number, alpha = 0.55): string {
  const u = clamp01(t);
  if (u < 0.33) return `rgba(13, 148, 136, ${alpha * (0.45 + u * 0.8)})`;
  if (u < 0.66) return `rgba(217, 119, 6, ${alpha * (0.5 + (u - 0.33) * 1.2)})`;
  return `rgba(220, 38, 38, ${alpha * (0.65 + (u - 0.66) * 0.9)})`;
}

/** Larger floor + strong growth with relative µg share. */
function spotRadius(base: number, t: number) {
  return Math.max(8, base * (0.9 + 1.25 * clamp01(t)));
}

type Marker = { cx: number; cy: number; r: number; label: string };

/**
 * Hotspot centres for lungs-full-twin.png (viewBox %).
 * Superior trachea (ET) → carina (BB) → mid-tree (bb) → lobes (AI).
 */
const ZONE_MARKERS: Record<string, Marker> = {
  extrathoracic: { cx: 50, cy: 10, r: 10, label: "ET" },
  bronchial: { cx: 50, cy: 31, r: 11, label: "BB" },
  bronchiolar: { cx: 50, cy: 49, r: 12, label: "bb" },
  alveolar_rul: { cx: 32, cy: 41, r: 11.5, label: "RUL" },
  alveolar_rml: { cx: 27, cy: 56, r: 9.5, label: "RML" },
  alveolar_rll: { cx: 33, cy: 74, r: 12.5, label: "RLL" },
  alveolar_lul: { cx: 68, cy: 41, r: 11.5, label: "LUL" },
  alveolar_lll: { cx: 67, cy: 74, r: 12.5, label: "LLL" },
};

const SATELLITES: { parent: string; cx: number; cy: number; scale: number }[] = [
  { parent: "bronchial", cx: 41, cy: 35, scale: 0.55 },
  { parent: "bronchial", cx: 59, cy: 35, scale: 0.55 },
  { parent: "bronchiolar", cx: 37, cy: 53, scale: 0.5 },
  { parent: "bronchiolar", cx: 63, cy: 53, scale: 0.5 },
  { parent: "alveolar_rul", cx: 38, cy: 37, scale: 0.45 },
  { parent: "alveolar_lul", cx: 62, cy: 37, scale: 0.45 },
  { parent: "alveolar_rll", cx: 28, cy: 69, scale: 0.5 },
  { parent: "alveolar_lll", cx: 72, cy: 69, scale: 0.5 },
];

const DAMAGE_ZONE_TO_MARKERS: Partial<Record<LungZone, string[]>> = {
  extrathoracic: ["extrathoracic"],
  bronchial: ["bronchial"],
  bronchiolar: ["bronchiolar"],
  rul: ["alveolar_rul"],
  rml: ["alveolar_rml"],
  rll: ["alveolar_rll"],
  lul: ["alveolar_lul"],
  lll: ["alveolar_lll"],
};

/** Chronic phenotype rings are intentionally much larger than trip hotspots. */
const CHRONIC_RADIUS = 17.5;

function HotspotCircle({
  id,
  cx,
  cy,
  r,
  t,
  showCore = true,
}: {
  id: string;
  cx: number;
  cy: number;
  r: number;
  t: number;
  showCore?: boolean;
}) {
  if (t < 0.02) return null;
  const radius = spotRadius(r, t);
  return (
    <g>
      <circle cx={cx} cy={cy} r={radius * 1.4} fill={`url(#glow-${id})`} opacity={0.9} />
      <circle cx={cx} cy={cy} r={radius} fill={`url(#dose-${id})`} />
      {showCore && (
        <circle
          cx={cx}
          cy={cy}
          r={Math.max(1.6, radius * 0.2)}
          fill={doseRgb(t, 0.95)}
          stroke="rgba(255,255,255,0.65)"
          strokeWidth="0.3"
        />
      )}
    </g>
  );
}

/**
 * Transparent pulmonary twin + SVG deposition / phenotype overlays (no black card).
 */
export default function AnatomicalLungTwin({
  phenotype,
  regionalUg,
  riskIndex,
}: AnatomicalLungTwinProps) {
  const damage = damageFor(phenotype);
  const et = regionalUg.extrathoracic ?? 0;
  const bb = regionalUg.bronchial ?? 0;
  const bbSmall = regionalUg.bronchiolar ?? 0;
  const alv = regionalUg.alveolar ?? 0;
  const maxUg = Math.max(et, bb, bbSmall, alv, 1e-9);

  const regionIntensity: Record<string, number> = {
    extrathoracic: et / maxUg,
    bronchial: bb / maxUg,
    bronchiolar: bbSmall / maxUg,
    alveolar_rul: alv / maxUg,
    alveolar_rml: (alv / maxUg) * 0.82,
    alveolar_rll: alv / maxUg,
    alveolar_lul: alv / maxUg,
    alveolar_lll: alv / maxUg,
  };

  const damagedMarkers = new Set<string>();
  for (const z of damage.zones) {
    for (const m of DAMAGE_ZONE_TO_MARKERS[z] ?? []) damagedMarkers.add(m);
  }

  const gradientKeys = [
    ...Object.keys(ZONE_MARKERS),
    ...SATELLITES.map((_, i) => `sat-${i}`),
  ];

  return (
    <div className="relative w-full aspect-[4/5] max-h-[560px] mx-auto">
      <img
        src="/lungs-full-twin.png?v=5"
        alt="Pulmonary digital twin — trachea, bronchial tree, and lobes"
        className="absolute inset-0 w-full h-full object-contain"
        draggable={false}
      />

      <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full" aria-hidden>
        <defs>
          {gradientKeys.map((key) => {
            const t = key.startsWith("sat-")
              ? (regionIntensity[SATELLITES[Number(key.slice(4))].parent] ?? 0) *
                SATELLITES[Number(key.slice(4))].scale
              : (regionIntensity[key] ?? 0);
            return (
              <radialGradient key={`dose-${key}`} id={`dose-${key}`} cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor={doseRgb(t, 0.88)} />
                <stop offset="45%" stopColor={doseRgb(t, 0.4)} />
                <stop offset="100%" stopColor="rgba(0,0,0,0)" />
              </radialGradient>
            );
          })}
          {gradientKeys.map((key) => {
            const t = key.startsWith("sat-")
              ? (regionIntensity[SATELLITES[Number(key.slice(4))].parent] ?? 0) *
                SATELLITES[Number(key.slice(4))].scale
              : (regionIntensity[key] ?? 0);
            return (
              <radialGradient key={`glow-${key}`} id={`glow-${key}`} cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor={doseRgb(t, 0.3)} />
                <stop offset="70%" stopColor={doseRgb(t, 0.06)} />
                <stop offset="100%" stopColor="rgba(0,0,0,0)" />
              </radialGradient>
            );
          })}
          <radialGradient id="damageGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={`rgba(185, 28, 28, ${0.42 + 0.35 * damage.intensity})`} />
            <stop offset="50%" stopColor={`rgba(127, 29, 29, ${0.18 + 0.2 * damage.intensity})`} />
            <stop offset="100%" stopColor="rgba(0,0,0,0)" />
          </radialGradient>
        </defs>

        {/* Chronic phenotype: very large maroon soft discs + dashed rings */}
        {Object.entries(ZONE_MARKERS).map(([key, m]) => {
          if (!damagedMarkers.has(key)) return null;
          const R = CHRONIC_RADIUS * (0.85 + 0.35 * damage.intensity);
          return (
            <g key={`dmg-${key}`}>
              <circle cx={m.cx} cy={m.cy} r={R * 1.15} fill="url(#damageGlow)" />
              <circle
                cx={m.cx}
                cy={m.cy}
                r={R}
                fill="none"
                stroke={`rgba(153, 27, 27, ${0.55 + 0.4 * damage.intensity})`}
                strokeWidth="0.75"
                strokeDasharray="1.8 1"
              />
              <circle
                cx={m.cx}
                cy={m.cy}
                r={Math.max(2.8, R * 0.16)}
                fill={`rgba(220, 38, 38, ${0.55 + 0.35 * damage.intensity})`}
                stroke="rgba(254, 202, 202, 0.85)"
                strokeWidth="0.3"
              />
            </g>
          );
        })}

        {Object.entries(ZONE_MARKERS).map(([key, m]) => (
          <HotspotCircle
            key={key}
            id={key}
            cx={m.cx}
            cy={m.cy}
            r={m.r}
            t={regionIntensity[key] ?? 0}
          />
        ))}

        {SATELLITES.map((s, i) => {
          const t = (regionIntensity[s.parent] ?? 0) * s.scale;
          const parent = ZONE_MARKERS[s.parent];
          return (
            <HotspotCircle
              key={`sat-${i}`}
              id={`sat-${i}`}
              cx={s.cx}
              cy={s.cy}
              r={parent.r * 0.72}
              t={t}
              showCore={t > 0.25}
            />
          );
        })}

        {Object.entries(ZONE_MARKERS).map(([key, m]) => {
          const t = regionIntensity[key] ?? 0;
          const radius = spotRadius(m.r, Math.max(t, 0.15));
          return (
            <text
              key={`lbl-${key}`}
              x={m.cx}
              y={m.cy + radius * 0.55 + 3.4}
              textAnchor="middle"
              fontSize="2.2"
              fill="rgba(40,40,40,0.78)"
              fontFamily="system-ui, sans-serif"
              fontWeight="600"
            >
              {m.label}
            </text>
          );
        })}
      </svg>

      {typeof riskIndex === "number" && (
        <div className="absolute top-2 right-2 text-right bg-white/80 backdrop-blur-sm px-2.5 py-1.5 rounded shadow-sm ring-1 ring-black/5">
          <p className="text-[9px] uppercase tracking-widest text-[#666]">RRI</p>
          <p className="text-2xl font-bold tracking-tighter text-[#0a0a0a]">{riskIndex.toFixed(0)}</p>
        </div>
      )}
    </div>
  );
}
