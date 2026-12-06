type Node = { id: string; label: string; x: number; y: number; w?: number };

const ROW1: Node[] = [
  { id: "landing", label: "Landing", x: 30, y: 30 },
  { id: "login", label: "Login", x: 170, y: 30 },
  { id: "profile", label: "Health profile", x: 310, y: 30 },
  { id: "route", label: "Build route", x: 480, y: 30 },
  { id: "osrm", label: "OSRM snap", x: 640, y: 30 },
];

const ROW2: Node[] = [
  { id: "cams", label: "Open-Meteo CAMS", x: 170, y: 130 },
  { id: "fusion", label: "Road downscaling", x: 360, y: 130 },
  { id: "deposition", label: "ICRP-66 walk", x: 550, y: 130 },
  { id: "twin", label: "Digital twin", x: 720, y: 130 },
];

const ROW3: Node[] = [
  { id: "results", label: "Results + AI", x: 360, y: 250 },
  { id: "forecast", label: "Forecast 3–15d", x: 550, y: 250 },
  { id: "notif", label: "Notifications", x: 720, y: 250 },
];

const EDGES: [string, string][] = [
  ["landing", "login"], ["login", "profile"], ["profile", "route"], ["route", "osrm"],
  ["osrm", "fusion"], ["cams", "fusion"], ["fusion", "deposition"], ["deposition", "twin"],
  ["twin", "results"], ["twin", "forecast"], ["twin", "notif"],
];

function center(n: Node) {
  const w = n.w ?? 130;
  return { cx: n.x + w / 2, cy: n.y + 22, w };
}

function pathBetween(a: Node, b: Node): string {
  const p = center(a);
  const q = center(b);
  const x1 = p.cx + p.w / 2;
  const y1 = p.cy;
  const x2 = q.cx - q.w / 2;
  const y2 = q.cy;
  if (Math.abs(y1 - y2) < 8) {
    return `M ${x1} ${y1} L ${x2} ${y2}`;
  }
  const midY = (y1 + y2) / 2;
  return `M ${x1} ${y1} L ${x1} ${midY} L ${x2} ${midY} L ${x2} ${y2}`;
}

export default function SystemFlowchart() {
  const nodes = [...ROW1, ...ROW2, ...ROW3];
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));

  return (
    <svg viewBox="0 0 900 310" className="w-full min-w-[720px] h-auto" aria-label="ALVEOVIA system flow">
      <defs>
        <marker id="flow-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
          <path d="M0,0 L7,3 L0,6 Z" fill="#0d3b3b" />
        </marker>
      </defs>

      <text x="30" y="18" fontSize="10" fill="#666" fontFamily="DM Sans, sans-serif">USER JOURNEY</text>
      <text x="170" y="118" fontSize="10" fill="#666" fontFamily="DM Sans, sans-serif">PHYSICS ENGINE</text>
      <text x="360" y="238" fontSize="10" fill="#666" fontFamily="DM Sans, sans-serif">OUTPUTS</text>

      {EDGES.map(([a, b]) => {
        const n1 = byId[a];
        const n2 = byId[b];
        if (!n1 || !n2) return null;
        return (
          <path
            key={`${a}-${b}`}
            d={pathBetween(n1, n2)}
            fill="none"
            stroke="#0d3b3b"
            strokeWidth="1.5"
            markerEnd="url(#flow-arrow)"
            opacity="0.55"
          />
        );
      })}

      {nodes.map((n) => {
        const w = n.w ?? 130;
        return (
          <g key={n.id}>
            <rect x={n.x} y={n.y} width={w} height={44} rx={2} fill="#fff" stroke="#0a0a0a" strokeWidth="1.2" />
            <text
              x={n.x + w / 2}
              y={n.y + 26}
              textAnchor="middle"
              fontSize="11"
              fill="#0a0a0a"
              fontFamily="DM Sans, sans-serif"
            >
              {n.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
