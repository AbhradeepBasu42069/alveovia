export default function RriLineChart({
  series,
  activeDays,
}: {
  series: { day: number; rri: number }[];
  activeDays: number;
}) {
  const points = series.slice(0, activeDays);
  if (points.length < 2) return null;
  const w = 560;
  const h = 140;
  const pad = { t: 12, r: 16, b: 28, l: 36 };
  const maxRri = Math.max(20, ...points.map((p) => p.rri));
  const xs = points.map((_, i) => pad.l + (i / (points.length - 1)) * (w - pad.l - pad.r));
  const ys = points.map((p) => pad.t + (1 - p.rri / maxRri) * (h - pad.t - pad.b));
  const line = xs.map((x, i) => `${x},${ys[i]}`).join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-40" aria-label="Daily RRI line chart">
      <line x1={pad.l} y1={h - pad.b} x2={w - pad.r} y2={h - pad.b} stroke="#d4d0c8" />
      <line x1={pad.l} y1={pad.t} x2={pad.l} y2={h - pad.b} stroke="#d4d0c8" />
      {[0, 0.5, 1].map((f) => {
        const y = pad.t + f * (h - pad.t - pad.b);
        const val = Math.round(maxRri * (1 - f));
        return (
          <g key={f}>
            <line x1={pad.l} y1={y} x2={w - pad.r} y2={y} stroke="#f0ece4" strokeDasharray="4 4" />
            <text x={pad.l - 6} y={y + 4} textAnchor="end" fontSize="9" fill="#888">{val}</text>
          </g>
        );
      })}
      <polyline fill="none" stroke="#0d3b3b" strokeWidth="2.5" points={line} />
      {points.map((p, i) => (
        <g key={p.day}>
          <circle cx={xs[i]} cy={ys[i]} r="4" fill="#0d3b3b" />
          <text x={xs[i]} y={h - 8} textAnchor="middle" fontSize="9" fill="#666">{p.day}</text>
        </g>
      ))}
    </svg>
  );
}
