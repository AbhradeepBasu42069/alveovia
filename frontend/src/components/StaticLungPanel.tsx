interface StaticLungPanelProps {
  riskIndex: number;
  perGeneration?: number[];
}

function burdenColor(t: number): string {
  if (t < 0.33) return "#0d9488";
  if (t < 0.66) return "#d97706";
  return "#dc2626";
}

export default function StaticLungPanel({ riskIndex, perGeneration = [] }: StaticLungPanelProps) {
  const gens = perGeneration.length ? perGeneration.slice(0, 12) : Array(12).fill(0);
  const max = Math.max(...gens, 1e-9);

  return (
    <div className="relative w-full h-full min-h-[280px] flex items-center justify-center bg-[#f0ece4] overflow-hidden">
      <svg viewBox="0 0 400 320" className="w-full max-w-md h-auto opacity-90" aria-hidden>
        <defs>
          <linearGradient id="lungGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#0a0a0a" stopOpacity="0.08" />
            <stop offset="100%" stopColor="#0a0a0a" stopOpacity="0.2" />
          </linearGradient>
        </defs>
        {/* Left lobe wireframe */}
        <path
          d="M120 60 C80 80 60 120 70 180 C75 220 95 250 120 260 C140 268 155 250 160 220 C165 180 155 120 140 80 Z"
          fill="url(#lungGrad)"
          stroke="#0a0a0a"
          strokeWidth="1.2"
          fillOpacity="0.15"
        />
        {/* Right lobe */}
        <path
          d="M280 60 C320 80 340 120 330 180 C325 220 305 250 280 260 C260 268 245 250 240 220 C235 180 245 120 260 80 Z"
          fill="url(#lungGrad)"
          stroke="#0a0a0a"
          strokeWidth="1.2"
          fillOpacity="0.15"
        />
        {/* Trachea */}
        <line x1="200" y1="20" x2="200" y2="70" stroke="#0a0a0a" strokeWidth="2" />
        <line x1="200" y1="70" x2="140" y2="90" stroke="#0a0a0a" strokeWidth="1" />
        <line x1="200" y1="70" x2="260" y2="90" stroke="#0a0a0a" strokeWidth="1" />
        {/* Bronchial branches */}
        {[0, 1, 2, 3].map((i) => (
          <g key={i} stroke="#0a0a0a" strokeWidth="0.6" fill="none" opacity="0.5">
            <path d={`M${130 + i * 8} ${100 + i * 15} Q${110 + i * 5} ${140 + i * 20} ${100 + i * 10} ${180 + i * 15}`} />
            <path d={`M${270 - i * 8} ${100 + i * 15} Q${290 - i * 5} ${140 + i * 20} ${300 - i * 10} ${180 + i * 15}`} />
          </g>
        ))}
      </svg>

      {/* Generation burden bars */}
      <div className="absolute bottom-4 left-4 right-4">
        <p className="text-[9px] uppercase tracking-widest text-[#666] mb-1">Burden by generation</p>
        <div className="flex gap-0.5 items-end h-10">
          {gens.map((v, i) => (
            <div
              key={i}
              className="flex-1 rounded-t-sm transition-all"
              style={{
                height: `${Math.max(8, (v / max) * 100)}%`,
                background: burdenColor(v / max),
                opacity: 0.85,
              }}
              title={`Gen ${i + 1}: ${v.toFixed(3)} µg`}
            />
          ))}
        </div>
      </div>

      <div className="absolute top-4 right-4 text-right">
        <p className="text-[9px] uppercase tracking-widest text-[#666]">RRI</p>
        <p className="text-2xl font-bold text-[#0a0a0a] tracking-tighter">{riskIndex.toFixed(0)}</p>
      </div>
    </div>
  );
}
