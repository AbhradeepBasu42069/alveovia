import { Activity, Brain, MapPin, Route, Sparkles, Wind } from "lucide-react";
import { Link } from "react-router-dom";
import { useAppStore } from "../store/useAppStore";
import LeafletRouteMap from "../components/map/LeafletRouteMap";
import StaticLungPanel from "../components/StaticLungPanel";
import { buildTwinExplanation, pickAiInsight } from "../lib/insights";
import { buildHealthExpectations } from "../lib/healthExpectations";
import type { AlternativeRoute, AttributionItem, RouteSimulateResponse, TwinMetrics } from "../types/api";

function riskClass(v: number) {
  if (v < 30) return "text-emerald-400";
  if (v < 60) return "text-amber-400";
  return "text-rose-400";
}

function RiskRing({ value, label, hint }: { value: number; label: string; hint: string }) {
  const r = 40;
  const circ = 2 * Math.PI * r;
  const clamped = Math.min(100, Math.max(0, value));
  const offset = circ - (clamped / 100) * circ;
  const color = clamped < 30 ? "#16a34a" : clamped < 60 ? "#ca8a04" : "#dc2626";
  return (
    <div className="flex flex-col items-center text-center max-w-[110px]">
      <div className="relative">
        <svg width="96" height="96" className="-rotate-90">
          <circle cx="48" cy="48" r={r} fill="none" stroke="#e5e0d8" strokeWidth="7" />
          <circle cx="48" cy="48" r={r} fill="none" stroke={color} strokeWidth="7"
            strokeDasharray={circ} strokeDashoffset={offset} strokeLinecap="round" />
        </svg>
        <p className="absolute inset-0 flex items-center justify-center text-xl font-bold" style={{ color }}>
          {clamped.toFixed(0)}
        </p>
      </div>
      <p className="text-xs text-[#333] font-medium mt-1">{label}</p>
      <p className="text-[10px] text-[#666] leading-tight mt-0.5">{hint}</p>
    </div>
  );
}

function ExplainCard({
  icon: Icon, title, value, unit, body, accent = "cyan",
}: {
  icon: typeof Activity;
  title: string;
  value: string;
  unit?: string;
  body: string;
  accent?: "cyan" | "purple" | "amber" | "rose";
}) {
  const border = { cyan: "border-[#0d3b3b]", purple: "border-purple-700", amber: "border-amber-600", rose: "border-rose-600" }[accent];
  const iconColor = { cyan: "text-[#0d3b3b]", purple: "text-purple-700", amber: "text-amber-700", rose: "text-rose-700" }[accent];
  return (
    <div className={`panel rounded-xl p-4 border-l-4 ${border} bg-white`}>
      <div className="flex items-start gap-3">
        <Icon size={18} className={`${iconColor} flex-shrink-0 mt-0.5`} />
        <div className="min-w-0">
          <p className="text-xs text-[#666]">{title}</p>
          <p className="text-lg font-semibold text-[#0a0a0a]">
            {value} {unit && <span className="text-xs text-[#666] font-normal">{unit}</span>}
          </p>
          <p className="text-[11px] text-[#444] mt-1.5 leading-relaxed">{body}</p>
        </div>
      </div>
    </div>
  );
}

function RouteCompareTable({ route, alt }: { route: RouteSimulateResponse["route"]; alt: AlternativeRoute }) {
  const rows = [
    { label: "Distance", yours: `${route.distance_km.toFixed(1)} km`, alt: alt.distance_km != null ? `${alt.distance_km.toFixed(1)} km` : "—", better: (alt.distance_delta_km ?? 0) > 0 },
    { label: "Duration", yours: `${route.duration_minutes.toFixed(0)} min`, alt: alt.duration_minutes != null ? `${alt.duration_minutes.toFixed(0)} min` : "—", better: (alt.duration_delta_min ?? 0) > 0 },
    { label: "PM2.5 deposited", yours: `${route.deposited_ug.toFixed(0)} µg`, alt: alt.deposited_ug != null ? `${alt.deposited_ug.toFixed(0)} µg` : "—", better: alt.is_better },
  ];
  return (
    <div className="overflow-hidden rounded-lg border border-[#d4d0c8] bg-white">
      <table className="w-full text-xs">
        <thead>
          <tr className="bg-[#f0ece4] text-[#666]">
            <th className="text-left p-2 font-medium">Metric</th>
            <th className="text-right p-2 font-medium text-[#0d3b3b]">Your route</th>
            <th className="text-right p-2 font-medium text-[#0a0a0a]">Alternative</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label} className="border-t border-[#e5e0d8]">
              <td className="p-2 text-[#333]">{r.label}</td>
              <td className="p-2 text-right text-[#0a0a0a]">{r.yours}</td>
              <td className={`p-2 text-right ${r.better ? "text-emerald-700" : "text-[#333]"}`}>{r.alt}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function AttributionList({ title, items }: { title: string; items: AttributionItem[] }) {
  if (!items?.length) return null;
  return (
    <div className="panel rounded-xl p-4 bg-white">
      <p className="text-xs font-medium text-[#333] mb-2 flex items-center gap-1.5">
        <Brain size={14} className="text-purple-700" /> {title}
      </p>
      <div className="space-y-2">
        {items.map((s) => (
          <div key={s.key}>
            <div className="flex justify-between text-xs mb-0.5">
              <span className="text-[#333]">{s.label}</span>
              <span className="text-[#0d3b3b] font-medium">{(s.share * 100).toFixed(0)}%</span>
            </div>
            {s.detail && <p className="text-[10px] text-[#666]">{s.detail}</p>}
            <div className="h-1.5 bg-[#e5e0d8] rounded-full mt-1 overflow-hidden">
              <div className="h-full bg-purple-600/70 rounded-full" style={{ width: `${s.share * 100}%` }} />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function buildMetricExplanations(m: TwinMetrics, result: RouteSimulateResponse) {
  const inh = result.exposure?.total_inhaled_ug as Record<string, number> | undefined;
  const dep = result.exposure?.total_deposited_ug as Record<string, number> | undefined;
  const tripDep = m.deposited_today_ug || result.route.deposited_ug;
  const tripInh = (inh?.pm2_5 ?? 0) > 0 ? inh!.pm2_5! : tripDep / 0.25;
  const mins = result.route.duration_minutes.toFixed(0);
  const mode = result.route.vehicle_label;
  const lifetimePm = (result.geo ?? result.vellore)?.lifetime_pm25;
  const lifetimeText = lifetimePm != null ? `${lifetimePm.toFixed(0)} µg/m³` : "the local long-term level";
  const refUg = result.geo?.cbi_reference_ug;
  const refMg = refUg ? `${(refUg / 1000).toFixed(1)} mg` : "that of a healthy 40-year-old at 40 µg/m³";
  return {
    lbi: `Acute load index (0–100) from PM2.5 deposited during your ${mins}-minute ${mode} trip along ${result.route.distance_km.toFixed(1)} km, weighted by inflammation and bronchial burden. Higher = more immediate physiological stress on this commute.`,
    cbi: `Particle load retained in your alveoli, built up since birth with age-specific breathing and your phenotype's clearance at this location's long-term PM2.5 (${lifetimeText}, past-year CAMS mean). 50 = the load of a healthy 40-year-old who has always breathed India's annual standard (40 µg/m³); higher values mean more retained mass. Today's ${mode} trip adds only a small increment.`,
    rri: `Combined Respiratory Risk Index for this trip: 62% acute lung burden + 38% chronic burden, adjusted for your phenotype. This is your headline risk score for the simulated commute — not a whole-day average.`,
    deposited: `Total PM2.5 mass deposited in your airways during this ${mins}-minute ${mode} trip, computed with ICRP-66 deposition across 24 airway generations while travelling the pollution field sampled at ${result.route_pollution?.length ?? 25} points along your route.`,
    alveolar: `Particles that reached deep alveolar sacs during this trip only (${(m.regional_burden_ug?.alveolar ?? 0).toFixed(2)} µg). Lifetime retained alveolar load is tracked separately for chronic burden.`,
    inflammation: `Biological response cascade (signal → inflammation → antioxidant depletion) driven by redox-weighted dose from this commute. Values above 100% indicate an elevated acute inflammatory response to today's ${mode} exposure.`,
    lifetime: `Insoluble particle mass retained in the gas-exchange region, accumulated at ${lifetimeText} over your lifetime and advanced through today's trip. It is the quantity behind the Chronic Burden Index; the benchmark load that scores 50 is ${refMg}.`,
    inhaled: `During ${mins} min of ${mode}, you inhaled ~${tripInh.toFixed(0)} µg PM2.5. Deposition fraction depends on breathing rate (MET from ${mode}) and particle size along each road segment.`,
    depositedTotal: `Of inhaled mass on this trip, ~${tripDep.toFixed(1)} µg PM2.5 was deposited in lung tissues (rest exhaled or swallowed).`,
  };
}

export default function ResultsPage() {
  const { result, loading } = useAppStore();
  const m = result?.metrics;
  const attr = result?.attribution;
  const alt = result?.alternative_route;

  if (loading) {
    return (
      <div className="flex items-center justify-center h-full">
        <div className="w-10 h-10 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin" />
      </div>
    );
  }

  if (!result || !m) {
    return (
      <div className="flex items-center justify-center h-full text-slate-400 text-sm">
        Draw a route and run simulation to see your Digital Lung Twin.
      </div>
    );
  }

  const exp = buildMetricExplanations(m, result);
  const aiInsight = pickAiInsight(result);
  const twinExplain = buildTwinExplanation(result);
  const healthExpect = buildHealthExpectations(result);
  const tripAlveolar = m.regional_burden_ug?.alveolar ?? 0;
  const waypointsFromRoute = result.route.waypoints.map(([lat, lon]) => ({
    latitude: lat, longitude: lon,
  }));

  return (
    <div className="h-full overflow-y-auto bg-[#f7f4ef]">
      <div className="p-4 space-y-4 max-w-6xl mx-auto">
        <div className="panel p-4 border-l-4 border-[#0d3b3b]">
          <p className="text-base font-medium text-[#0a0a0a]">{result.recommendation}</p>
          <p className="text-xs text-[#666] mt-1 flex flex-wrap gap-x-3 gap-y-1">
            <span>{result.route.vehicle_label}</span>
            <span>{result.route.distance_km.toFixed(1)} km</span>
            <span>{result.route.duration_minutes.toFixed(0)} min</span>
            <span>RRI {m.respiratory_risk_index.toFixed(0)}</span>
          </p>
        </div>

        {/* Map + route comparison */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-7 panel rounded-2xl overflow-hidden min-h-[320px] flex flex-col bg-white">
            <div className="px-4 py-2 border-b border-[#d4d0c8] flex items-center gap-2">
              <MapPin size={14} className="text-[#0d3b3b]" />
              <span className="text-xs font-medium text-[#333]">Your route vs alternative</span>
            </div>
            <div className="flex-1 min-h-[280px]">
              <LeafletRouteMap
                center={{
                  lat: (result.geo ?? result.vellore)?.center?.[0] ?? 20,
                  lon: (result.geo ?? result.vellore)?.center?.[1] ?? 0,
                }}
                waypoints={waypointsFromRoute}
                editable={false}
                routeGeometry={result.route.geometry}
                alternativeRoute={alt}
                routePollution={result.route_pollution}
              />
            </div>
          </div>

          <div className="lg:col-span-5 space-y-3">
            <div className="panel rounded-2xl p-4 bg-white">
              <p className="text-xs font-medium text-[#333] mb-2 flex items-center gap-1.5">
                <Route size={14} className="text-amber-700" /> Route comparison
              </p>
              {alt?.has_alternative && alt.geometry?.length ? (
                <>
                  <p className="text-[11px] text-[#666] mb-3 leading-relaxed">
                    {alt.comparison_type === "pollution" && "Black dashed line = lower PM2.5 exposure path from OSRM."}
                    {alt.comparison_type === "distance" && "Black dashed line = shorter direct path; your route may still win on air quality."}
                    {alt.comparison_type === "duration" && "Black dashed line = faster path; your route may still win on exposure."}
                    {(alt.comparison_type === "similar" || !alt.comparison_type) && "Black dashed line = nearest OSRM alternative for reference."}
                  </p>
                  <RouteCompareTable route={result.route} alt={alt} />
                </>
              ) : (
                <p className="text-xs text-[#666]">
                  No separate alternative path found — your snapped route matches the best direct road geometry between these points.
                </p>
              )}
            </div>
            {result.data_disclaimer && (
              <p className="text-[10px] text-[#888] px-1">{result.data_disclaimer}</p>
            )}

            <div className="rounded-xl p-4 bg-[#0d3b3b] text-[#e8f0f0] border border-[#0a2a2a]">
              <p className="text-xs uppercase tracking-widest text-[#a8c4c4] mb-2">What to expect — real-world effects</p>
              <p className="text-sm font-semibold text-white mb-3">{healthExpect.title}</p>
              <ul className="text-sm text-[#d4e8e8] space-y-1.5 list-disc list-inside leading-relaxed">
                {healthExpect.symptoms.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
              <p className="text-xs text-[#b8d0d0] mt-3 leading-relaxed border-t border-[#1a4a4a] pt-3">
                {healthExpect.advice}
              </p>
              <p className="text-[10px] text-[#8aa8a8] mt-2">Not medical advice — symptom likelihood from modelled dose and your RRI ({m.respiratory_risk_index.toFixed(0)}).</p>
            </div>
          </div>
        </div>

        {/* Lung twin + risk rings */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-5 rounded-2xl overflow-hidden min-h-[300px] relative border border-[#d4d0c8]">
            <div className="absolute top-3 left-3 z-10 bg-white/90 border border-[#d4d0c8] rounded px-3 py-2">
              <p className="text-[10px] text-[#666] uppercase tracking-wide">Digital Lung Twin</p>
            </div>
            <StaticLungPanel
              perGeneration={m.per_generation_burden_ug}
              riskIndex={m.respiratory_risk_index}
            />
          </div>

          <div className="lg:col-span-7 panel rounded-2xl p-5 bg-white">
            <p className="text-sm font-medium text-[#0a0a0a] mb-4">Risk indices — how we calculated them</p>
            <div className="flex flex-wrap justify-around gap-4">
              <RiskRing value={m.lung_burden_index} label="Lung Burden" hint="Today's acute load" />
              <RiskRing value={m.chronic_burden_index} label="Chronic Burden" hint="Lifetime retained dose" />
              <RiskRing value={m.respiratory_risk_index} label="Respiratory Risk" hint="Combined headline score" />
            </div>
            <div className="mt-4 space-y-2 text-[11px] text-[#444] leading-relaxed border-t border-[#e5e0d8] pt-3">
              <p><span className="text-[#0d3b3b] font-medium">LBI:</span> {exp.lbi}</p>
              <p><span className="text-emerald-700 font-medium">Chronic:</span> {exp.cbi}</p>
              <p><span className="text-amber-700 font-medium">RRI:</span> {exp.rri}</p>
            </div>
          </div>
        </div>

        <div className="flex justify-end">
          <Link
            to="/app/forecast"
            className="inline-flex items-center gap-2 px-4 py-2 border border-[#0a0a0a] text-sm font-medium hover:bg-[#0a0a0a] hover:text-white transition-colors"
          >
            View 3–15 day health outlook →
          </Link>
        </div>

        {/* AI insights */}
        <div className="panel rounded-2xl p-5 border border-purple-200 bg-purple-50/60">
          <p className="text-sm font-medium text-[#0a0a0a] mb-1 flex items-center gap-2">
            <Sparkles size={16} className="text-purple-700" /> AI insight — personalised for this trip
          </p>
          <p className="text-[10px] text-[#666] mb-3">
            Selected from 15 model-guided narratives based on your RRI, vehicle mode, AQI profile, and route comparison.
          </p>
          <p className="text-sm font-semibold text-purple-900 mb-2">{aiInsight.title}</p>
          <p className="text-[12px] text-[#333] leading-relaxed">{aiInsight.body}</p>
        </div>

        {/* Digital twin deep dive */}
        <div className="panel rounded-2xl p-5 border border-[#0d3b3b]/30 bg-white">
          <p className="text-sm font-medium text-[#0a0a0a] mb-3 flex items-center gap-2">
            <Brain size={16} className="text-[#0d3b3b]" /> How the Digital Lung Twin helps on this route
          </p>
          <p className="text-[12px] text-[#333] leading-relaxed mb-4">{twinExplain.summary}</p>
          <div className="space-y-4">
            {twinExplain.sections.map((sec) => (
              <div key={sec.heading} className="border-l-4 border-[#0d3b3b] pl-4">
                <p className="text-xs font-medium text-[#0d3b3b] mb-1">{sec.heading}</p>
                <p className="text-[11px] text-[#444] leading-relaxed">{sec.text}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Explainability metrics */}
        <div>
          <p className="text-sm font-medium text-[#0a0a0a] mb-3 flex items-center gap-2">
            <Wind size={16} className="text-[#0d3b3b]" /> Exposure analytics — what each number means
          </p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <ExplainCard icon={Activity} title="Deposited today" value={m.deposited_today_ug.toFixed(1)} unit="µg PM2.5" body={exp.deposited} />
            <ExplainCard icon={Activity} title="Alveolar (this trip)" value={tripAlveolar.toFixed(2)} unit="µg" body={exp.alveolar} accent="purple" />
            <ExplainCard icon={Activity} title="Inflammation index" value={Math.min(150, m.inflammation * 100).toFixed(0)} unit="%" body={exp.inflammation} accent="rose" />
            <ExplainCard icon={Activity} title="Lifetime alveolar burden" value={(m.alveolar_burden_ug / 1000).toFixed(1)} unit="mg" body={exp.lifetime} accent="amber" />
          </div>
          <p className="text-[11px] text-[#444] mt-3 panel rounded-lg p-3 bg-white">{exp.inhaled} {exp.depositedTotal}</p>
        </div>

        {/* Attribution */}
        {attr?.headline && (
          <div className="panel rounded-xl p-4 border-l-4 border-purple-600 bg-white">
            <p className="text-xs text-purple-800 font-medium mb-1">Exposure attribution — {result.route.vehicle_label}</p>
            <p className="text-sm text-[#0a0a0a]">{attr.headline}</p>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <AttributionList title="By activity" items={attr?.by_activity ?? []} />
          <AttributionList title="By emission source" items={attr?.by_source ?? []} />
          <AttributionList title="By micro-environment" items={attr?.by_micro_environment ?? []} />
        </div>

        {/* Regional deposition */}
        <div className="panel rounded-xl p-4 bg-white">
          <p className="text-xs font-medium text-[#333] mb-3">Deposition by lung region (ICRP-66 compartments)</p>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {Object.entries(m.regional_burden_ug).map(([region, ug]) => (
              <div key={region} className="bg-[#f0ece4] rounded-lg p-3 text-center border border-[#d4d0c8]">
                <p className="text-[10px] text-[#666] capitalize">{region}</p>
                <p className="text-lg font-semibold text-[#0d3b3b]">{ug.toFixed(2)}</p>
                <p className="text-[10px] text-[#888]">µg this trip</p>
              </div>
            ))}
          </div>
          <p className="text-[10px] text-[#666] mt-3">
            Extrathoracic = nose/throat; bronchial/bronchiolar = conducting airways; alveolar = gas-exchange region where particles persist longest.
          </p>
        </div>
      </div>
    </div>
  );
}
