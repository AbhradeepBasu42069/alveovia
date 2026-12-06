import { Link } from "react-router-dom";
import { MODEL_EXPLANATIONS } from "../lib/modelExplanations";

const DATASETS = [
  { name: "Open-Meteo CAMS", resolution: "~11 km", use: "Regional PM2.5, PM10, NO₂, O₃, dust, AQI", live: "Forecast + near-real-time model" },
  { name: "Open-Meteo ERA5/GFS", resolution: "~11 km", use: "Temperature, humidity, wind, boundary-layer height", live: "Forecast up to 16 days" },
  { name: "OpenStreetMap", resolution: "Street", use: "Road network, buildings, land use for dispersion", live: "Static (monthly cache)" },
  { name: "OSRM", resolution: "Road", use: "Route snapping and alternatives", live: "On-demand routing" },
  { name: "Cached local roads (pre-baked)", resolution: "Segment", use: "Fast local road clipping for simulation", live: "Bundled JSON" },
  { name: "NASA FIRMS", resolution: "1 km", use: "Fire/smoke hazard alerts near route", live: "Optional MAP_KEY" },
  { name: "TomTom Traffic", resolution: "Segment", use: "Live traffic flow overlay on map", live: "Requires API key" },
  { name: "UCI Beijing / De Vito", resolution: "Station", use: "Offline ML training only — not used at runtime for live dose", live: "Training corpus" },
];

const MODELS = [
  { name: "Hyperlocal fusion (physics)", data: "CAMS + OSM + weather", role: "Briggs/CALINE line-source downscaling to kerb-level concentrations", type: "Physics" },
  { name: "ICRP-66 deposition", data: "Concentration + ventilation", role: "24-generation particle deposition per commute step", type: "Physics" },
  { name: "Digital Lung Twin ODE", data: "Deposition time series", role: "9-compartment state, inflammation cascade, RRI/LBI/CBI", type: "Physics" },
  { name: "Anatomical Lung Twin view", data: "regional_burden_ug + phenotype", role: "Medical wireframe with ICRP-66 regional hotspots and phenotype damage rings", type: "Visualisation" },
  { name: "Physics-ML spatial correction", data: "Urban CAMS spatial panel", role: "Bounded ±40% PM residual on physics output", type: "ML" },
  { name: "Climate-Seasonal Graph Kriging (CSGK)", data: "Route nodes + Open-Meteo weather/PM", role: "Novel NumPy graph kriging for 3–5 day route PM with climate/season features; ±40% CAMS blend", type: "Physics-informed forecast" },
  { name: "Health forecast engine", data: "CSGK + CAMS + twin", role: "3/5-day RRI projection with twin forward integration and climate/season cards", type: "Physics + forecast" },
  { name: "Hazard scanner", data: "CAMS + FIRMS", role: "Route corridor alerts for AQI spikes and fire", type: "Rules + API" },
  { name: "Exact XAI attribution", data: "Exposure steps", role: "Mass-conserving dose decomposition by activity/source/region", type: "Analytical" },
  { name: "TFT / Kriging GNN / Fingerprint", data: "Open-Meteo panel", role: "Optional extended ML — artifacts in backend/artifacts", type: "ML (optional)" },
];

export default function ProjectDocsPage() {
  return (
    <div className="min-h-screen bg-[#f7f4ef] text-[#0a0a0a]">
      <header className="hairline-b px-6 py-4 flex justify-between items-center bg-white">
        <Link to="/" className="font-display font-bold tracking-tighter">ALVEOVIA</Link>
        <Link to="/login" className="text-sm hairline px-4 py-1.5">Enter app</Link>
      </header>

      <article className="max-w-4xl mx-auto px-6 py-12 space-y-12">
        <section>
          <h1 className="font-display text-4xl font-bold tracking-tighter leading-none">Project documentation</h1>
          <p className="mt-4 text-[#444] leading-relaxed">
            ALVEOVIA is a software-only Digital Lung Twin for urban commuters worldwide. It combines atmospheric
            dispersion physics, aerosol dosimetry (ICRP-66), and a personalised state engine to translate
            modelled air pollution along your actual road route into respiratory risk metrics — not a
            single city-wide AQI number.
          </p>
        </section>

        <section>
          <h2 className="font-display text-2xl font-bold tracking-tighter mb-4">Datasets</h2>
          <div className="overflow-x-auto panel">
            <table className="w-full text-sm">
              <thead>
                <tr className="hairline-b text-left text-xs uppercase tracking-widest text-[#666]">
                  <th className="p-3">Source</th>
                  <th className="p-3">Resolution</th>
                  <th className="p-3">Use in ALVEOVIA</th>
                  <th className="p-3">Live?</th>
                </tr>
              </thead>
              <tbody>
                {DATASETS.map((d) => (
                  <tr key={d.name} className="hairline-b last:border-0">
                    <td className="p-3 font-medium">{d.name}</td>
                    <td className="p-3 text-[#666]">{d.resolution}</td>
                    <td className="p-3 text-[#444]">{d.use}</td>
                    <td className="p-3 text-[#666]">{d.live}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section>
          <h2 className="font-display text-2xl font-bold tracking-tighter mb-4">Models</h2>
          <div className="space-y-4">
            {MODELS.map((m) => (
              <div key={m.name} className="panel p-5 bg-white">
                <div className="flex items-start justify-between gap-4">
                  <h3 className="font-semibold">{m.name}</h3>
                  <span className="text-[10px] uppercase tracking-widest hairline px-2 py-0.5 shrink-0">{m.type}</span>
                </div>
                <p className="text-xs text-[#666] mt-1">Data: {m.data}</p>
                <p className="text-sm text-[#444] mt-2 leading-relaxed">{m.role}</p>
                {MODEL_EXPLANATIONS[m.name] && (
                  <div className="mt-4 pt-4 hairline-t">
                    <p className="text-xs uppercase tracking-widest text-[#666] mb-2">Detailed explanation</p>
                    <p className="text-sm text-[#333] leading-relaxed whitespace-pre-line">{MODEL_EXPLANATIONS[m.name]}</p>
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>

        <section>
          <h2 className="font-display text-2xl font-bold tracking-tighter mb-4">Digital Lung Twin (UI)</h2>
          <div className="panel p-5 bg-white space-y-3 text-sm text-[#333] leading-relaxed">
            <p>
              After a route simulation, the <strong className="text-[#0a0a0a]">Lung Twin</strong> page shows a
              medical-style anatomical wireframe of the airway tree. It visualises the same ICRP-66
              regional deposition already computed by the engine (<code className="text-xs">extrathoracic</code>,{" "}
              <code className="text-xs">bronchial</code>, <code className="text-xs">bronchiolar</code>,{" "}
              <code className="text-xs">alveolar</code>) as coloured hotspots on the anatomy, plus dashed maroon
              rings for literature-typical chronic sites associated with the selected phenotype (e.g. upper-lobe
              pattern for COPD / smoking; airway walls for asthma).
            </p>
            <p>
              The Results page still includes the original generation-burden wireframe panel — nothing was removed.
              Lung Twin is an additional anatomical view for reviewers and users who need to see <em>where</em>{" "}
              trip dose lodges. It is lightweight (static wireframe image + SVG overlays; no Three.js).
            </p>
          </div>
        </section>

        <section>
          <h2 className="font-display text-2xl font-bold tracking-tighter mb-4">User flow</h2>
          <ol className="list-decimal list-inside space-y-2 text-sm text-[#444]">
            <li>Land on homepage → read novelty and flow</li>
            <li>Sign in (mock) → enter health profile (age, gender, phenotype, vehicle)</li>
            <li>Build route on the map (search source/destination or click waypoints; Continue keeps snapped roads)</li>
            <li>Configure trip → Build Digital Twin (simulation ~5–15 s)</li>
            <li>Results: map AQI, RRI, AI insight, attribution, static lung wireframe</li>
            <li>Lung Twin: anatomical wireframe with regional µg hotspots and phenotype pattern</li>
            <li>Forecast: 3/5-day health outlook via CSGK + twin forward integration (climate &amp; season cards)</li>
            <li>Notifications: hazard scan (AQI spikes, optional fire alerts)</li>
          </ol>
          <pre className="mt-6 panel p-4 text-[11px] font-mono text-[#333] overflow-x-auto">{`┌─────────┐    ┌──────────┐    ┌─────────────┐
│ Landing │───▶│  Login   │───▶│ Onboarding  │
└─────────┘    └──────────┘    └──────┬──────┘
                                      │
                    ┌─────────────────▼─────────────────┐
                    │  Map: search or waypoints → OSRM  │
                    └─────────────────┬─────────────────┘
                                      │
                    ┌─────────────────▼─────────────────┐
                    │  CAMS + hyperlocal + twin engine  │
                    └─────────────────┬─────────────────┘
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        ▼                             ▼                             ▼
  ┌──────────┐                 ┌──────────┐                 ┌──────────────┐
  │ Results  │──▶ Lung Twin    │ Forecast │ (CSGK 3/5-day)  │ Notifications│
  └──────────┘                 └──────────┘                 └──────────────┘`}</pre>
        </section>

        <section className="hairline-t pt-8">
          <p className="font-semibold">Abhradeep Basu — 23BCE0713</p>
          <p className="text-sm text-[#666] mt-1">AI-Powered Digital Lung Twin for Personalized Pollution Exposure and Respiratory Risk Prediction</p>
        </section>
      </article>
    </div>
  );
}
