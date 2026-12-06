const SECTIONS = [
  {
    id: "problem",
    title: "The Problem",
    content: `Existing air quality apps broadcast a single city-wide Air Quality Index (AQI = 150) that fails to capture how pollution actually affects *you*. An AQI of 150 impacts a stationary office worker, an outdoor cyclist, and an asthma patient in drastically different ways.

Three critical gaps exist in current systems:

**Variable Exertion** — An outdoor cyclist absorbs significantly more particulate matter than a stationary office worker, despite the same AQI. Minute ventilation scales from ~8 L/min at rest to 80+ L/min during vigorous exercise.

**Micro-Environments** — Generalized sensors ignore hyper-local variations: specific traffic corridors, street-canyon trapping, indoor cooking peaks, and underground metro rail dust.

**Baseline Vulnerability** — Current systems treat an elite athlete and an asthma patient as having identical risk thresholds, ignoring phenotype-specific deposition, clearance, and inflammatory response.`,
  },
  {
    id: "innovation",
    title: "The Innovation: Digital Lung Twin",
    content: `ALVEOVIA introduces a purely software-based paradigm shift — no physical sensors, no wearables, no hardware dependencies.

**Data Fusion** — Maps hyper-local environmental data (Open-Meteo CAMS reanalysis, OSM road networks, OSRM routing) over simulated daily mobility routes with CALINE-style line-source dispersion modelling.

**Dynamic State Engine** — Treats the lungs like a battery tracking particulate accumulation against physiological recovery over time, using a 9-compartment ICRP-66 particle transport network with clearance half-lives spanning 10 minutes to 19 years.

**Personalised Forecasting** — Temporal Fusion Transformer predicts 72-hour exposure trajectories with probabilistic quantiles, not point estimates.

**Explainable AI** — Mass-conserving exact attribution (not SHAP approximations) decomposes every microgram by activity, source, micro-environment, and lung region.`,
  },
  {
    id: "architecture",
    title: "System Architecture",
    content: `The pipeline flows through six integrated modules:

**Module 1: Hyperlocal Data Fusion** — Ingests PM2.5, PM10, NO₂, O₃, CO, SO₂ from Open-Meteo (no API key), meteorology including boundary-layer height, and OSM road networks. Downscales 11 km CAMS grid cells to street-level using Briggs urban Gaussian line-source dispersion with Pasquill-Gifford stability classification.

**Module 2: Human Behaviour Modelling** — Structured daily routines (home → commute → office → gym) with MET-based exertion scaling. Minute ventilation computed from the EPA Exposure Factors Handbook equations. Oronasal switching modelled at high ventilation rates.

**Module 3: Personal Exposure Engine** — ICRP-66 multi-path particle deposition across 24 Weibel airway generations. Hygroscopic growth correction (kappa-Koehler). Per-generation deposition map drives the 3D lung colour. Gradient-boosted dose surrogate for real-time counterfactual exploration.

**Module 4: Digital Lung Twin State Engine** — 9-compartment ICRP-66 ODE with matrix-exponential integration. Biological response cascade (signal → inflammation → antioxidant depletion). Lung Burden Index (LBI), Chronic Burden Index, and Respiratory Risk Index.

**Module 5: Forecasting & Optimisation** — TFT with variable selection and interpretable attention. Pareto-optimal day planner evaluating timing shifts, route changes, and mode substitutions against the physics engine.

**Module 6: XAI & 3D Visualization** — Exact mass-conserving attribution. Procedural bronchial tree with per-generation burden heatmap. Breathing animation tied to MET. GPU particle flow system.`,
  },
  {
    id: "science",
    title: "Scientific Foundation",
    content: `Every number in ALVEOVIA is traceable to published literature:

**Aerosol Mechanics** — Cunningham slip correction, Stokes-Einstein diffusion, gravitational settling (Hinds, Aerosol Technology). Hygroscopic growth via kappa-Koehler (Petters & Kreidenweis 2007).

**Deposition** — ICRP Publication 66 regional efficiency curves. Yeh & Schum (1980) impaction at bifurcations. Gormley-Kennedy diffusional deposition. Multi-path tidal bolus tracking across 24 Weibel generations.

**Ventilation** — EPA Exposure Factors Handbook Ch. 6. Hey (1966) tidal volume relation. Niinimaa (1980) oronasal switching. 2011 Compendium of Physical Activities MET values.

**Clearance** — ICRP-66 Table 17 transport rates: ET2 (10 min), BB1 (1.7 h), AI2 (700 d), AI3 (7000 d). Phenotype-modulated for asthma, COPD, smoking.

**Health Translation** — GEMM concentration-response (Burnett et al. 2018). ESCAPE cohort FEV1 decline slopes. Oxidative potential weighting (Bates et al. 2019).

**Dispersion** — Briggs (1973) urban dispersion coefficients. CALINE4 line-source model. Karner et al. (2010) near-road decay synthesis.`,
  },
  {
    id: "ml",
    title: "Machine Learning Models",
    content: `Four ML models, each serving a distinct purpose:

**1. Spatio-Temporal Kriging GNN** — Inductive graph attention network (IGNNK training scheme) with atmospheric edge features (wind alignment, transport time, distance). Estimates pollution at arbitrary coordinates from monitoring network data. Trained on UCI Beijing Multi-Site (12 stations × 4 years).

**2. Temporal Fusion Transformer** — Probabilistic 72-hour forecast with known-future covariates (boundary-layer height, wind, radiation). Variable selection weights and shared-value attention provide built-in interpretability. Quantile outputs (10th–90th percentile).

**3. Pollution Fingerprinting** — Two-stage receptor model: NMF factorisation + LightGBM emulator. Attributes PM2.5 to traffic, biomass, industrial, dust, construction, and photochemical sources from multi-pollutant ratio patterns.

**4. Dose Surrogate (XGBoost/LightGBM)** — Physics-informed emulator of the full deposition pipeline. Enables real-time SHAP attribution and counterfactual exploration at microsecond latency. Trained on 30,000 Latin-hypercube samples of the mechanistic engine.`,
  },
  {
    id: "novelty",
    title: "What Makes This Novel",
    content: `No existing system combines all of the following:

1. **ICRP-66 per-generation deposition** driving a real-time 3D lung colour map — not a scalar risk score painted on a generic model
2. **Physics-based street-level downscaling** (CALINE dispersion + OSM roads) fused with personal mobility — not city-wide AQI
3. **9-compartment clearance ODE** with phenotype-modulated rates — not a single exponential "recovery" term
4. **Oxidative potential weighting** distinguishing diesel soot from construction dust — not mass-only metrics
5. **Exact mass-conserving XAI** from the exposure walk — not post-hoc SHAP on a black box
6. **Pareto-optimal behavioural planning** re-running the physics engine for each candidate — not heuristic rules
7. **Lifetime burden seeding** from age and exposure history — not a twin that starts empty
8. **Hygroscopic growth correction** in the deposition model — routinely ignored by exposure calculators
9. **Oronasal switching** during exertion — why cyclists get more coarse particles than pedestrians
10. **Probabilistic TFT forecasting** with built-in variable selection — not LSTM point estimates`,
  },
  {
    id: "stack",
    title: "Technology Stack",
    content: `**Backend** — Python 3.12, FastAPI, NumPy, SciPy, Pandas, Scikit-learn, LightGBM, XGBoost, SHAP, PyTorch

**Data Sources** — Open-Meteo Air Quality API (free, no key), OpenStreetMap Overpass, OSRM routing, UCI Beijing Multi-Site Air Quality, UCI De Vito Air Quality

**Frontend** — React 19, TypeScript, Vite, Tailwind CSS 4, React Three Fiber, Drei, Recharts, Zustand

**3D Graphics** — Procedural Weibel Model A bronchial tree (24 generations), per-generation burden heatmap, GPU particle flow, breathing animation, MeshPhysicalMaterial with transmission

**Database** — SQLite (zero-config), with PostgreSQL support via environment variable`,
  },
  {
    id: "metrics",
    title: "Key Metrics",
    content: `**Lung Burden Index (LBI)** — 0–100 acute physiological load combining inflammation, oxidative stress, and conducting-airway deposited mass.

**Chronic Burden Index** — 0–100 retained alveolar burden, seeded from birth with age-specific breathing (EPA EFH), phenotype clearance and the route's past-year CAMS PM2.5; 50 = a healthy 40-year-old at India's annual standard (40 µg/m³).

**Respiratory Risk Index (RRI)** — 0–100 combined acute + chronic, phenotype-susceptibility-adjusted.

**Lifetime Alveolar Burden** — Retained insoluble particle mass (mg) behind the Chronic Burden Index.

**Clearance Half-Life** — Mass-weighted effective half-life of current thoracic burden.

**Equivalent Ambient PM2.5** — The ambient concentration that would produce your actual deposited dose in a reference adult — the number epidemiology coefficients can be applied to.`,
  },
  {
    id: "author",
    title: "Author & Institution",
    content: `**Abhradeep Basu** — 23BCE0713

AI-Powered Digital Lung Twin for Personalized Pollution Exposure and Respiratory Risk Prediction.

A capstone project demonstrating the integration of atmospheric dispersion physics, aerosol dosimetry, compartment pharmacokinetics, machine learning, and interactive 3D scientific visualization into a single software-only platform that models individual respiratory burden from public environmental data and structured behavioural input.`,
  },
];

export default function AboutProject() {
  return (
    <div className="p-6 max-w-4xl mx-auto overflow-y-auto h-full">
      <div className="mb-8">
        <h1 className="text-3xl font-bold gradient-text mb-2">ALVEOVIA</h1>
        <p className="text-lg text-slate-300">AI-Powered Digital Lung Twin</p>
        <p className="text-sm text-slate-400 mt-1">
          Personalized Pollution Exposure &amp; Respiratory Risk Prediction
        </p>
      </div>

      <nav className="flex flex-wrap gap-2 mb-8">
        {SECTIONS.map((s) => (
          <a
            key={s.id}
            href={`#${s.id}`}
            className="text-xs px-3 py-1.5 rounded-full glass text-slate-300 hover:text-cyan-400 transition-colors"
          >
            {s.title}
          </a>
        ))}
      </nav>

      <div className="space-y-8">
        {SECTIONS.map((section) => (
          <section key={section.id} id={section.id} className="glass rounded-2xl p-6">
            <h2 className="text-xl font-semibold text-slate-100 mb-4 border-b border-slate-700/50 pb-2">
              {section.title}
            </h2>
            <div className="text-sm text-slate-300 leading-relaxed space-y-3 whitespace-pre-line">
              {section.content.split("\n\n").map((para, i) => {
                const html = para
                  .replace(/\*\*(.*?)\*\*/g, '<strong class="text-slate-100">$1</strong>')
                  .replace(/\*(.*?)\*/g, '<em class="text-cyan-300/80">$1</em>');
                return <p key={i} dangerouslySetInnerHTML={{ __html: html }} />;
              })}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
