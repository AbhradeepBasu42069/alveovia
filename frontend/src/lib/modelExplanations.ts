export const MODEL_EXPLANATIONS: Record<string, string> = {
  "Hyperlocal fusion (physics)": `Why: Regional air-quality models such as CAMS resolve pollution on an ~11 km grid. That is excellent for city-wide trends but blind to the kerb outside your college gate, where a bus idling can triple PM2.5 within metres. ALVEOVIA therefore cannot stop at the grid cell — it must downscale to the point where you actually breathe.

What: The hyperlocal fusion module takes Open-Meteo CAMS concentrations plus live weather (wind, boundary-layer height, radiation) and fuses them with OpenStreetMap geometry — road class, building heights, land use — around your route.

How: For each GPS sample along your snapped polyline, the engine classifies atmospheric stability (Pasquill–Gifford), then sums Gaussian line-source increments from every road within 600 m using Briggs urban dispersion curves. Street-canyon recirculation, vegetation scavenging, and industrial proximity terms are applied separately and reported in attribution so nothing is double-counted. The output is a street-level concentration field that feeds the deposition model. This is pure physics — no black-box ML at inference — which keeps results explainable and tied to meteorology you can verify on the map HUD.`,

  "ICRP-66 deposition": `Why: Knowing the air is "moderate" does not tell you how much PM2.5 lands in your lungs. Deposition depends on particle size, hygroscopic growth, breathing rate, and airway geometry. ICRP Publication 66 is the international standard for relating inhaled aerosol to regional lung dose across extrathoracic, bronchial, bronchiolar, and alveolar compartments.

What: For every simulation step along your commute, ALVEOVIA computes how much PM2.5 you inhale given your vehicle mode (walking raises minute ventilation far more than sitting in a closed car), then applies ICRP-66 regional deposition fractions across 24 Weibel airway generations.

How: The ExposureWalker integrates concentration × ventilation × deposition fraction at each time step along the route polyline. Hygroscopic correction adjusts diameter before deposition. Per-generation burden feeds the static lung wireframe bars on the Results page. Trip totals are summed into regional deposition cards — extrathoracic, bronchial, bronchiolar, alveolar — so you see where today's dose lodged, not lifetime retained mass. This separation matters: a short trip may deposit only micrograms in conducting airways while your chronic alveolar reservoir reflects years of urban background exposure seeded at simulation start.`,

  "Digital Lung Twin ODE": `Why: A single commute dose is not the whole story. Particles that reach alveoli persist for months to years; inflammation from a bad morning can elevate physiological stress for days. A digital twin must carry state forward, not just score one snapshot.

What: The twin is a nine-compartment ICRP-66 particle transport network coupled to a biological response cascade (oxidative signal → inflammation → antioxidant depletion). It produces the headline metrics you see: Lung Burden Index (acute), Chronic Burden Index (lifetime retained alveolar load), and Respiratory Risk Index (combined, phenotype-adjusted).

How: After each deposition event along the route, the engine advances compartment masses using matrix-exponential integration — stable even when clearance rates span six orders of magnitude. Inflammation and antioxidant states update from redox-weighted dose, weighted by emission source and lung region. RRI blends 62% acute LBI with 38% chronic CBI, scaled by asthma/COPD/smoking phenotype sensitivity. Pulmonary age delta inverts alveolar burden against cohort FEV1 decline slopes. The twin therefore answers: "Given who I am and what I just inhaled along this road, what is my integrated respiratory risk right now?"`,

  "Physics-ML spatial correction": `Why: Physics-based downscaling is structurally correct but can still mis-estimate local hotspots when CAMS under-reports dust on unpaved shoulders or when canyon effects are sharper than the road network encodes. A lightweight ML residual helps without replacing the physics engine.

What: A city-calibrated spatial correction model applies a bounded adjustment (±40%) to PM2.5 and PM10 after hyperlocal fusion, using latitude/longitude offsets from the urban core as features trained on Open-Meteo multi-point panels around representative urban panels.

How: At runtime, if artifacts exist in backend/artifacts/, the PhysicsMLEngine multiplies concentrations by a learned factor; if artifacts are missing, the correction is identity — the app still runs on pure physics. This design keeps ML subordinate: headlines always trace to mechanistic dose, while ML only nudges concentrations where historical CAMS–road patterns suggest systematic bias. Training is offline via scripts/the offline spatial-correction trainer; inference is a single JSON lookup, so laptop performance stays fast.`,

  "Health forecast engine": `Why: Commuters plan for the next few days, not only the next hour. Showing today's RRI alone misses whether tomorrow's boundary-layer collapse or a dust front will make the same route worse.

What: The forecast engine projects Respiratory Risk Index, LBI, and deposited µg for horizons of **3 and 5 days** by re-simulating your commute each day. Live Open-Meteo CAMS + weather feed **Climate-Seasonal Graph Kriging (CSGK)** — a NumPy graph model over your snapped-route nodes with wind-aware edges and climate/season features — then the digital twin integrates the resulting dose. CSGK corrections are bounded ±40% vs CAMS so mechanistic RRI stays trustworthy.

How: For each future day, CSGK adjusts the route PM field, the system builds a commute-only timeline at 08:00 IST, walks ICRP-66 deposition, advances twin state, and records metrics. Inflammation decays slightly between days to mimic recovery. The Forecast tab shows horizon snapshots, climate and season cards, trend labels, and a daily RRI line chart. Longer-horizon helpers remain in the backend for research, but the UI outlook is 3–5 days. This is not a clinical prognosis — it is a physics-consistent "what if you took this route every day under forecast air quality?" scenario.`,

  "Hazard scanner": `Why: Users need proactive awareness when modelled air quality spikes along their corridor or when fire activity could raise smoke PM — not only after they run a simulation.

What: The notification service polls Open-Meteo for current and next-day concentrations along your route centroid, compares against thresholds, and optionally queries NASA FIRMS for thermal anomalies within ~25 km when a MAP_KEY is configured.

How: On each poll (every 10 minutes from the UI), the backend returns a list of alert objects with severity, title, and body. If PM2.5 implies CPCB AQI above moderate or severe bands, you get a warning; if tomorrow's 08:00 forecast exceeds today by 25%, you get a spike alert; if no hazards are found, you still receive an "All clear" message so the bell is never empty. Fire alerts are best-effort without a FIRMS key. The bell dropdown in the app shell surfaces these without interrupting your workflow.`,

  "Exact XAI attribution": `Why: Users and reviewers ask "where did the dose come from?" Approximate SHAP on a surrogate would contradict the fact that ALVEOVIA can decompose dose exactly from the exposure walk.

What: Attribution partitions every microgram of deposited PM2.5 from the simulated trip by activity (motorbike vs sitting), emission source (traffic, dust, regional background), micro-environment (outdoor, bus, car cabin), and lung region.

How: Each exposure step already tracks inhaled mass, deposited mass, source mixture, and regional deposition. Attribution sums these with mass conservation — shares always sum to 100%. The headline on Results states which activity dominated (e.g., your 39-minute two-wheeler trip, not "940 minutes sitting"). Concentration-versus-exertion split shows whether breathing harder or dirtier air mattered more. This layer is analytical, not ML, which is why it is trustworthy for explaining a specific route to an examiner or clinician.`,

  "Anatomical Lung Twin view": `Why: Reviewers and users need to see where deposited mass sits in the airway tree — indices alone do not communicate anatomy.

What: The Lung Twin page renders a medical wireframe of trachea, bronchial tree, and lobes, then overlays (1) coloured hotspots sized by this-trip regional µg from ICRP-66 and (2) dashed maroon rings for phenotype-typical chronic sites (COPD/smoking upper lobes, asthma airways, rhinitis ET, etc.).

How: Hotspot intensities are normalised from metrics.regional_burden_ug. Phenotype rings come from a fixed literature map in the frontend. No 3D engine is used — a static high-detail wireframe plus SVG gradients keeps the page as fast as the rest of the app. The Results generation-burden panel remains unchanged.`,

  "Climate-Seasonal Graph Kriging (CSGK)": `Why: A city AQI forecast is not a personal route dose forecast. ALVEOVIA needs a fast, novel correction that respects the user's snapped polyline and live meteorology without loading a heavy PyTorch GNN at request time.

What: CSGK is ALVEOVIA's NumPy Climate-Seasonal Graph Kriging model. Nodes are sampled points on the commute; edges encode distance and wind alignment; node features include CAMS PM, temperature, humidity, precipitation, wind, and seasonal sin/cos(day-of-year). Output is route PM2.5 for each outlook day, blended with CAMS under a ±40% cap.

How: For each of days 1–5 (UI uses 3 and 5), CSGK scales that day's hours in the environment field, then the existing LungTwinEngine replays the commute. Climate and season cards on Forecast summarise the meteorology that drove the correction. Optional torch Kriging GNN / TFT modules remain available offline — CSGK is the live lightweight path.`,

  "TFT / Kriging GNN / Fingerprint": `Why: The lite runtime prioritises speed and explainability, but the research architecture includes learned models for spatial interpolation where monitors are sparse, probabilistic multi-day pollution forecasting, and source fingerprinting from multi-pollutant ratios.

What: Three optional ML modules live in backend/pneuma/ml/: a spatio-temporal Kriging GNN (IGNNK-style) for estimating concentrations between stations; a Temporal Fusion Transformer for quantile forecasts with known future weather covariates; and a fingerprinting emulator (NMF + gradient boosting) for attributing PM to traffic, biomass, industrial, and dust sources from ratio patterns.

How: These train on Open-Meteo reanalysis panels and optional UCI corpora — never mismatched-city corpora at live inference. Artifacts load only when present; the health endpoint reports which models are active. At runtime they augment, not replace, the physics pipeline. Live 3–5 day health outlook uses CSGK + twin by default; TFT/GNN remain optional for heavier deployments.`,
};
