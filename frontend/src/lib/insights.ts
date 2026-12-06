import type { RouteSimulateResponse } from "../types/api";

export interface AiInsight {
  id: string;
  title: string;
  body: string;
  tags: string[];
}

/** Fifteen detailed, hardcoded insight templates — one is selected per result. */
export const AI_INSIGHTS: AiInsight[] = [
  {
    id: "low_risk_clean_route",
    title: "Low respiratory load — your route is working for you",
    tags: ["rri_low", "aqi_good"],
    body:
      "Your Respiratory Risk Index sits in the lower band, which means today's commute is unlikely to trigger acute airway stress for a healthy adult. The Digital Lung Twin integrated PM2.5 concentrations sampled every few hundred metres along your snapped path, applied your vehicle's breathing rate (ventilation rises with exertion and mode), and deposited particles across 24 airway generations using ICRP-66 fractions. Most deposition stayed in the conducting airways where mucociliary clearance can remove particles within hours. The twin's alveolar compartment shows only a small incremental burden — the kind of dose that, repeated daily at this level, would take years to materially shift chronic indices. If you keep choosing routes with green-to-yellow AQI segments and avoid idling in traffic queues, this profile is sustainable for regular urban commuting.",
  },
  {
    id: "moderate_rri_watch_segments",
    title: "Moderate risk — hotspot segments deserve attention",
    tags: ["rri_moderate", "aqi_moderate"],
    body:
      "Your RRI places this trip in the moderate zone: not an emergency, but not negligible either. The twin's spatial walk shows that a minority of route length — often near major junctions, bus stands, or unpaved shoulders — contributed disproportionately to deposited mass because both concentration and minute-ventilation peaked there simultaneously. That is exactly what a digital twin is for: GPS alone cannot tell you that a 400-metre orange segment near a tertiary road cost more lung dose than two kilometres of quieter residential driving. Consider shifting departure by 15–20 minutes to miss peak diesel traffic, or nudging one waypoint to bypass the worst AQI cluster the map highlighted. The 3D lung colouring by generation should show slightly elevated bronchial burden — reversible if exposure frequency stays low.",
  },
  {
    id: "high_rri_urgent",
    title: "Elevated respiratory risk — act on the twin's spatial signal",
    tags: ["rri_high"],
    body:
      "An RRI in the upper band signals that this specific route, in this vehicle mode, delivered enough PM2.5 deposition to stress inflammatory pathways in the twin simulation. The model does not use a single city-average AQI; it downscales regional CAMS fields with road proximity, dust from surface type, and your micro-environment (open air vs partial cabin filtration). High RRI usually means either long duration in poor air, high breathing rate on a two-wheeler or walk, or both. The twin's inflammation index and acute Lung Burden Index are telling the same story. If an alternative path exists with lower deposited µg — even if longer — the comparison table quantifies the trade-off. For repeated commutes, switching mode (closed car with recirculation, bus with less direct exhaust intake) often beats shaving two minutes off travel time.",
  },
  {
    id: "two_wheeler_exposure",
    title: "Two-wheeler profile — ventilation amplifies roadside dose",
    tags: ["vehicle_two_wheeler"],
    body:
      "On a bike or scooter you travel in the same air parcel as car exhaust at close range, and the Digital Lung Twin applies a motorbike activity profile with materially higher minute ventilation than sitting in a cabin. That is why two-wheeler urban trips often show higher deposited µg per kilometre than the same distance in a closed car — not because the map is wrong, but because you inhale more air per minute while weaving through traffic. The twin captured this by coupling OSRM-snapped geometry with mode-specific MET and breathing equations, then integrating deposition in real time along the polyline. Practical takeaway: helmet and eye protection do not filter PM2.5; route choice and avoiding peak-hour arterials matter more. If your RRI is higher than expected for distance, the twin is correctly weighting exertion — not just pollution.",
  },
  {
    id: "auto_open_cabin",
    title: "Open auto-rickshaw — partial shielding, full traffic exposure",
    tags: ["vehicle_auto"],
    body:
      "Auto-rickshaw mode in ALVEOVIA uses a 'fresh air' cabin micro-environment: some wind flow reduces stagnation but does not provide HEPA-level filtration. The Digital Lung Twin still assigns a large outdoor fraction along your route, with modest attenuation compared to walking. Your deposition totals therefore track roadside PM2.5 closely, especially when stopped at signals behind diesel vehicles. The spatial AQI colouring on the map is the actionable layer — the twin translated those concentrations into µg deposited in bronchial vs alveolar regions. For this trip, check whether orange/red segments align with known commercial corridors or construction dust. If an alternative route trades distance for fewer high-AQI segments, the dose reduction percentage in the comparison panel is the figure to trust, because it re-ran the full exposure walk on the alternate geometry.",
  },
  {
    id: "car_ac_protection",
    title: "Closed car — cabin physics lowered your inhaled dose",
    tags: ["vehicle_car"],
    body:
      "Car (AC / closed) mode activates recirculation and infiltration parameters in the micro-environment model, reducing the fraction of outdoor PM2.5 that reaches your breathing zone. The Digital Lung Twin still counts exposure — infiltration is not zero, especially when idling with windows cracked or in stop-go traffic — but your deposited µg per kilometre should be lower than open modes for the same path. That is a structural insight only a physics-based twin provides: the identical yellow line on the map would mean different biological dose for a pedestrian. Use this result to sanity-check whether your chosen arterial shortcut actually saves time without pushing you through the dirtiest corridor; closed cabin helps, but a long idle queue on a primary road can still elevate bronchial deposition enough to register on LBI.",
  },
  {
    id: "bus_commute",
    title: "Bus mode — shared air, stops, and platform dust",
    tags: ["vehicle_bus"],
    body:
      "Bus travel blends outdoor platform exposure, door-open stops, and a bus interior micro-environment with its own infiltration and passenger load assumptions. The twin walked your route with bus activity MET — lower peak ventilation than walking, but often longer trip duration and time near kerbs where coarse dust resuspends. CPCB AQI along the map may spike near depots and markets; the deposition integral sums those spikes across every simulation step. If your attribution shows a high share from traffic or road-dust sources, that matches real bus-stop geometry in urban corridors. Compare with two-wheeler or car on the same endpoints: the twin lets you separate 'shorter trip, higher breathing rate' from 'longer trip, filtered air' — a decision maps cannot make alone.",
  },
  {
    id: "walking_high_dose",
    title: "Walking — highest ventilation, highest sensitivity to route AQI",
    tags: ["vehicle_walking"],
    body:
      "Walking maximizes minute ventilation per metre travelled and keeps you at exhaust height for the entire trip. The Digital Lung Twin therefore assigns walking commutes some of the highest per-kilometre deposited doses when AQI is even moderately elevated. Your 3D lung view should show more uniform generation colouring because deposition distributes across more airway levels at higher flow rates. This is not a reason to avoid walking — it is a reason to choose green segments deliberately. Shifting one waypoint off a primary road onto a parallel residential street can cut deposited µg more than increasing pace. The twin quantified that for your exact polyline; a fitness tracker or map ETA cannot.",
  },
  {
    id: "better_alt_exists",
    title: "A lower-exposure alternative exists — the twin measured it",
    tags: ["alt_better"],
    body:
      "Route optimisation here is not about distance or duration alone: OSRM proposed an alternative geometry, and ALVEOVIA re-simulated full particle deposition along that path with identical physiology and weather fields. The alternative's lower deposited µg means fewer micrograms reaching alveolar compartments where clearance is slow. The dashed line on the map is worth serious consideration — especially if dose reduction exceeds 10% while time penalty stays acceptable. The Digital Lung Twin's value is making that trade-off explicit in µg and RRI points, not just 'shorter vs longer.' If the recommendation banner already highlights exposure savings, treat that as a spatial prescription: your lungs do not experience average city pollution; they experience the integral along the line you actually travel.",
  },
  {
    id: "your_route_best_exposure",
    title: "Your drawn route wins on exposure — detours cost more lung dose",
    tags: ["alt_worse", "user_route_best"],
    body:
      "Even when a shorter or faster OSRM path exists, re-simulation showed your chosen route deposits less PM2.5 for your vehicle mode. That often happens when shortcuts use busier arterials with higher traffic-derived PM and resuspended dust, while your path threads quieter secondary roads with lower hyperlocal boosts. The twin's road-network downscaling weights distance to classified highways — a geometrically longer path can be biologically cheaper. This is the core promise of a Digital Lung Twin for commuters: validate intuition with physics. Keep this waypoint sequence for routine travel; use the comparison table as evidence that extra kilometres were justified by lower µg deposited.",
  },
  {
    id: "shortcut_available",
    title: "Direct shortcut available — you may be taking a longer detour",
    tags: ["alt_shorter", "multi_waypoint"],
    body:
      "Your multi-waypoint path is longer than the direct start-to-end road route OSRM computed. The twin evaluated that shortcut separately: if exposure on the direct line is comparable or lower, you are paying extra time and distance without air-quality benefit. If exposure is higher on the shortcut but distance is much shorter, you face a classic urban trade-off — the comparison panel shows deposited µg side by side. Multi-stop errands explain deliberate detours; accidental zig-zags do not. Use the dashed amber/green alternative to decide whether to simplify waypoints on return trips. The spatial AQI overlay helps explain whether the extra loops crossed worse air or merely added length.",
  },
  {
    id: "hotspot_alveolar",
    title: "Alveolar burden signal — deep-lung deposition is non-trivial",
    tags: ["alveolar_high"],
    body:
      "A measurable alveolar compartment burden means a fraction of today's particles reached gas-exchange regions where mucociliary clearance does not operate efficiently. The twin integrates size-dependent deposition fractions generation by generation; alveolar accumulation feeds the Chronic Burden Index and long-horizon pulmonary age delta. For a single trip this is informational; for daily repetition it becomes structural. Identify which map segments drove alveolar share — often sustained moderate AQI at high ventilation. Mitigations the model supports in principle: time-shift, mode-shift to filtered cabin, or one waypoint moved off the worst corridor. Your regional burden cards break deposition into extrathoracic, bronchial, bronchiolar, and alveolar — watch alveolar µg relative to deposited today.",
  },
  {
    id: "inflammation_elevated",
    title: "Inflammatory pathway activation — acute response worth noting",
    tags: ["inflammation_high"],
    body:
      "The twin's biological layer translates deposited redox-active dose into an inflammation index relative to baseline antioxidant capacity. Values above the nominal 100% band suggest today's commute pushed simulated cytokine signalling beyond typical resting state — an acute effect that reverses if exposure gaps follow. This is not a clinical diagnosis; it is a mechanistic stress test on your digital phenotype. High inflammation with moderate RRI often implicates short intense bursts (queues, construction patches) rather than uniform moderate air. Cross-check attribution by emission source: traffic and road dust dominating share aligns with kerbside kerbside dynamics. Reducing stop time on orange segments yields outsized benefit because dose rate integrates concentration × ventilation over minutes.",
  },
  {
    id: "chronic_low_acute_spike",
    title: "Low chronic index, acute spike — today stands out",
    tags: ["cbi_low", "lbi_high"],
    body:
      "Your Chronic Burden Index remains low relative to lifetime reference, but today's Lung Burden Index is elevated — a pattern typical of an otherwise low-history profile taking one heavy commute. The Digital Lung Twin separates timescales: CBI encodes retained alveolar load from cumulative exposure; LBI encodes today's deposition weighted toward acute compartments. A single bad trip does not reset lifetime risk, but repeated similar trips would compound. Use this insight to treat today's route as a template to avoid: note distance, duration, vehicle, and which AQI colours appeared. The twin gives you a reproducible fingerprint — if next week's commute matches today's geometry and mode, expect similar LBI.",
  },
  {
    id: "dusty_corridor",
    title: "Road-dust and coarse PM — unpaved shoulders matter",
    tags: ["aqi_poor", "dust"],
    body:
      "The urban model layer adds road-type dust boosts and PM10 floors beyond regional CAMS — critical because satellite-scale fields under-report kerb-level resuspension on unclassified and service roads. Your route likely crossed segments where dust contribution raised CPCB AQI into orange or red despite moderate regional PM2.5. The twin assigns that coarse fraction deposition differently across airway generations, and attribution may show road-traffic or industrial proximity shares elevated. Two-wheeler and auto modes feel these segments most. Mitigation is spatial: parallel paved roads, avoiding construction fronts, and not following heavy vehicles that resuspend settled dust. The map's colour gradient is your evidence — align future waypoints with greener polylines even if navigation apps prefer the dusty arterial.",
  },
];

function meanAqi(result: RouteSimulateResponse): number {
  const pts = result.route_pollution ?? [];
  if (!pts.length) return 80;
  return pts.reduce((s, p) => s + (p.cpcb_aqi ?? p.pm2_5), 0) / pts.length;
}

function maxAqi(result: RouteSimulateResponse): number {
  const pts = result.route_pollution ?? [];
  if (!pts.length) return 100;
  return Math.max(...pts.map((p) => p.cpcb_aqi ?? p.pm2_5));
}

/** Score how well an insight template matches this simulation result. */
function scoreInsight(insight: AiInsight, result: RouteSimulateResponse): number {
  const m = result.metrics;
  const rri = m.respiratory_risk_index;
  const lbi = m.lung_burden_index;
  const cbi = m.chronic_burden_index;
  const infl = m.inflammation * 100;
  const alv = m.alveolar_burden_ug;
  const alt = result.alternative_route;
  const vehicle = result.route.vehicle;
  const mean = meanAqi(result);
  const max = maxAqi(result);
  const waypoints = result.route.waypoints.length;

  let score = 0;
  for (const tag of insight.tags) {
    switch (tag) {
      case "rri_low":
        if (rri < 30) score += 3;
        break;
      case "rri_moderate":
        if (rri >= 30 && rri < 60) score += 3;
        break;
      case "rri_high":
        if (rri >= 60) score += 4;
        break;
      case "aqi_good":
        if (mean <= 80 && max <= 100) score += 2;
        break;
      case "aqi_moderate":
        if (mean > 80 && mean <= 150) score += 2;
        break;
      case "aqi_poor":
        if (mean > 150 || max > 200) score += 3;
        break;
      case "vehicle_two_wheeler":
        if (vehicle === "two_wheeler") score += 5;
        break;
      case "vehicle_auto":
        if (vehicle === "auto") score += 5;
        break;
      case "vehicle_car":
        if (vehicle === "car_covered") score += 5;
        break;
      case "vehicle_bus":
        if (vehicle === "bus") score += 5;
        break;
      case "vehicle_walking":
        if (vehicle === "walking") score += 5;
        break;
      case "alt_better":
        if (alt?.has_alternative && alt.is_better) score += 6;
        break;
      case "alt_worse":
      case "user_route_best":
        if (alt?.has_alternative && !alt.is_better) score += 4;
        break;
      case "alt_shorter":
        if (alt?.has_alternative && (alt.distance_delta_km ?? 0) > 0.3) score += 3;
        break;
      case "multi_waypoint":
        if (waypoints > 2) score += 2;
        break;
      case "alveolar_high":
        if (alv > 0.15 || (m.regional_burden_ug.alveolar ?? 0) > 0.1) score += 3;
        break;
      case "inflammation_high":
        if (infl > 105) score += 4;
        break;
      case "cbi_low":
        if (cbi < 25) score += 2;
        break;
      case "lbi_high":
        if (lbi > 45) score += 2;
        break;
      case "dust":
        if (max > 120) score += 1;
        break;
      default:
        break;
    }
  }
  return score;
}

export function pickAiInsight(result: RouteSimulateResponse): AiInsight {
  let best = AI_INSIGHTS[0];
  let bestScore = -1;
  for (const insight of AI_INSIGHTS) {
    const s = scoreInsight(insight, result);
    if (s > bestScore) {
      bestScore = s;
      best = insight;
    }
  }
  return best;
}

export function buildTwinExplanation(result: RouteSimulateResponse): {
  summary: string;
  sections: { heading: string; text: string }[];
} {
  const m = result.metrics;
  const route = result.route;
  const alt = result.alternative_route;
  const inh = (result.exposure?.total_inhaled_ug as Record<string, number> | undefined)?.pm2_5 ?? 0;
  let dep = (result.exposure?.total_deposited_ug as Record<string, number> | undefined)?.pm2_5 ?? 0;
  if (dep <= 0) dep = route.deposited_ug;
  const tripAlveolar = m.regional_burden_ug?.alveolar ?? m.alveolar_burden_ug;
  const mean = meanAqi(result).toFixed(0);
  const max = maxAqi(result).toFixed(0);

  const summary =
    `For your ${route.duration_minutes.toFixed(0)}-minute ${route.vehicle_label} trip ` +
    `(${route.distance_km.toFixed(1)} km), the Digital Lung Twin ingested ${result.route_pollution?.length ?? 25} ` +
    `pollution samples along the snapped road path, applied mode-specific breathing physics, and integrated ` +
    `deposition across 24 airway generations. You inhaled ~${inh.toFixed(0)} µg PM2.5 and deposited ~${dep.toFixed(0)} µg ` +
    `in lung tissue — headline RRI ${m.respiratory_risk_index.toFixed(0)}.`;

  const sections = [
    {
      heading: "What the twin simulated for this exact route",
      text:
        `Unlike a static AQI widget, this run coupled Open-Meteo CAMS regional fields with local road-proximity physics, ` +
        `dust boosts on major corridors, and your ${route.vehicle_label} micro-environment ` +
        `(ventilation, filtration, outdoor fraction). Mean CPCB AQI along the path was ~${mean} with peaks ~${max}. ` +
        `The static lung wireframe bars encode per-generation burden from today's trip only — higher bars mean more deposition in that airway level.`,
    },
    {
      heading: "Why RRI, LBI, and chronic burden differ",
      text:
        `Lung Burden Index (${m.lung_burden_index.toFixed(0)}) captures acute deposition weighted toward inflammation-sensitive compartments. ` +
        `Chronic Burden Index (${m.chronic_burden_index.toFixed(0)}) reflects alveolar material retained since birth at this location's long-term PM2.5 (~${((result.geo ?? result.vellore)?.lifetime_pm25 ?? 42).toFixed(0)} µg/m³), scored against a healthy 40-year-old at India's 40 µg/m³ annual standard (= 50). ` +
        `Respiratory Risk Index (${m.respiratory_risk_index.toFixed(0)}) blends both (62% acute / 38% chronic) for your phenotype. ` +
        `A route can be short yet high-RRI if you breathe hard in orange air; a longer green route often wins biologically.`,
    },
    {
      heading: "Route comparison on your map",
      text: alt?.has_alternative
        ? alt.is_better
          ? `An alternative geometry deposits ~${(alt.deposited_ug ?? 0).toFixed(0)} µg vs your ` +
            `${route.deposited_ug.toFixed(0)} µg — about ${(alt.dose_reduction_percent ?? 0).toFixed(0)}% lower exposure ` +
            `(${alt.comparison_type} comparison). The twin re-walked the full alternate polyline with the same weather and physiology.`
          : `Your chosen path deposits less than the OSRM alternative (${route.deposited_ug.toFixed(0)} vs ` +
            `${(alt.deposited_ug ?? 0).toFixed(0)} µg PM2.5) even though the alt may be ` +
            `${alt.comparison_type === "distance" ? "shorter" : alt.comparison_type === "duration" ? "faster" : "similar"}. ` +
            `Distance alone is a poor proxy for lung dose in dense urban corridors.`
        : `No meaningfully different road path was found — your snapped route matches the best direct geometry for these endpoints, ` +
          `or alternatives overlap the same corridor. The twin still quantified dose along your actual waypoint sequence.`,
    },
    {
      heading: "Actionable takeaways for your next commute",
      text:
        `Prioritise green/yellow map segments when adding waypoints; time-shift if orange clusters align with known peak traffic; ` +
        `consider mode change if open-air exposure dominates attribution. ` +
        `Inflammation index ~${Math.min(150, m.inflammation * 100).toFixed(0)}% and alveolar deposition ` +
        `${tripAlveolar.toFixed(2)} µg on this trip indicate how today's pattern would compound if repeated daily. ` +
        `Use Build Route to test one changed segment — the twin will recompute µg, not just ETA.`,
    },
  ];

  return { summary, sections };
}
