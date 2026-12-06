export interface Subject {
  age_years: number;
  sex: string;
  height_m: number;
  weight_kg: number;
  phenotype: string;
  fitness: number;
  nasal_breather: boolean;
}

export interface Waypoint {
  latitude: number;
  longitude: number;
  label?: string;
}

export interface TwinMetrics {
  lung_burden_index: number;
  chronic_burden_index: number;
  respiratory_risk_index: number;
  alveolar_burden_ug: number;
  tracheobronchial_burden_ug: number;
  total_retained_ug: number;
  deposited_today_ug: number;
  inhaled_today_ug: number;
  inflammation: number;
  antioxidant_reserve: number;
  oxidative_stress: number;
  pulmonary_age_delta_years: number;
  fev1_predicted_ml: number;
  fev1_estimated_ml: number;
  excess_risk: Record<string, number>;
  regional_burden_ug: Record<string, number>;
  per_generation_burden_ug: number[];
  clearance_half_life_days: number;
}

export interface RouteInfo {
  geometry: number[][];
  waypoints: number[][];
  duration_minutes: number;
  distance_km: number;
  vehicle: string;
  vehicle_label: string;
  start: { lat: number; lon: number; label: string };
  end: { lat: number; lon: number; label: string };
  deposited_ug: number;
}

export interface AlternativeRoute {
  is_better: boolean;
  has_alternative?: boolean;
  comparison_type?: "pollution" | "distance" | "duration" | "similar" | "none";
  geometry: number[][];
  duration_minutes?: number;
  distance_km?: number;
  deposited_ug?: number;
  user_distance_km?: number;
  user_duration_minutes?: number;
  user_deposited_ug?: number;
  dose_reduction_ug?: number;
  dose_reduction_percent?: number;
  distance_delta_km?: number;
  duration_delta_min?: number;
  message?: string;
  recommendation?: string;
  name?: string;
}

export interface RoutePollutionPoint {
  lat: number;
  lon: number;
  pm2_5: number;
  pm10?: number;
  dust?: number;
  no2: number;
  cpcb_aqi?: number;
  index: number;
}

export interface RouteSimulateResponse {
  metrics: TwinMetrics;
  exposure: Record<string, unknown>;
  attribution: {
    total_deposited_ug: number;
    headline: string;
    by_activity: AttributionItem[];
    by_micro_environment: AttributionItem[];
    by_source: AttributionItem[];
    by_emission_pathway: AttributionItem[];
    by_hour: Array<Record<string, number>>;
    by_lung_region: AttributionItem[];
    concentration_vs_exertion: Record<string, unknown>;
  };
  counterfactuals: Counterfactual[];
  route: RouteInfo;
  alternative_route: AlternativeRoute | null;
  recommendation: string;
  route_pollution: RoutePollutionPoint[];
  timeline: Array<Record<string, unknown>>;
  state_history: Array<Record<string, unknown>>;
  vellore?: { center: number[]; lifetime_pm25: number };
  /** Location-agnostic twin reference (preferred). */
  geo?: {
    center: number[];
    /** Long-term PM2.5 used to seed the lifetime burden (µg/m³). */
    lifetime_pm25: number;
    lifetime_pm25_raw?: number | null;
    lifetime_pm25_source?: string;
    lifetime_window?: string[];
    /** Alveolar burden of the CBI benchmark (CBI = 50), µg. */
    cbi_reference_ug?: number;
  };
  data_disclaimer?: string;
}

export interface AttributionItem {
  key: string;
  label: string;
  value: number;
  share: number;
  detail?: string;
  minutes?: number;
}

export interface Counterfactual {
  key: string;
  title: string;
  description: string;
  delta_ug: number;
  delta_percent: number;
  feasibility: string;
  category: string;
}

export interface Phenotype {
  key: string;
  label: string;
  description: string;
}

export interface VehicleMode {
  key: string;
  label: string;
  icon: string;
}

export interface MapConfig {
  center: { lat: number; lon: number };
  bounds?: { min_lat: number; max_lat: number; min_lon: number; max_lon: number };
  timezone_offset?: number | null;
  zoom?: number;
}

/** @deprecated alias — use MapConfig */
export type VelloreConfig = MapConfig;

export interface AppNotification {
  id: string;
  severity: "info" | "medium" | "high";
  title: string;
  body: string;
  timestamp: string;
  read: boolean;
}

export interface ForecastHorizonSnapshot {
  day: number;
  date: string;
  rri: number;
  lbi: number;
  cbi: number;
  deposited_ug: number;
  inflammation: number;
  trend: string;
  delta_rri: number;
  delta_lbi: number;
  concern_level: "low" | "moderate" | "high";
  explanation: string;
}

export interface ForecastHealthResponse {
  horizons: Record<string, ForecastHorizonSnapshot>;
  daily_series: Array<{
    day: number;
    date: string;
    rri: number;
    lbi: number;
    cbi: number;
    deposited_ug: number;
    trend: string;
  }>;
  route_summary: { distance_km: number; duration_minutes: number; vehicle: string };
  model_note: string;
  climate_impact?: string;
  season_impact?: string;
  season_label?: string;
  climate_means?: {
    temperature_c?: number;
    humidity_pct?: number;
    precipitation_mm?: number;
    wind_speed_ms?: number;
    cams_mean_pm25?: number;
    csgk_mean_pm25?: number;
    mean_correction_pct?: number;
    horizon_days?: number;
  };
}

export interface MapContext {
  lat: number;
  lon: number;
  timestamp: string;
  temperature_c?: number;
  humidity_pct?: number;
  wind_speed_kmh?: number;
  pm2_5: number;
  pm10: number;
  cpcb_aqi: number;
  source: string;
  disclaimer: string;
}
