import type {
  Phenotype, RouteSimulateResponse, Subject, VehicleMode, MapConfig, Waypoint,
  AppNotification, ForecastHealthResponse, MapContext,
} from "../types/api";
const BASE = "/api/v1";
const TIMEOUT_MS = 120_000;
async function fetchJSON<T>(url: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(url, { ...init, signal: controller.signal });
    if (!res.ok) {
      const text = await res.text();
      let detail = text;
      try {
        const j = JSON.parse(text);
        detail = j.detail || text;
      } catch { /* raw text */ }
      throw new Error(detail || `HTTP ${res.status}`);
    }
    return res.json();
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") {
      throw new Error(
        "Simulation timed out after 2 minutes. Check that the backend is running on port 8000."
      );
    }
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

export async function healthCheck() {
  return fetchJSON<{ status: string; version: string }>(`${BASE}/health`);
}

export async function getPhenotypes(): Promise<Phenotype[]> {
  return fetchJSON(`${BASE}/phenotypes`);
}

export async function getVehicleModes(): Promise<VehicleMode[]> {
  return fetchJSON(`${BASE}/vehicle-modes`);
}

export async function getMapConfig(): Promise<MapConfig> {
  return fetchJSON(`${BASE}/map/config`);
}

/** @deprecated use getMapConfig */
export async function getVelloreConfig(): Promise<MapConfig> {
  return getMapConfig();
}

export interface GeocodePlace {
  label: string;
  latitude: number;
  longitude: number;
  type?: string;
}

export async function geocodePlaces(q: string, limit = 5): Promise<GeocodePlace[]> {
  if (!q.trim()) return [];
  return fetchJSON(`${BASE}/geocode?q=${encodeURIComponent(q.trim())}&limit=${limit}`);
}

export async function previewRoute(waypoints: Waypoint[], vehicle: string) {
  return fetchJSON<{ geometry: number[][]; distance_km: number; duration_minutes: number }>(
    `${BASE}/route-preview`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ waypoints, vehicle }),
    }
  );
}

export async function simulateRoute(
  waypoints: Waypoint[],
  subject: Subject,
  vehicle: string,
  label = "Commute",
): Promise<RouteSimulateResponse> {
  return fetchJSON(`${BASE}/simulate-route`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      waypoints,
      subject,
      vehicle,
      label,
      find_alternative: true,
    }),
  });
}

export async function getAirQuality(lat: number, lon: number) {
  return fetchJSON(`${BASE}/air-quality?latitude=${lat}&longitude=${lon}`);
}

export async function getMapContext(lat: number, lon: number): Promise<MapContext> {
  return fetchJSON(`${BASE}/map/context?latitude=${lat}&longitude=${lon}`);
}

export async function forecastHealth(
  waypoints: Waypoint[],
  subject: Subject,
  vehicle: string,
  horizons: number[] = [3, 5],
): Promise<ForecastHealthResponse> {
  return fetchJSON(`${BASE}/forecast-health`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ waypoints, subject, vehicle, horizons }),
  });
}

export async function fetchNotifications(waypoints: Waypoint[], vehicle: string) {
  return fetchJSON<{ notifications: AppNotification[] }>(`${BASE}/notifications`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ waypoints, subject: {}, vehicle }),
  });
}
