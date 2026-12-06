import { create } from "zustand";
import type {  Phenotype, RouteSimulateResponse, Subject, VehicleMode, Waypoint,
} from "../types/api";

interface AppState {
  // Auth (mock)
  isAuthenticated: boolean;
  onboardingComplete: boolean;
  userEmail: string;

  // Profile
  subject: Subject;
  vehicle: string;
  phenotypes: Phenotype[];
  vehicleModes: VehicleMode[];

  // Route building
  waypoints: Waypoint[];
  snappedPreviewGeometry: number[][];
  step: "route" | "profile" | "results";

  // Results
  result: RouteSimulateResponse | null;
  loading: boolean;
  error: string | null;
  activePage: string;

  // Actions
  login: (email: string) => void;
  logout: () => void;
  completeOnboarding: () => void;
  setSubject: (s: Partial<Subject>) => void;
  setVehicle: (v: string) => void;
  setPhenotypes: (p: Phenotype[]) => void;
  setVehicleModes: (v: VehicleMode[]) => void;
  addWaypoint: (lat: number, lon: number) => void;
  removeWaypoint: (index: number) => void;
  clearWaypoints: () => void;
  setWaypoints: (w: Waypoint[]) => void;
  setSnappedPreviewGeometry: (g: number[][]) => void;
  setStep: (s: "route" | "profile" | "results") => void;
  setResult: (r: RouteSimulateResponse | null) => void;
  setLoading: (l: boolean) => void;
  setError: (e: string | null) => void;
  setActivePage: (p: string) => void;
  reset: () => void;
}

const STORAGE_KEY = "pneuma-session";

function loadSession() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw);
  } catch { /* ignore */ }
  return null;
}

const saved = loadSession();

export const useAppStore = create<AppState>((set, get) => ({
  isAuthenticated: saved?.isAuthenticated ?? false,
  onboardingComplete: saved?.onboardingComplete ?? false,
  userEmail: saved?.userEmail ?? "",

  subject: saved?.subject ?? {
    age_years: 22,
    sex: "male",
    height_m: 1.72,
    weight_kg: 65,
    phenotype: "healthy",
    fitness: 0.5,
    nasal_breather: true,
  },
  vehicle: saved?.vehicle ?? "two_wheeler",
  phenotypes: [],
  vehicleModes: [],
  waypoints: [],
  snappedPreviewGeometry: [],
  step: "route",
  result: null,
  loading: false,
  error: null,
  activePage: "route",

  login: (email) => {
    const next = { isAuthenticated: true, userEmail: email };
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...loadSession(), ...next }));
    set(next);
  },
  logout: () => {
    localStorage.removeItem(STORAGE_KEY);
    set({ isAuthenticated: false, onboardingComplete: false, userEmail: "" });
  },
  completeOnboarding: () => {
    const st = loadSession() ?? {};
    st.onboardingComplete = true;
    st.subject = get().subject;
    st.vehicle = get().vehicle;
    localStorage.setItem(STORAGE_KEY, JSON.stringify(st));
    set({ onboardingComplete: true });
  },

  setSubject: (s) => set((st) => ({ subject: { ...st.subject, ...s } })),
  setVehicle: (v) => set({ vehicle: v }),
  setPhenotypes: (p) => set({ phenotypes: p }),
  setVehicleModes: (v) => set({ vehicleModes: v }),
  addWaypoint: (lat, lon) =>
    set((st) => ({
      waypoints: [
        ...st.waypoints,
        { latitude: lat, longitude: lon, label: st.waypoints.length === 0 ? "Start" : `Point ${st.waypoints.length + 1}` },
      ],
    })),
  removeWaypoint: (index) =>
    set((st) => ({ waypoints: st.waypoints.filter((_, i) => i !== index) })),
  clearWaypoints: () => set({ waypoints: [], snappedPreviewGeometry: [] }),
  setWaypoints: (w) => set({ waypoints: w }),
  setSnappedPreviewGeometry: (g) => set({ snappedPreviewGeometry: g }),
  setStep: (s) => set({ step: s }),
  setResult: (r) => set({ result: r }),
  setLoading: (l) => set({ loading: l }),
  setError: (e) => set({ error: e }),
  setActivePage: (p) => set({ activePage: p }),
  reset: () => set({ waypoints: [], snappedPreviewGeometry: [], result: null, step: "route", error: null, activePage: "route" }),
}));
