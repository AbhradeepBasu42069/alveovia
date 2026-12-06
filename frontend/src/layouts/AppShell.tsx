import { useEffect, Suspense, lazy } from "react";
import { Link, Navigate, Outlet, useLocation, useNavigate } from "react-router-dom";
import { Map, Activity, TrendingUp, BookOpen, Play, Loader2, AlertCircle, LogOut, HeartPulse } from "lucide-react";
import { useAppStore } from "../store/useAppStore";
import { getPhenotypes, getVehicleModes, simulateRoute } from "../api/client";
import NotificationDropdown from "../components/NotificationDropdown";

const ResultsPage = lazy(() => import("../pages/ResultsPage"));

const NAV = [
  { path: "/app/route", label: "Build Route", icon: Map },
  { path: "/app/results", label: "Results", icon: Activity, needsResult: true },
  { path: "/app/lung-twin", label: "Lung Twin", icon: HeartPulse, needsResult: true },
  { path: "/app/forecast", label: "Forecast", icon: TrendingUp, needsResult: true },
];

export default function AppShell() {
  const location = useLocation();
  const navigate = useNavigate();
  const {
    isAuthenticated, logout, subject, phenotypes, vehicleModes,
    loading, setLoading, setError, setResult, setPhenotypes, setVehicleModes,
    setSubject, vehicle, setVehicle, waypoints, step, setStep, error, result,
  } = useAppStore();

  useEffect(() => {
    if (!isAuthenticated) return;
    getPhenotypes().then(setPhenotypes).catch(() => {});
    getVehicleModes().then(setVehicleModes).catch(() => {});
  }, [isAuthenticated, setPhenotypes, setVehicleModes]);

  if (!isAuthenticated) return <Navigate to="/login" replace />;

  async function handleSimulate() {
    if (waypoints.length < 2) {
      setError("Add at least 2 points on the map.");
      navigate("/app/route");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await simulateRoute(waypoints, subject, vehicle);
      setResult(res);
      setStep("results");
      navigate("/app/results");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Simulation failed");
    } finally {
      setLoading(false);
    }
  }

  const showProfile = location.pathname === "/app/route" && (step === "profile" || step === "results");

  return (
    <div className="flex h-full bg-[#f7f4ef]">
      <aside className="w-64 flex-shrink-0 panel border-r-0 hairline-r flex flex-col bg-white">
        <div className="p-4 hairline-b flex items-center justify-between">
          <div>
            <Link to="/" className="font-display font-bold text-base tracking-tighter">ALVEOVIA</Link>
            <p className="text-[10px] text-[#666]">Worldwide</p>
          </div>
          <NotificationDropdown />
        </div>

        <nav className="p-2 space-y-0.5">
          {NAV.map(({ path, label, icon: Icon, needsResult }) => (
            <Link
              key={path}
              to={path}
              onClick={(e) => { if (needsResult && !result) e.preventDefault(); }}
              className={`w-full flex items-center gap-2 px-3 py-2 text-sm transition-colors ${
                location.pathname === path
                  ? "bg-[#0a0a0a] text-white"
                  : "text-[#666] hover:bg-[#f0ece4] hover:text-[#0a0a0a]"
              } ${needsResult && !result ? "opacity-30 pointer-events-none" : ""}`}
            >
              <Icon size={15} />
              {label}
            </Link>
          ))}
          <Link to="/docs" className="w-full flex items-center gap-2 px-3 py-2 text-sm text-[#666] hover:bg-[#f0ece4]">
            <BookOpen size={15} /> Documentation
          </Link>
        </nav>

        <div className="flex-1 overflow-y-auto p-3 space-y-3 border-t border-[#d4d0c8] text-sm">
          {location.pathname === "/app/route" && step === "route" && (
            <p className="text-xs text-[#666]">Search source/destination or click the map. Roads snap automatically.</p>
          )}
          {showProfile && (
            <>
              <p className="text-xs font-medium">Trip settings</p>
              <div>
                <label className="text-xs uppercase tracking-widest text-[#666]">Vehicle</label>
                <select value={vehicle} onChange={(e) => setVehicle(e.target.value)}
                  className="w-full mt-1 hairline px-2 py-1.5 text-xs bg-white">
                  {vehicleModes.map((v) => <option key={v.key} value={v.key}>{v.label}</option>)}
                </select>
              </div>
              <div>
                <label className="text-xs uppercase tracking-widest text-[#666]">Phenotype</label>
                <select value={subject.phenotype} onChange={(e) => setSubject({ phenotype: e.target.value })}
                  className="w-full mt-1 hairline px-2 py-1.5 text-xs bg-white">
                  {phenotypes.map((p) => <option key={p.key} value={p.key}>{p.label}</option>)}
                </select>
              </div>
              <div>
                <label className="text-xs uppercase tracking-widest text-[#666]">Gender</label>
                <select value={subject.sex} onChange={(e) => setSubject({ sex: e.target.value })}
                  className="w-full mt-1 hairline px-2 py-1.5 text-xs bg-white">
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-xs uppercase tracking-widest text-[#666]">Age</label>
                  <input type="number" value={subject.age_years}
                    onChange={(e) => setSubject({ age_years: +e.target.value })}
                    className="w-full mt-1 hairline px-2 py-1.5 text-xs bg-white" />
                </div>
                <div>
                  <label className="text-xs uppercase tracking-widest text-[#666]">Weight (kg)</label>
                  <input type="number" value={subject.weight_kg}
                    onChange={(e) => setSubject({ weight_kg: +e.target.value })}
                    className="w-full mt-1 hairline px-2 py-1.5 text-xs bg-white" />
                </div>
              </div>
            </>
          )}
        </div>

        {error && (
          <div className="mx-3 mb-2 p-2 hairline text-[10px] text-red-700 flex gap-1.5 bg-red-50">
            <AlertCircle size={12} className="flex-shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {step === "profile" && location.pathname === "/app/route" && (
          <div className="p-3 hairline-t">
            <button onClick={handleSimulate} disabled={loading || waypoints.length < 2}
              className="w-full flex items-center justify-center gap-2 bg-[#0a0a0a] text-white text-sm font-medium py-2.5 disabled:opacity-50">
              {loading ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
              {loading ? "Simulating…" : "Build Digital Twin"}
            </button>
          </div>
        )}

        <button type="button" onClick={() => { logout(); navigate("/"); }}
          className="m-3 flex items-center gap-2 text-xs text-[#666] hover:text-[#0a0a0a]">
          <LogOut size={12} /> Sign out
        </button>
      </aside>

      <main className="flex-1 overflow-hidden">
        {location.pathname === "/app/results" ? (
          <Suspense fallback={<div className="flex items-center justify-center h-full text-sm">Loading…</div>}>
            <ResultsPage />
          </Suspense>
        ) : (
          <Outlet />
        )}
      </main>
    </div>
  );
}
