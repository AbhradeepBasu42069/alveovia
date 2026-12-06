import { useEffect, useState } from "react";
import { MapPin, Trash2, Undo2, ArrowRight, Loader2 } from "lucide-react";
import LeafletRouteMap from "../components/map/LeafletRouteMap";
import RouteSearchBar from "../components/map/RouteSearchBar";
import { useAppStore } from "../store/useAppStore";
import { getMapConfig, previewRoute } from "../api/client";

const DEFAULT_CENTER = { lat: 20.0, lon: 0.0 };

export default function RoutePage() {
  const {
    waypoints, addWaypoint, removeWaypoint, clearWaypoints,
    step, setStep, loading, result, vehicle,
    setSnappedPreviewGeometry, snappedPreviewGeometry,
  } = useAppStore();

  const [center, setCenter] = useState(DEFAULT_CENTER);
  const [zoom, setZoom] = useState(2);

  useEffect(() => {
    getMapConfig()
      .then((c) => {
        setCenter(c.center);
        if (typeof (c as { zoom?: number }).zoom === "number") {
          setZoom((c as { zoom?: number }).zoom!);
        }
      })
      .catch(() => {});
  }, []);

  // Zoom in / center once the user has a place to look at
  useEffect(() => {
    if (waypoints.length >= 1) {
      setZoom(13);
      setCenter({ lat: waypoints[0].latitude, lon: waypoints[0].longitude });
    }
  }, [waypoints]);
  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="flex-1 relative min-h-[400px]">
        {step === "route" && !loading && <RouteSearchBar />}
        <LeafletRouteMap
          center={center}
          zoom={zoom}
          waypoints={waypoints}
          vehicle={vehicle}
          editable={step === "route" && !loading}
          onMapClick={step === "route" && !loading ? addWaypoint : undefined}
          routeGeometry={result?.route?.geometry}
          snappedPreviewGeometry={snappedPreviewGeometry}
          alternativeRoute={result?.alternative_route}
          routePollution={result?.route_pollution}
        />

        {loading && (
          <div className="absolute inset-0 bg-slate-950/70 flex items-center justify-center z-[2000]">
            <div className="text-center glass rounded-2xl p-6">
              <Loader2 className="w-8 h-8 text-cyan-400 animate-spin mx-auto mb-3" />
              <p className="text-slate-200 text-sm font-medium">Simulating…</p>
              <p className="text-xs text-slate-500 mt-1">Usually under 15 seconds</p>
            </div>
          </div>
        )}
      </div>

      {step === "route" && !loading && (
        <div className="glass border-t border-slate-800 p-3 flex items-center justify-between gap-3 flex-shrink-0">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <MapPin size={14} className="text-cyan-400" />
            {waypoints.length === 0
              ? "Search above or click map to set start"
              : waypoints.length === 1
                ? "Set destination (search or click)"
                : `${waypoints.length} waypoints`}
          </div>
          <div className="flex gap-2">
            {waypoints.length > 0 && (
              <button onClick={() => removeWaypoint(waypoints.length - 1)}
                className="flex items-center gap-1 px-2 py-1.5 rounded text-xs text-slate-400 hover:bg-slate-800">
                <Undo2 size={12} /> Undo
              </button>
            )}
            {waypoints.length > 0 && (
              <button onClick={clearWaypoints}
                className="flex items-center gap-1 px-2 py-1.5 rounded text-xs text-slate-400 hover:bg-slate-800">
                <Trash2 size={12} /> Clear
              </button>
            )}
            <button
              disabled={waypoints.length < 2}
              onClick={async () => {
                try {
                  const preview = await previewRoute(waypoints, vehicle);
                  setSnappedPreviewGeometry(preview.geometry);
                } catch {
                  setSnappedPreviewGeometry([]);
                }
                setStep("profile");
              }}
              className="flex items-center gap-1 px-3 py-1.5 rounded text-xs font-medium bg-cyan-500/20 text-cyan-400 border border-cyan-500/30 disabled:opacity-40">
              Continue <ArrowRight size={12} />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
