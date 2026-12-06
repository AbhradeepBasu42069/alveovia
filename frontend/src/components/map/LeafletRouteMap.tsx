import { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { AlternativeRoute, RoutePollutionPoint, Waypoint } from "../../types/api";
import { previewRoute } from "../../api/client";
import MapContextHUD from "./MapContextHUD";

const TILE_URL = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";
const TILE_ATTRIB =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

function aqiColor(aqi: number): string {
  if (aqi <= 50) return "#22c55e";
  if (aqi <= 100) return "#eab308";
  if (aqi <= 200) return "#f97316";
  if (aqi <= 300) return "#ef4444";
  return "#7f1d1d";
}

function centerLng(c: { lat: number; lon?: number; lng?: number }) {
  return c.lng ?? c.lon ?? 0;
}

interface LeafletRouteMapProps {
  center?: { lat: number; lon?: number; lng?: number };
  zoom?: number;
  waypoints: Waypoint[];
  vehicle?: string;
  editable?: boolean;
  onMapClick?: (lat: number, lon: number) => void;
  routeGeometry?: number[][];
  snappedPreviewGeometry?: number[][];
  alternativeRoute?: AlternativeRoute | null;
  routePollution?: RoutePollutionPoint[];
}

export default function LeafletRouteMap({
  center = { lat: 20, lon: 0 },
  zoom = 2,
  waypoints,
  vehicle = "two_wheeler",
  editable = false,
  onMapClick,
  routeGeometry,
  snappedPreviewGeometry = [],
  alternativeRoute,
  routePollution = [],
}: LeafletRouteMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layersRef = useRef<L.LayerGroup | null>(null);
  const onClickRef = useRef(onMapClick);
  onClickRef.current = onMapClick;

  const [previewGeom, setPreviewGeom] = useState<number[][]>([]);

  // Init map once
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: [center.lat, centerLng(center)],
      zoom,
      zoomControl: true,
    });

    L.tileLayer(TILE_URL, {
      attribution: TILE_ATTRIB,
      maxZoom: 19,
    }).addTo(map);

    layersRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    map.on("click", (e: L.LeafletMouseEvent) => {
      if (!onClickRef.current) return;
      onClickRef.current(e.latlng.lat, e.latlng.lng);
    });

    // Fix sizing when container becomes visible
    setTimeout(() => map.invalidateSize(), 100);

    return () => {
      map.remove();
      mapRef.current = null;
      layersRef.current = null;
    };
  }, []);

  // Recenter / rezoom when viewport props change
  useEffect(() => {
    mapRef.current?.setView([center.lat, centerLng(center)], zoom);
  }, [center.lat, center.lon, center.lng, zoom]);

  // Fetch road-snapped preview when user is actively building route
  useEffect(() => {
    if (routeGeometry?.length || snappedPreviewGeometry.length || waypoints.length < 2 || !editable) {
      if (editable) setPreviewGeom([]);
      return;
    }

    const timer = setTimeout(() => {
      previewRoute(waypoints, vehicle)
        .then((r) => setPreviewGeom(r.geometry))
        .catch(() => setPreviewGeom([]));
    }, 400);

    return () => clearTimeout(timer);
  }, [waypoints, vehicle, editable, routeGeometry, snappedPreviewGeometry.length]);

  // Draw markers + polylines
  useEffect(() => {
    const group = layersRef.current;
    const map = mapRef.current;
    if (!group || !map) return;

    group.clearLayers();

    waypoints.forEach((wp, i) => {
      const isStart = i === 0;
      const isEnd = i === waypoints.length - 1 && waypoints.length > 1;
      const color = isStart ? "#22c55e" : isEnd ? "#f43f5e" : "#22d3ee";
      const label = isStart ? "S" : isEnd ? "D" : String(i + 1);

      L.circleMarker([wp.latitude, wp.longitude], {
        radius: 10,
        fillColor: color,
        color: "#fff",
        weight: 2,
        fillOpacity: 0.95,
      })
        .bindTooltip(label, { permanent: true, direction: "center", className: "map-label" })
        .addTo(group);
    });

    const drawLine = (coords: number[][], color: string, weight: number, dash?: string) => {
      if (coords.length < 2) return;
      L.polyline(
        coords.map(([lat, lon]) => [lat, lon] as L.LatLngExpression),
        { color, weight, opacity: 0.9, dashArray: dash }
      ).addTo(group);
    };

    // Post-simulation: pollution-colored segments
    if (routeGeometry && routePollution.length > 1) {
      for (let i = 0; i < routePollution.length - 1; i++) {
        const a = routePollution[i];
        const b = routePollution[i + 1];
        const aqi = a.cpcb_aqi ?? a.pm2_5;
        L.polyline(
          [[a.lat, a.lon], [b.lat, b.lon]],
          { color: aqiColor(aqi), weight: 6, opacity: 0.9 }
        ).addTo(group);
      }
    } else if (routeGeometry && routeGeometry.length >= 2) {
      drawLine(routeGeometry, "#22d3ee", 5);
    } else if (snappedPreviewGeometry.length >= 2) {
      drawLine(snappedPreviewGeometry, "#1a1a1a", 5);
    } else if (previewGeom.length >= 2) {
      drawLine(previewGeom, "#1a1a1a", 4);
    } else if (waypoints.length >= 2) {
      drawLine(
        waypoints.map((w) => [w.latitude, w.longitude]),
        "#64748b",
        3,
        "6 8"
      );
    }

    if (alternativeRoute?.has_alternative !== false && alternativeRoute?.geometry?.length) {
      drawLine(alternativeRoute.geometry, "#0a0a0a", 5, "10 8");
    }

    const lineForBounds =
      routeGeometry?.length ? routeGeometry
        : snappedPreviewGeometry.length ? snappedPreviewGeometry
          : previewGeom.length ? previewGeom
            : waypoints.map((w) => [w.latitude, w.longitude]);
    if (lineForBounds.length > 0) {
      const bounds = L.latLngBounds(lineForBounds.map((p) => [p[0], p[1]] as L.LatLngTuple));
      if (bounds.isValid()) map.fitBounds(bounds, { padding: [40, 40], maxZoom: 14 });
    }
  }, [waypoints, previewGeom, snappedPreviewGeometry, routeGeometry, routePollution, alternativeRoute]);

  return (
    <div className="relative w-full h-full min-h-[400px]">
      <div ref={containerRef} className="absolute inset-0 z-0" />
      <MapContextHUD lat={center.lat} lon={centerLng(center)} />
      {editable && (
        <div className="absolute bottom-4 left-4 glass rounded-lg px-3 py-2 text-xs text-slate-300 z-[1000] pointer-events-none max-w-xs">
          Click the map to add waypoints. Route snaps to roads automatically.
        </div>
      )}
      {routePollution.length > 0 && (
        <div className="absolute top-4 left-4 glass rounded-lg px-3 py-2 text-[10px] text-slate-400 z-[1000] pointer-events-none">
          <p className="font-medium text-slate-300 mb-1">CPCB AQI along route</p>
          <div className="flex gap-2">
            {[
              { l: "Good", c: "#22c55e" },
              { l: "Moderate", c: "#eab308" },
              { l: "Poor", c: "#f97316" },
              { l: "Severe", c: "#ef4444" },
            ].map(({ l, c }) => (
              <div key={l} className="flex flex-col items-center gap-0.5">
                <div className="w-6 h-2 rounded-sm" style={{ background: c }} />
                <span>{l}</span>
              </div>
            ))}
          </div>
        </div>
      )}
      {routeGeometry && alternativeRoute?.geometry?.length ? (
        <div className="absolute bottom-4 right-4 bg-white/95 border border-[#d4d0c8] rounded px-3 py-2 text-[10px] space-y-1 z-[1000] pointer-events-none text-[#333]">
          <div className="flex items-center gap-2"><span className="w-5 h-1 bg-orange-500 rounded" /> Your route</div>
          <div className="flex items-center gap-2">
            <span className="w-5 h-1 bg-black rounded" />
            Alternative route
          </div>
        </div>
      ) : null}
    </div>
  );
}
