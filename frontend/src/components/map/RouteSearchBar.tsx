import { useCallback, useEffect, useRef, useState } from "react";
import { MapPinned, Search } from "lucide-react";
import { geocodePlaces, previewRoute, type GeocodePlace } from "../../api/client";
import { useAppStore } from "../../store/useAppStore";
import type { Waypoint } from "../../types/api";

type Slot = "source" | "destination";

interface SlotState {
  query: string;
  place: GeocodePlace | null;
  suggestions: GeocodePlace[];
  open: boolean;
}

const emptySlot = (): SlotState => ({
  query: "",
  place: null,
  suggestions: [],
  open: false,
});

/**
 * Google-Maps-style source / destination search.
 * Does not replace click-to-draw: map clicks still add waypoints.
 */
export default function RouteSearchBar() {
  const {
    vehicle, setWaypoints, setSnappedPreviewGeometry, clearWaypoints, waypoints,
  } = useAppStore();

  const [source, setSource] = useState<SlotState>(emptySlot);
  const [dest, setDest] = useState<SlotState>(emptySlot);
  const [busy, setBusy] = useState(false);
  const [hint, setHint] = useState<string | null>(null);
  const timers = useRef<{ source?: number; destination?: number }>({});

  const applyRoute = useCallback(async (start: GeocodePlace, end: GeocodePlace) => {
    const next: Waypoint[] = [
      { latitude: start.latitude, longitude: start.longitude, label: "Start" },
      { latitude: end.latitude, longitude: end.longitude, label: "Destination" },
    ];
    setWaypoints(next);
    setSnappedPreviewGeometry([]);
    setBusy(true);
    setHint(null);
    try {
      const preview = await previewRoute(next, vehicle);
      setSnappedPreviewGeometry(preview.geometry);
      setHint(`Route ready · ${preview.distance_km.toFixed(1)} km · ${preview.duration_minutes.toFixed(0)} min`);
    } catch {
      setHint("Could not snap route — try again or click the map.");
    } finally {
      setBusy(false);
    }
  }, [vehicle, setWaypoints, setSnappedPreviewGeometry]);

  const search = useCallback((slot: Slot, text: string) => {
    const setter = slot === "source" ? setSource : setDest;
    setter((prev) => ({ ...prev, query: text, place: null, open: true }));
    window.clearTimeout(timers.current[slot]);
    if (!text.trim()) {
      setter((prev) => ({ ...prev, suggestions: [], open: false }));
      return;
    }
    timers.current[slot] = window.setTimeout(async () => {
      try {
        const results = await geocodePlaces(text, 5);
        setter((prev) => ({ ...prev, suggestions: results, open: true }));
      } catch {
        setter((prev) => ({ ...prev, suggestions: [], open: false }));
      }
    }, 350);
  }, []);

  const pick = useCallback(async (slot: Slot, place: GeocodePlace) => {
    const short = place.label.split(",").slice(0, 3).join(",");
    if (slot === "source") {
      setSource({ query: short, place, suggestions: [], open: false });
      const end = dest.place;
      if (end) await applyRoute(place, end);
    } else {
      setDest({ query: short, place, suggestions: [], open: false });
      const start = source.place;
      if (start) await applyRoute(start, place);
    }
  }, [applyRoute, dest.place, source.place]);

  // Keep labels in sync if user clears the map waypoints.
  useEffect(() => {
    if (waypoints.length === 0) {
      setSource(emptySlot());
      setDest(emptySlot());
      setHint(null);
    }
  }, [waypoints.length]);

  const renderSlot = (slot: Slot, state: SlotState) => (
    <div className="relative flex-1 min-w-0">
      <label className="text-[9px] uppercase tracking-widest text-[#666]">
        {slot === "source" ? "Source" : "Destination"}
      </label>
      <div className="relative mt-0.5">
        <Search size={12} className="absolute left-2 top-1/2 -translate-y-1/2 text-[#999]" />
        <input
          type="text"
          value={state.query}
          placeholder={slot === "source" ? "e.g. Central Station" : "e.g. City Centre"}
          onChange={(e) => search(slot, e.target.value)}
          onFocus={() => {
            if (state.suggestions.length) {
              (slot === "source" ? setSource : setDest)((p) => ({ ...p, open: true }));
            }
          }}
          onClick={(e) => e.stopPropagation()}
          className="w-full pl-7 pr-2 py-1.5 text-xs hairline bg-white text-[#0a0a0a]"
        />
      </div>
      {state.open && state.suggestions.length > 0 && (
        <ul
          className="absolute z-[2100] left-0 right-0 mt-1 max-h-40 overflow-y-auto bg-white hairline shadow-md"
          onClick={(e) => e.stopPropagation()}
        >
          {state.suggestions.map((s) => (
            <li key={`${s.latitude}-${s.longitude}-${s.label}`}>
              <button
                type="button"
                className="w-full text-left px-2 py-1.5 text-[11px] text-[#333] hover:bg-[#f0ece4] leading-snug"
                onClick={() => pick(slot, s)}
              >
                {s.label}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );

  return (
    <div
      className="absolute top-3 left-3 right-3 z-[2000] panel p-3 shadow-md"
      onClick={(e) => e.stopPropagation()}
      onMouseDown={(e) => e.stopPropagation()}
    >
      <div className="flex items-center gap-2 mb-2">
        <MapPinned size={14} className="text-[#0d3b3b]" />
        <p className="text-[10px] uppercase tracking-widest text-[#666]">
          Search route · or click the map
        </p>
        {waypoints.length > 0 && (
          <button
            type="button"
            className="ml-auto text-[10px] text-[#666] hover:text-[#0a0a0a]"
            onClick={() => {
              clearWaypoints();
              setSnappedPreviewGeometry([]);
              setSource(emptySlot());
              setDest(emptySlot());
              setHint(null);
            }}
          >
            Clear
          </button>
        )}
      </div>
      <div className="flex flex-col sm:flex-row gap-2">
        {renderSlot("source", source)}
        {renderSlot("destination", dest)}
      </div>
      {(busy || hint) && (
        <p className="text-[10px] text-[#666] mt-2">
          {busy ? "Snapping route…" : hint}
        </p>
      )}
    </div>
  );
}
