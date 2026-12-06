"""
Custom route simulation — lightweight, fast path for any snapped commute.

Uses cached/local road network when available, parallel OSRM snapping, and a trimmed response.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

from .concentrations import apply_road_dust_boost, apply_vellore_floors
from .data.openmeteo import fetch_environment, fetch_long_term_pm25
from .model_options import congestion_factor, correct_regional
from .data.osm import fetch_route, haversine_m, resample_polyline
from .data.vellore_roads import roads_for_route
from .fusion.hyperlocal import downscale
from .fusion.physics_ml_engine import get_physics_ml_engine
from .physiology.ventilation import Subject
from .schemas.models import SubjectIn, WaypointIn
from .simulation.exposure import ExposureWalker, simulate_day
from .simulation.routine import Commute, Place, Routine, expand_routine
from .subject import subject_from_schema
from .twin.engine import LungTwinEngine
from .twin.state import cbi_reference_burden_ug, seed_lifetime_burden
from .vellore import VELLORE_CENTER, VELLORE_LIFETIME_PM25, VELLORE_TIMEZONE_OFFSET, VEHICLE_MODES
from .xai.attribution import attribute_exposure

logger = logging.getLogger(__name__)

ROUTE_SAMPLE_POINTS = 25
STEP_MINUTES = 20
OSRM_TIMEOUT_S = 8.0

# India urban baseline floors (µg/m³) — CAMS can under-report locally
VELLORE_PM25_FLOOR = 35.0
VELLORE_PM10_FLOOR = 55.0
VELLORE_DUST_FLOOR = 20.0

# Road-type dust / coarse-particle multipliers near kerb
ROAD_DUST_MULTIPLIER: dict[str, float] = {
    "motorway": 1.0, "trunk": 1.9, "primary": 1.7, "secondary": 1.5,
    "tertiary": 1.3, "unclassified": 1.2, "residential": 1.1,
    "living_street": 1.05, "service": 1.15,
}


#: Walking speed consistent with the "walk" activity (Compendium 17190, 4.8 km/h).
WALKING_SPEED_KMH = 4.8

#: Local departure time of the simulated commute (IST) and the simulated day.
#: The service uses today's date at 08:00; experiments override both.
DEPARTURE_LOCAL = time(8, 0)
SIM_DAY: date | None = None


def sim_day() -> date:
    return SIM_DAY or date.today()


def departure_utc() -> datetime:
    naive = datetime.combine(sim_day(), DEPARTURE_LOCAL)
    return (naive - timedelta(minutes=VELLORE_TIMEZONE_OFFSET)).replace(tzinfo=timezone.utc)


def _waypoints_to_coords(waypoints: list[WaypointIn]) -> list[tuple[float, float]]:
    return [(w.latitude, w.longitude) for w in waypoints]


def _mode_duration_s(vehicle: str, geometry: list[tuple[float, float]], osrm_duration_s: float) -> float:
    """Travel time for the vehicle on this geometry.

    The public OSRM instance serves only the car profile, so its duration is a
    driving time even when the foot profile is requested. Walking time is
    therefore derived from path length at the walking speed.
    """
    if VEHICLE_MODES.get(vehicle, {}).get("osrm_profile") == "foot" and len(geometry) >= 2:
        return _route_length_km(geometry) / WALKING_SPEED_KMH * 3600.0
    # OSRM durations are free-flow; scale by the time-of-day congestion
    # profile at the departure hour (Biswal et al. 2023; model options).
    return osrm_duration_s * congestion_factor(departure_utc())


async def _fetch_segment(
    a: tuple[float, float], b: tuple[float, float], mode: str
) -> tuple[list[tuple[float, float]], float]:
    try:
        routes = await asyncio.wait_for(
            fetch_route(a, b, mode, alternatives=False),
            timeout=OSRM_TIMEOUT_S,
        )
        if routes:
            return routes[0].geometry, routes[0].duration_s
    except Exception as exc:
        logger.warning("OSRM segment failed: %s", exc)
    return [a, b], 0.0


async def _snap_route(
    waypoints: list[tuple[float, float]], vehicle: str
) -> tuple[list[tuple[float, float]], float]:
    if len(waypoints) < 2:
        return waypoints, 0.0

    vm = VEHICLE_MODES.get(vehicle, VEHICLE_MODES["walking"])
    profile = vm["osrm_profile"]
    mode = "walking" if profile == "foot" else "driving"

    segments = await asyncio.gather(
        *[_fetch_segment(waypoints[i], waypoints[i + 1], mode) for i in range(len(waypoints) - 1)]
    )

    full_geometry: list[tuple[float, float]] = []
    total_duration_s = 0.0
    for geom, dur in segments:
        full_geometry.extend(geom)
        total_duration_s += dur

    deduped: list[tuple[float, float]] = []
    for p in full_geometry:
        if not deduped or (abs(p[0] - deduped[-1][0]) > 1e-6 or abs(p[1] - deduped[-1][1]) > 1e-6):
            deduped.append(p)

    if total_duration_s <= 0 and len(deduped) >= 2:
        dist_m = sum(haversine_m(deduped[i], deduped[i + 1]) for i in range(len(deduped) - 1))
        speed_kmh = {"walking": 4.5, "two_wheeler": 25, "auto": 20, "car_covered": 28, "bus": 18}.get(vehicle, 20)
        total_duration_s = dist_m / (speed_kmh / 3.6)

    return deduped, _mode_duration_s(vehicle, deduped, total_duration_s)


def _build_commute_routine(
    geometry: list[tuple[float, float]], vehicle: str, duration_minutes: float, label: str = "My commute",
) -> Routine:
    vm = VEHICLE_MODES.get(vehicle, VEHICLE_MODES["walking"])
    start, end = geometry[0], geometry[-1]
    places = {
        "origin": Place("origin", "Start", start[0], start[1], "outdoor"),
        "destination": Place(
            "destination", "Destination", end[0], end[1],
            vm["micro_environment"] if vm["micro_environment"] != "outdoor" else "office",
        ),
    }
    return Routine(
        name=label,
        places=places,
        commutes=[
            Commute(
                "origin", "destination", DEPARTURE_LOCAL, vm["activity"],
                max(5.0, duration_minutes), label=label, day_type="any",
                micro_environment_override=vm["micro_environment"],
            ),
        ],
        timezone_offset_minutes=VELLORE_TIMEZONE_OFFSET,
    )


def _nearest_sample_index(point: tuple[float, float], sample_points: list[tuple[float, float]]) -> int:
    best, best_d = 0, float("inf")
    for i, p in enumerate(sample_points):
        d = haversine_m(point, p)
        if d < best_d:
            best, best_d = i, d
    return best


def _apply_vellore_floors(conc: dict[str, float]) -> dict[str, float]:
    """Urban floors (submitted model); a no-op unless enabled in model options."""
    return apply_vellore_floors(conc)


def _road_dust_boost(conc: dict[str, float], network, point: tuple[float, float]) -> dict[str, float]:
    return apply_road_dust_boost(conc, network, point)


def _cpcb_aqi(pm25: float, pm10: float) -> float:
    """Simplified CPCB sub-index (max of PM2.5 and PM10 sub-indices).

    The published bands have integer edges (0-30, 31-60, ...). Concentrations
    are continuous, so a value such as 30.4 must fall into the next band rather
    than through the gap to the 500 cap.
    """
    def sub_index(c: float, breaks) -> float:
        for lo, hi, aqi_lo, aqi_hi in breaks:
            if c <= hi:
                return aqi_lo + (aqi_hi - aqi_lo) * (max(c, lo) - lo) / (hi - lo)
        return 500.0

    pm25_breaks = [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200),
                   (91, 120, 201, 300), (121, 250, 301, 400), (251, 500, 401, 500)]
    pm10_breaks = [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200),
                   (251, 350, 201, 300), (351, 430, 301, 400), (431, 600, 401, 500)]
    return max(sub_index(pm25, pm25_breaks), sub_index(pm10, pm10_breaks))


async def preview_route(waypoints: list[WaypointIn], vehicle: str = "two_wheeler") -> dict[str, Any]:
    """Snap waypoints to roads via OSRM — fast preview for the map."""
    if len(waypoints) < 2:
        return {"geometry": [], "distance_km": 0.0, "duration_minutes": 0.0}
    coords = _waypoints_to_coords(waypoints)
    geometry, duration_s = await _snap_route(coords, vehicle)
    return {
        "geometry": [[p[0], p[1]] for p in geometry],
        "distance_km": _route_length_km(geometry),
        "duration_minutes": max(5.0, duration_s / 60.0),
    }


async def run_route_simulation(
    waypoints: list[WaypointIn],
    subject_in: SubjectIn,
    vehicle: str = "two_wheeler",
    label: str = "Commute",
    find_alternative: bool = True,
) -> dict[str, Any]:
    if len(waypoints) < 2:
        raise ValueError("At least 2 waypoints required (start and destination).")

    subject = subject_from_schema(subject_in)
    coords = _waypoints_to_coords(waypoints)

    geometry, duration_s = await _snap_route(coords, vehicle)
    duration_min = max(5.0, duration_s / 60.0)

    sample_points = resample_polyline(geometry, ROUTE_SAMPLE_POINTS)
    unique = list({(round(p[0], 4), round(p[1], 4)): p for p in sample_points}.values())

    field, network, lifetime = await asyncio.gather(
        # Hours are served in UTC but the commute is placed on the local date;
        # east of Greenwich the local day starts before the UTC one, so fetch
        # two UTC days or the 08:00 departure can fall outside the series.
        (fetch_environment(unique, start=sim_day() - timedelta(days=1), end=sim_day() + timedelta(days=1))
         if SIM_DAY else fetch_environment(unique, past_days=0, forecast_days=2)),
        asyncio.to_thread(roads_for_route, unique),
        fetch_long_term_pm25(geometry[0][0], geometry[0][1],
                             end_date=(sim_day() - timedelta(days=1)) if SIM_DAY else None),
    )

    engine = LungTwinEngine(subject, start_time=departure_utc() - timedelta(hours=1) if SIM_DAY
                            else datetime.now(timezone.utc))
    seed_lifetime_burden(
        engine.state, subject.age_years, lifetime["lifetime_pm25"], engine.phenotype.clearance_modifier
    )

    routine = _build_commute_routine(geometry, vehicle, duration_min, label)
    exposure, timeline = simulate_day(
        subject, routine, sim_day(), field, network,
        unique, engine, {0: geometry}, {0: duration_min},
        step_minutes=STEP_MINUTES,
        fill_gaps=False,
    )

    metrics = engine.metrics()
    attribution = attribute_exposure(exposure, trip_scope=True)

    trip_dep = float(exposure.total_deposited_ug.get("pm2_5", 0))
    if trip_dep <= 0 and exposure.regional_deposited_ug:
        trip_dep = float(sum(exposure.regional_deposited_ug.values()))

    user_route = {
        "geometry": [[p[0], p[1]] for p in geometry],
        "waypoints": [[w.latitude, w.longitude] for w in waypoints],
        "duration_minutes": duration_min,
        "distance_km": _route_length_km(geometry),
        "vehicle": vehicle,
        "vehicle_label": VEHICLE_MODES.get(vehicle, {}).get("label", vehicle),
        "start": {"lat": geometry[0][0], "lon": geometry[0][1], "label": "Start"},
        "end": {"lat": geometry[-1][0], "lon": geometry[-1][1], "label": "Destination"},
        "deposited_ug": trip_dep,
    }

    alternative = None
    recommendation = "Your route is the best possible route for minimal exposure."
    user_dose = trip_dep

    if find_alternative and len(coords) >= 2:
        alternative = await _find_better_route(
            subject, coords[0], coords[-1], vehicle, geometry, duration_min,
            field, network, unique, user_dose,
            waypoint_count=len(coords),
        )
        if alternative and alternative.get("has_alternative"):
            recommendation = alternative.get("recommendation", recommendation)

    route_pollution = _pollution_along_route(field, sample_points, network)

    # Trim attribution to top 3 items per category
    attr_dict = attribution.as_dict()
    for key in ("by_activity", "by_source", "by_micro_environment"):
        items = attr_dict.get(key, [])
        if isinstance(items, list):
            attr_dict[key] = sorted(items, key=lambda x: x.get("value", 0), reverse=True)[:3]

    metrics_dict = metrics.as_dict()
    trip_regional = dict(exposure.regional_deposited_ug or {})
    trip_inhaled = float(exposure.total_inhaled_ug.get("pm2_5", 0) or 0)
    if trip_dep <= 0 and trip_regional:
        trip_dep = float(sum(trip_regional.values()))

    metrics_dict["deposited_today_ug"] = trip_dep
    metrics_dict["inhaled_today_ug"] = trip_inhaled
    metrics_dict["regional_burden_ug"] = trip_regional
    metrics_dict["lifetime_alveolar_burden_ug"] = float(metrics.alveolar_burden_ug)

    return {
        "metrics": metrics_dict,
        "exposure": {
            "total_inhaled_ug": exposure.total_inhaled_ug,
            "total_deposited_ug": exposure.total_deposited_ug,
        },
        "attribution": {
            "headline": attr_dict.get("headline", ""),
            "by_activity": attr_dict.get("by_activity", [])[:3],
            "by_source": attr_dict.get("by_source", [])[:3],
            "by_micro_environment": attr_dict.get("by_micro_environment", [])[:3],
        },
        "counterfactuals": [],
        "route": user_route,
        "alternative_route": alternative,
        "recommendation": recommendation,
        "route_pollution": route_pollution,
        "timeline": [
            {"start": s.start.isoformat(), "end": s.end.isoformat(), "label": s.label, "activity": s.activity}
            for s in timeline[:5]
        ],
        "state_history": [],
        "geo": {
            "center": [geometry[0][0], geometry[0][1]] if geometry else [VELLORE_CENTER[0], VELLORE_CENTER[1]],
            "lifetime_pm25": lifetime["lifetime_pm25"],
            "lifetime_pm25_raw": lifetime["raw_mean_pm25"],
            "lifetime_pm25_source": lifetime["source"],
            "lifetime_window": [lifetime["start"], lifetime["end"]],
            "cbi_reference_ug": cbi_reference_burden_ug(),
        },
        # Deprecated alias of geo (older clients)
        "vellore": {
            "center": [geometry[0][0], geometry[0][1]] if geometry else [VELLORE_CENTER[0], VELLORE_CENTER[1]],
            "lifetime_pm25": lifetime["lifetime_pm25"],
        },
        "data_disclaimer": "Modelled exposure from CAMS regional data + road-proximity adjustment (not live street monitors).",
    }


def _route_length_km(geometry: list[tuple[float, float]]) -> float:
    return sum(haversine_m(geometry[i], geometry[i + 1]) for i in range(len(geometry) - 1)) / 1000.0


def _pollution_along_route(field, sample_points, network) -> list[dict]:
    now = departure_utc() if SIM_DAY else datetime.now(timezone.utc)
    out = []
    for pt in sample_points:
        idx = _nearest_sample_index(pt, sample_points)
        regional = field.sample(idx, now)
        if not regional:
            continue
        regional = correct_regional(regional, pt)
        local = downscale(regional, pt, network, now)
        conc = _apply_vellore_floors(local.concentrations)
        conc = get_physics_ml_engine().apply_spatial_correction(conc, pt)
        conc = _road_dust_boost(conc, network, pt)
        pm25 = conc.get("pm2_5", 0)
        pm10 = conc.get("pm10", 0)
        out.append({
            "lat": pt[0], "lon": pt[1],
            "pm2_5": pm25, "pm10": pm10,
            "dust": conc.get("dust", 0),
            "no2": conc.get("no2", 0),
            "cpcb_aqi": round(_cpcb_aqi(pm25, pm10), 0),
            "index": idx,
        })
    return out


async def _find_better_route(
    subject: Subject,
    origin: tuple[float, float],
    destination: tuple[float, float],
    vehicle: str,
    user_geometry: list[tuple[float, float]],
    user_duration_min: float,
    field, network, sample_points: list[tuple[float, float]], user_dose_ug: float,
    waypoint_count: int = 2,
) -> dict[str, Any]:
    """Compare OSRM routes — always surface a meaningful alternative when one exists."""
    vm = VEHICLE_MODES.get(vehicle, VEHICLE_MODES["walking"])
    mode = "walking" if vm["osrm_profile"] == "foot" else "driving"
    user_dist = _route_length_km(user_geometry)

    empty = {
        "has_alternative": False,
        "is_better": False,
        "comparison_type": "none",
        "geometry": [],
        "message": "No alternative route found by the road network.",
        "recommendation": "Your route is the best possible route for minimal exposure.",
    }

    try:
        routes = await asyncio.wait_for(fetch_route(origin, destination, mode, alternatives=True), timeout=10.0)
    except Exception:
        return empty

    if not routes:
        return empty

    # The user-route network is clipped to that route's envelope; an alternative
    # that leaves it would be scored against missing roads and look cleaner
    # than it is. Clip to the envelope of every candidate instead.
    envelope = list(sample_points)
    for route in routes[:4]:
        envelope.extend(resample_polyline(route.geometry, ROUTE_SAMPLE_POINTS))
    network = await asyncio.to_thread(roads_for_route, envelope)

    walker = ExposureWalker(subject, field, network, sample_points, STEP_MINUTES)
    candidates: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _eval_route(route_geom: list[tuple[float, float]], duration_s: float) -> dict[str, Any] | None:
        if not _geometries_distinct(route_geom, user_geometry):
            return None
        key = f"{round(_route_length_km(route_geom), 2)}:{len(route_geom)}"
        if key in seen_keys:
            return None
        seen_keys.add(key)
        alt_duration = max(5.0, _mode_duration_s(vehicle, route_geom, duration_s) / 60.0)
        alt_dist = _route_length_km(route_geom)
        routine = _build_commute_routine(route_geom, vehicle, alt_duration)
        timeline = expand_routine(
            routine, sim_day(), {0: route_geom}, {0: alt_duration}, fill_gaps=False
        )
        result = walker.walk(timeline, engine=None)
        dose = result.total_deposited_ug.get("pm2_5", 0)
        return {
            "geometry": route_geom,
            "dose": dose,
            "duration_minutes": alt_duration,
            "distance_km": alt_dist,
        }

    for route in routes[:4]:
        cand = _eval_route(route.geometry, route.duration_s)
        if cand:
            candidates.append(cand)

    # Multi-waypoint detour: direct start→end is often shorter than via intermediate points.
    if waypoint_count > 2 and routes:
        direct = routes[0]
        if _route_length_km(direct.geometry) < user_dist * 0.985:
            cand = _eval_route(direct.geometry, direct.duration_s)
            if cand and cand not in candidates:
                candidates.append(cand)

    if not candidates:
        return empty

    best_pollution = min(candidates, key=lambda c: c["dose"])
    shortest = min(candidates, key=lambda c: c["distance_km"])
    fastest = min(candidates, key=lambda c: c["duration_minutes"])

    pollution_better = best_pollution["dose"] < user_dose_ug * 0.97
    shorter = shortest["distance_km"] < user_dist * 0.97
    faster = fastest["duration_minutes"] < user_duration_min * 0.97

    if pollution_better:
        chosen, comparison_type = best_pollution, "pollution"
        reduction = user_dose_ug - chosen["dose"]
        recommendation = (
            f"Lower-exposure route found — saves {100 * reduction / max(user_dose_ug, 1e-9):.0f}% "
            f"PM2.5 dose ({reduction:.0f} µg) vs your route."
        )
    elif shorter:
        chosen, comparison_type = shortest, "distance"
        saved_km = user_dist - chosen["distance_km"]
        recommendation = (
            f"Your route is best for air-quality exposure. A direct shortcut is "
            f"{saved_km:.1f} km shorter ({chosen['distance_km']:.1f} km vs {user_dist:.1f} km)."
        )
    elif faster:
        chosen, comparison_type = fastest, "duration"
        saved_min = user_duration_min - chosen["duration_minutes"]
        recommendation = (
            f"Your route is best for exposure. Alternative is {saved_min:.0f} min faster "
            f"({chosen['duration_minutes']:.0f} vs {user_duration_min:.0f} min)."
        )
    else:
        chosen, comparison_type = shortest, "similar"
        recommendation = (
            "Your route is the best possible route for minimal exposure. "
            "The dashed line shows the nearest OSRM alternative for comparison."
        )

    dose_delta = user_dose_ug - chosen["dose"]
    dist_delta = user_dist - chosen["distance_km"]
    time_delta = user_duration_min - chosen["duration_minutes"]

    return {
        "has_alternative": True,
        "is_better": pollution_better,
        "comparison_type": comparison_type,
        "geometry": [[p[0], p[1]] for p in chosen["geometry"]],
        "duration_minutes": chosen["duration_minutes"],
        "distance_km": chosen["distance_km"],
        "deposited_ug": chosen["dose"],
        "user_distance_km": user_dist,
        "user_duration_minutes": user_duration_min,
        "user_deposited_ug": user_dose_ug,
        "dose_reduction_ug": max(0.0, dose_delta),
        "dose_reduction_percent": max(0.0, 100.0 * dose_delta / max(user_dose_ug, 1e-9)),
        "distance_delta_km": dist_delta,
        "duration_delta_min": time_delta,
        "message": recommendation,
        "recommendation": recommendation,
    }


def _geometries_distinct(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    """True when two polylines represent meaningfully different paths."""
    if len(a) < 2 or len(b) < 2:
        return False
    len_a = _route_length_km(a)
    len_b = _route_length_km(b)
    max_len = max(len_a, len_b, 1e-6)
    if abs(len_a - len_b) / max_len >= 0.025:
        return True
    mid_a = a[len(a) // 2]
    mid_b = b[len(b) // 2]
    if haversine_m(mid_a, mid_b) > 120:
        return True
    return haversine_m(a[0], b[0]) > 80 or haversine_m(a[-1], b[-1]) > 80


def _geometries_similar(a, b, thresh=0.002) -> bool:
    return not _geometries_distinct(a, b)
