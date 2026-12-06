"""Urban concentration floors and road-proximity boosts (shared by route + exposure)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .data.vellore_roads import RoadNetwork

VELLORE_PM25_FLOOR = 35.0
VELLORE_PM10_FLOOR = 55.0
VELLORE_DUST_FLOOR = 20.0

ROAD_DUST_MULTIPLIER: dict[str, float] = {
    "motorway": 1.0, "trunk": 1.9, "primary": 1.7, "secondary": 1.5,
    "tertiary": 1.3, "unclassified": 1.2, "residential": 1.1,
    "living_street": 1.05, "service": 1.15,
}


def apply_vellore_floors(conc: dict[str, float]) -> dict[str, float]:
    """Hourly urban floors of the submitted model (disabled by default)."""
    from .model_options import OPTIONS

    out = dict(conc)
    if not OPTIONS.urban_floor:
        # Keep the PM10 >= PM2.5 consistency without imposing a prior level.
        out["pm10"] = max(out.get("pm10", 0.0), out.get("pm2_5", 0.0))
        return out
    out["pm2_5"] = max(out.get("pm2_5", 0), VELLORE_PM25_FLOOR)
    out["pm10"] = max(out.get("pm10", 0), VELLORE_PM10_FLOOR)
    dust = out.get("dust", 0)
    out["dust"] = max(dust, VELLORE_DUST_FLOOR)
    out["pm10"] = max(out["pm10"], out["pm2_5"] * 1.4 + out["dust"] * 0.3)
    return out


def apply_road_dust_boost(
    conc: dict[str, float], network: "RoadNetwork", point: tuple[float, float]
) -> dict[str, float]:
    nearby = network.nearest_roads(point, max_distance_m=80.0, limit=1)
    if not nearby:
        return conc
    from .model_options import OPTIONS

    seg, dist, _bearing = nearby[0]
    mult = ROAD_DUST_MULTIPLIER.get(seg.highway, 1.1)
    proximity = max(0.3, 1.0 - dist / 80.0)
    out = dict(conc)
    out["pm10"] = out.get("pm10", 0) * (1.0 + (mult - 1.0) * proximity)
    out["dust"] = out.get("dust", 0) * (1.0 + (mult - 1.0) * proximity * 0.8)
    out["pm2_5"] = out.get("pm2_5", 0) * (1.0 + (mult - 1.0) * proximity * 0.25 * OPTIONS.m("road_dust"))
    return out


def enrich_concentrations(
    conc: dict[str, float],
    network: "RoadNetwork",
    point: tuple[float, float],
) -> dict[str, float]:
    from .fusion.physics_ml_engine import get_physics_ml_engine

    out = apply_vellore_floors(conc)
    out = apply_road_dust_boost(out, network, point)
    return get_physics_ml_engine().apply_spatial_correction(out, point)
