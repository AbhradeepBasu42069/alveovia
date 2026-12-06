"""
Orchestration layer: wires data, physics, ML and the twin into one call.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, time, timezone
from typing import Any

from .data.openmeteo import fetch_environment
from .data.osm import fetch_road_network, fetch_route, resample_polyline
from .physiology.ventilation import Subject
from .schemas.models import SimulateRequest, SubjectIn
from .simulation.exposure import simulate_day
from .simulation.routine import DEMO_ROUTINES, Routine, expand_routine
from .twin.engine import LungTwinEngine
from .twin.state import seed_lifetime_burden
from .xai.attribution import attribute_exposure, counterfactual_menu
from .subject import subject_from_schema


def routine_from_key(key: str) -> Routine:
    if key not in DEMO_ROUTINES:
        raise ValueError(f"Unknown routine: {key}. Available: {list(DEMO_ROUTINES)}")
    return DEMO_ROUTINES[key]


DEMO_DESCRIPTIONS = {
    "delhi_cyclist": "Cycle commuter in Delhi — high exertion in traffic, morning inversion exposure.",
    "delhi_metro": "Metro commuter in Delhi — underground rail dust dominates, lower exertion.",
    "london_driver": "Car commuter in London — cabin filter protection but sitting in exhaust plumes.",
    "homebound": "Work-from-home profile — kitchen cooking is the biggest PM peak.",
}


async def run_simulation(req: SimulateRequest) -> dict[str, Any]:
    subject = subject_from_schema(req.subject)
    if req.routine_key:
        routine = routine_from_key(req.routine_key)
    elif req.routine:
        from .simulation.routine import Place, Anchor, Commute
        places = {
            p.key: Place(p.key, p.label, p.latitude, p.longitude, p.micro_environment)
            for p in req.routine.places
        }
        routine = Routine(
            name=req.routine.name,
            places=places,
            anchors=[
                Anchor(
                    a.place_key, time.fromisoformat(a.start), time.fromisoformat(a.end),
                    a.activity, a.day_type, a.micro_environment, a.label,
                )
                for a in req.routine.anchors
            ],
            commutes=[
                Commute(
                    c.origin_key, c.destination_key, time.fromisoformat(c.start),
                    c.mode, c.duration_minutes, c.day_type, c.label,
                )
                for c in req.routine.commutes
            ],
            timezone_offset_minutes=req.routine.timezone_offset_minutes,
        )
    else:
        routine = DEMO_ROUTINES["delhi_cyclist"]

    sim_day = req.day or date.today()

    # Collect all points we need data for.
    all_coords = [(p.latitude, p.longitude) for p in routine.places.values()]
    route_geometries: dict[int, list[tuple[float, float]]] = {}
    route_durations: dict[int, float] = {}

    for i, commute in enumerate(routine.commutes):
        if not commute.applies_on(sim_day):
            continue
        origin = routine.places.get(commute.origin_key)
        dest = routine.places.get(commute.destination_key)
        if origin and dest:
            try:
                routes = await fetch_route(origin.coords, dest.coords, commute.travel_mode)
                if routes:
                    route_geometries[i] = routes[0].geometry
                    route_durations[i] = routes[0].duration_s / 60.0
                    all_coords.extend(resample_polyline(routes[0].geometry, 8))
            except Exception:
                all_coords.extend([origin.coords, dest.coords])

    # Deduplicate nearby points.
    unique_coords = list({(round(c[0], 3), round(c[1], 3)): c for c in all_coords}.values())

    field, network = await asyncio.gather(
        fetch_environment(unique_coords, past_days=1, forecast_days=3),
        fetch_road_network(unique_coords, pad_m=600.0),
    )

    # Initialise twin with lifetime burden.
    engine = LungTwinEngine(subject, start_time=datetime.now(timezone.utc))
    if req.seed_lifetime_burden:
        seed_lifetime_burden(
            engine.state, subject.age_years, req.lifetime_mean_pm25,
            engine.phenotype.clearance_modifier,
        )

    exposure, timeline = simulate_day(
        subject, routine, sim_day, field, network,
        unique_coords, engine, route_geometries, route_durations,
    )

    metrics = engine.metrics()
    attribution = attribute_exposure(exposure)
    counterfactuals = counterfactual_menu(exposure, attribution)

    planner_cls = __import__(
        "pneuma.optimize.planner", fromlist=["DayPlanner"]
    ).DayPlanner
    planner = planner_cls(
        subject, field, network, unique_coords,
        route_geometries, route_durations,
    )
    optimization = planner.optimise(routine, sim_day, max_candidates=60)

    return {
        "metrics": metrics.as_dict(),
        "exposure": exposure.as_dict(include_steps=False),
        "attribution": attribution.as_dict(),
        "counterfactuals": [c.as_dict() for c in counterfactuals],
        "optimization": optimization.as_dict(),
        "timeline": [
            {
                "start": s.start.isoformat(),
                "end": s.end.isoformat(),
                "activity": s.activity,
                "label": s.label,
                "moving": s.moving,
                "micro_environment": s.micro_environment,
            }
            for s in timeline
        ],
        "state_history": engine.history_series(),
    }


async def get_air_quality(lat: float, lon: float) -> dict[str, Any]:
    from .fusion.hyperlocal import downscale

    field = await fetch_environment([(lat, lon)], past_days=0, forecast_days=1)
    network = await fetch_road_network([(lat, lon)], pad_m=500.0)
    now = datetime.now(timezone.utc)
    regional = field.sample(0, now)
    local = downscale(regional, (lat, lon), network, now)
    return {
        "latitude": lat,
        "longitude": lon,
        "timestamp": now.isoformat(),
        "concentrations": local.concentrations,
        "hyperlocal": local.as_dict(),
        "stability_class": local.stability_class,
        "stability_label": local.stability_label,
    }
