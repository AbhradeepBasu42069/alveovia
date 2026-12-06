"""FastAPI route handlers."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, HTTPException

from ...physiology.constants import ACTIVITIES, PHENOTYPES
from ...schemas.models import (
    AirQualityOut,
    AssimilateRequest,
    DemoRoutineOut,
    ForecastHealthRequest,
    HealthOut,
    NotificationRequest,
    PhenotypeOut,
    RoutePreviewRequest,
    RouteSimulateRequest,
    RouteSimulateResponse,
    SimulateRequest,
    SimulateResponse,
    VehicleModeOut,
    WaypointIn,
)
from ...forecast.health_forecast import run_health_forecast
from ...notifications.hazards import scan_route_hazards
from ...data.map_context import get_map_context
from ...data.traffic import fetch_traffic_flow
from ...fusion.physics_ml_engine import get_physics_ml_engine
from ...service_route import preview_route, run_route_simulation, _waypoints_to_coords
from ...vellore import VEHICLE_MODES
from ... import __version__

router = APIRouter()


def _lazy_demo_routines():
    from ...simulation.routine import DEMO_ROUTINES
    return DEMO_ROUTINES


def _lazy_run_simulation():
    from ...service import run_simulation
    return run_simulation


def _lazy_demo_descriptions():
    from ...service import DEMO_DESCRIPTIONS
    return DEMO_DESCRIPTIONS


def _lazy_get_air_quality():
    from ...service import get_air_quality
    return get_air_quality


@router.get("/health", response_model=HealthOut)
async def health():
    ml = get_physics_ml_engine()
    loaded = ml.models_loaded
    return HealthOut(
        status="ok",
        version=__version__,
        models_loaded=loaded,
    )


@router.get("/demo-routines", response_model=list[DemoRoutineOut])
async def demo_routines():
    DEMO_ROUTINES = _lazy_demo_routines()
    DEMO_DESCRIPTIONS = _lazy_demo_descriptions()
    return [
        DemoRoutineOut(key=k, name=r.name, description=DEMO_DESCRIPTIONS.get(k, ""))
        for k, r in DEMO_ROUTINES.items()
    ]


@router.get("/phenotypes", response_model=list[PhenotypeOut])
async def phenotypes():
    return [
        PhenotypeOut(key=k, label=p.label, description=p.description)
        for k, p in PHENOTYPES.items()
    ]


@router.get("/activities")
async def activities():
    return [
        {"key": k, "label": a.label, "met": a.met, "outdoor": a.outdoor}
        for k, a in ACTIVITIES.items()
    ]


@router.post("/route-preview")
async def route_preview(req: RoutePreviewRequest):
    """Snap clicked waypoints to drivable roads (OSRM)."""
    try:
        return await preview_route(req.waypoints, req.vehicle)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/simulate-route", response_model=RouteSimulateResponse)
async def simulate_route(req: RouteSimulateRequest):
    """Simulate a user-drawn commute route with live pollution data."""
    try:
        result = await run_route_simulation(
            req.waypoints, req.subject, req.vehicle, req.label, req.find_alternative,
        )
        return RouteSimulateResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/twin/assimilate")
async def twin_assimilate(req: AssimilateRequest):
    """Assimilate home spirometry into the lung twin with the ensemble Kalman filter."""
    from datetime import datetime, timezone

    from ...subject import subject_from_schema
    from ...twin.assimilation import assimilate_series
    from ...twin.engine import DepositionInput, LungTwinEngine
    from ...twin.state import seed_lifetime_burden

    if not req.days:
        raise HTTPException(status_code=400, detail="days must not be empty")
    if not 5 <= req.n_members <= 200 or req.sigma_ml <= 0:
        raise HTTPException(status_code=400, detail="n_members must be 5-200 and sigma_ml positive")
    subject = subject_from_schema(req.subject)
    engine = LungTwinEngine(subject, start_time=datetime.now(timezone.utc))
    if req.lifetime_pm25 is not None:
        seed_lifetime_burden(engine.state, subject.age_years, req.lifetime_pm25,
                             engine.phenotype.clearance_modifier)
    days = [(DepositionInput(1.0, dict(d.regional_ug), source_mix=dict(d.source_mix)), d.fev1_ml)
            for d in req.days]
    try:
        return assimilate_series(engine, days, req.sigma_ml, req.n_members, req.seed)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/vehicle-modes", response_model=list[VehicleModeOut])
async def vehicle_modes():
    return [
        VehicleModeOut(key=k, label=v["label"], icon=v["icon"])
        for k, v in VEHICLE_MODES.items()
    ]


@router.get("/map/config")
async def map_config():
    """Default map viewport (location-agnostic). Clients may override after search."""
    return {
        "center": {"lat": 20.0, "lon": 0.0},
        "zoom": 2,
        "timezone_offset": None,
    }


@router.get("/vellore/config")
async def vellore_config_alias():
    """Deprecated alias of /map/config (kept for older clients)."""
    return await map_config()


@router.get("/geocode")
async def geocode_places(q: str, limit: int = 5):
    """Forward-geocode a place name worldwide (Nominatim)."""
    if not q or not q.strip():
        return []
    try:
        from ...data.osm import geocode
        return await geocode(q.strip(), limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/simulate", response_model=SimulateResponse)
async def simulate(req: SimulateRequest):
    try:
        result = await _lazy_run_simulation()(req)
        return SimulateResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/air-quality", response_model=AirQualityOut)
async def air_quality(latitude: float = 12.9165, longitude: float = 79.1325):
    try:
        result = await _lazy_get_air_quality()(latitude, longitude)
        return AirQualityOut(**result)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/map/context")
async def map_context(latitude: float = 12.9165, longitude: float = 79.1325):
    try:
        return await get_map_context(latitude, longitude)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/map/traffic")
async def map_traffic(
    min_lat: float, min_lon: float, max_lat: float, max_lon: float,
):
    return await fetch_traffic_flow(min_lat, min_lon, max_lat, max_lon)


@router.post("/forecast-health")
async def forecast_health(req: ForecastHealthRequest):
    try:
        return await run_health_forecast(
            req.waypoints, req.subject, req.vehicle, req.horizons,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/notifications")
async def notifications(req: NotificationRequest):
    try:
        coords = _waypoints_to_coords(req.waypoints) if req.waypoints else [(12.9165, 79.1325)]
        items = await scan_route_hazards(coords, req.vehicle)
        return {"notifications": items}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
