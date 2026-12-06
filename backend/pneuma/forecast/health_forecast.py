"""Multi-day health outlook from forecast pollution + digital twin forward integration."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import numpy as np

from ..data.openmeteo import EnvironmentField, fetch_environment, fetch_long_term_pm25
from ..data.osm import resample_polyline
from ..data.vellore_roads import roads_for_route
from ..forecast.csgk import (
    CSGK_MODEL_NAME,
    apply_csgk_to_field,
    climate_season_summary,
)
from ..schemas.models import SubjectIn, WaypointIn
from ..service_route import (
    ROUTE_SAMPLE_POINTS,
    STEP_MINUTES,
    VELLORE_LIFETIME_PM25,
    _build_commute_routine,
    _route_length_km,
    _snap_route,
    _waypoints_to_coords,
)
from ..simulation.exposure import simulate_day
from ..subject import subject_from_schema
from ..twin.engine import LungTwinEngine
from ..twin.state import StateIndex, seed_lifetime_burden

__all__ = ["run_health_forecast"]


def _extend_field_for_horizon(field: EnvironmentField, horizon_days: int) -> EnvironmentField:
    """Extend air-quality series beyond CAMS 7-day cap using damped persistence."""
    if horizon_days <= 7 or not field.air:
        return field
    air = field.air[0]
    if len(air.times) < 24:
        return field
    last_pm25 = float(air.values.get("pm2_5", np.array([35.0]))[-24:].mean())
    last_pm10 = float(air.values.get("pm10", np.array([55.0]))[-24:].mean())
    last_times = air.times[-1]
    extra_times: list[datetime] = []
    extra_pm25: list[float] = []
    extra_pm10: list[float] = []
    for h in range(1, (horizon_days - 7) * 24 + 1):
        t = last_times + timedelta(hours=h)
        decay = 0.98 ** (h / 24)
        extra_times.append(t)
        extra_pm25.append(last_pm25 * decay + 35.0 * (1 - decay))
        extra_pm10.append(last_pm10 * decay + 55.0 * (1 - decay))
    if extra_times:
        air.times = list(air.times) + extra_times
        for key, arr in list(air.values.items()):
            if key == "pm2_5":
                air.values[key] = np.concatenate([arr, np.array(extra_pm25)])
            elif key == "pm10":
                air.values[key] = np.concatenate([arr, np.array(extra_pm10)])
            else:
                tail = arr[-1] if len(arr) else 0.0
                air.values[key] = np.concatenate([arr, np.full(len(extra_times), tail)])
        # Mirror extension onto other air series locations
        for series in field.air[1:]:
            if len(series.times) >= len(air.times):
                continue
            n_extra = len(extra_times)
            series.times = list(series.times) + extra_times
            for key, arr in list(series.values.items()):
                if key == "pm2_5":
                    series.values[key] = np.concatenate([arr, np.array(extra_pm25)])
                elif key == "pm10":
                    series.values[key] = np.concatenate([arr, np.array(extra_pm10)])
                else:
                    tail = arr[-1] if len(arr) else 0.0
                    series.values[key] = np.concatenate([arr, np.full(n_extra, tail)])
    return field


def _trend(current: float, previous: float) -> str:
    if current > previous * 1.05:
        return "increasing"
    if current < previous * 0.95:
        return "decreasing"
    return "stable"


async def run_health_forecast(
    waypoints: list[WaypointIn],
    subject_in: SubjectIn,
    vehicle: str = "two_wheeler",
    horizons: list[int] | None = None,
) -> dict[str, Any]:
    horizons = horizons or [3, 5]
    max_horizon = max(horizons)
    if len(waypoints) < 2:
        raise ValueError("At least 2 waypoints required.")

    subject = subject_from_schema(subject_in)
    coords = _waypoints_to_coords(waypoints)
    geometry, duration_s = await _snap_route(coords, vehicle)
    duration_min = max(5.0, duration_s / 60.0)
    sample_points = resample_polyline(geometry, ROUTE_SAMPLE_POINTS)
    unique = list({(round(p[0], 4), round(p[1], 4)): p for p in sample_points}.values())

    # +1 UTC day: the local commute date can lead the UTC date (see service_route).
    forecast_days = min(7, max_horizon + 1)
    field, network, lifetime = await asyncio.gather(
        fetch_environment(unique, past_days=0, forecast_days=forecast_days),
        asyncio.to_thread(roads_for_route, unique),
        fetch_long_term_pm25(geometry[0][0], geometry[0][1]),
    )
    field = _extend_field_for_horizon(field, max_horizon)

    engine = LungTwinEngine(subject, start_time=datetime.now(timezone.utc))
    seed_lifetime_burden(
        engine.state, subject.age_years, lifetime["lifetime_pm25"], engine.phenotype.clearance_modifier
    )

    daily: list[dict[str, Any]] = []
    day_climates: list[dict[str, float]] = []
    prev_rri = 0.0

    for day_offset in range(max_horizon):
        sim_day = date.today() + timedelta(days=day_offset)
        # CSGK corrects the CAMS field for this calendar day (±40% blend).
        climate = apply_csgk_to_field(field, unique, sim_day, commute_hour=8)
        day_climates.append(climate)

        routine = _build_commute_routine(geometry, vehicle, duration_min, f"Commute day {day_offset + 1}")
        exposure, _ = simulate_day(
            subject, routine, sim_day, field, network,
            unique, engine, {0: geometry}, {0: duration_min},
            step_minutes=STEP_MINUTES,
            fill_gaps=False,
        )
        m = engine.metrics()
        rri = m.respiratory_risk_index
        pm25_mean = float(exposure.total_inhaled_ug.get("pm2_5", 0)) / max(duration_min, 1)
        daily.append({
            "day": day_offset + 1,
            "date": sim_day.isoformat(),
            "rri": round(rri, 1),
            "lbi": round(m.lung_burden_index, 1),
            "cbi": round(m.chronic_burden_index, 1),
            "deposited_ug": round(exposure.total_deposited_ug.get("pm2_5", 0), 2),
            "inflammation": round(m.inflammation, 3),
            "trend": _trend(rri, prev_rri) if day_offset > 0 else "baseline",
            "pm25_inhaled_rate": round(pm25_mean, 2),
            "csgk_pm25": round(climate.get("csgk_mean_pm25", 0), 1),
            "cams_pm25": round(climate.get("cams_mean_pm25", 0), 1),
        })
        prev_rri = rri
        idx_i = StateIndex.response_by_key["inflammation"]
        idx_s = StateIndex.response_by_key["signal"]
        engine.state.vector[idx_i] *= 0.92
        engine.state.vector[idx_s] *= 0.88

    lat0 = float(unique[0][0]) if unique else 0.0
    climate_pack = climate_season_summary(day_climates, date.today(), max_horizon, latitude=lat0)

    horizon_snapshots: dict[str, Any] = {}
    for h in horizons:
        if h <= len(daily):
            snap = daily[h - 1]
            baseline = daily[0]
            horizon_snapshots[str(h)] = {
                **snap,
                "delta_rri": round(snap["rri"] - baseline["rri"], 1),
                "delta_lbi": round(snap["lbi"] - baseline["lbi"], 1),
                "concern_level": (
                    "high" if snap["rri"] >= 60
                    else "moderate" if snap["rri"] >= 35
                    else "low"
                ),
                "explanation": (
                    f"By day {h}, CSGK-adjusted commute exposure projects RRI {snap['rri']:.0f} "
                    f"({snap['trend']} vs prior day). "
                    f"Deposited PM2.5 on that commute: {snap['deposited_ug']:.1f} µg. "
                    f"Route field uses {CSGK_MODEL_NAME} blended with Open-Meteo CAMS "
                    f"(correction capped at ±40%)."
                ),
            }

    return {
        "horizons": horizon_snapshots,
        "daily_series": daily,
        "route_summary": {
            "distance_km": round(_route_length_km(geometry), 2),
            "duration_minutes": duration_min,
            "vehicle": vehicle,
        },
        "climate_impact": climate_pack.get("climate_impact", ""),
        "season_impact": climate_pack.get("season_impact", ""),
        "season_label": climate_pack.get("season_label", ""),
        "climate_means": climate_pack.get("means", {}),
        "lifetime_pm25": lifetime["lifetime_pm25"],
        "model_note": (
            f"{CSGK_MODEL_NAME}: graph kriging over the snapped-route nodes with wind-aware "
            "edges and climate/season features, bounded-blended with CAMS (±40%). "
            "Digital twin state is carried across commute days. Not a clinical prediction."
        ),
    }
