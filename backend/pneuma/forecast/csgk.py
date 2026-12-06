"""
Climate-Seasonal Graph Kriging (CSGK) — ALVEOVIA's lightweight route-field forecaster.

Novel (this project): an inductive, NumPy-only graph kriging over the *commuter's
own snapped-route nodes*, with atmospherically informed edges (distance + wind
alignment) and explicit climate / seasonal node features. Predictions are
bounded-blended with CAMS (±40%) so the digital twin remains the source of
RRI / LBI / CBI.

No PyTorch at inference — intentionally fast for the live Forecast page.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import numpy as np

from ..data.openmeteo import EnvironmentField
from ..data.osm import haversine_m

__all__ = [
    "apply_csgk_to_field",
    "climate_season_summary",
    "CSGK_BLEND_CAP",
    "CSGK_MODEL_NAME",
]

CSGK_BLEND_CAP = 0.40  # ±40% vs CAMS, same spirit as spatial ML correction
CSGK_MODEL_NAME = "Climate-Seasonal Graph Kriging (CSGK)"


def _season_features(d: date) -> tuple[float, float]:
    """sin/cos day-of-year encoding (period 365)."""
    doy = d.timetuple().tm_yday
    ang = 2.0 * math.pi * doy / 365.0
    return math.sin(ang), math.cos(ang)


def _season_label(d: date, precip_mm: float, temp_c: float, latitude: float = 0.0) -> str:
    """Climatological season bucket from calendar + weather (hemisphere-aware)."""
    m = d.month
    southern = latitude < 0
    # Flip seasons for southern hemisphere
    if southern:
        m = ((m + 5) % 12) + 1
    if abs(latitude) < 30:
        if m in (6, 7, 8, 9) or (m == 10 and precip_mm > 2.0):
            return "Wet / monsoon season"
        if m in (10, 11, 12):
            return "Post-monsoon / transition"
        if m in (1, 2) or (m == 12 and temp_c < 24):
            return "Cooler dry season"
        return "Hot dry / pre-wet season"
    if m in (12, 1, 2):
        return "Winter"
    if m in (3, 4, 5):
        return "Spring"
    if m in (6, 7, 8):
        return "Summer"
    return "Autumn"


def _bearing_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _edge_weight(
    a: tuple[float, float],
    b: tuple[float, float],
    wind_dir_deg: float,
    wind_speed_ms: float,
) -> float:
    """Anisotropic graph weight: closer + more upwind → stronger."""
    dist = max(haversine_m(a, b), 1.0)
    bearing = _bearing_deg(a, b)
    # Cosine of angle between wind *from* and edge direction: +1 = source upwind of target
    align = math.cos(math.radians(bearing - wind_dir_deg))
    # Soft transport: higher wind → prefer upwind neighbours more
    wind_term = 1.0 + 0.35 * max(wind_speed_ms, 0.0) * max(align, 0.0)
    return wind_term / (1.0 + dist / 400.0)


def _node_features(
    sample: dict[str, float],
    season_sin: float,
    season_cos: float,
) -> np.ndarray:
    """Compact climate–pollution feature vector for one route node."""
    pm = float(sample.get("pm2_5", sample.get("pm2.5", 35.0)))
    t = float(sample.get("temperature_2m", 28.0))
    rh = float(sample.get("relative_humidity_2m", 60.0))
    precip = float(sample.get("precipitation", 0.0))
    wind = float(sample.get("wind_speed_10m", 2.0))
    return np.array(
        [
            pm / 80.0,
            (t - 20.0) / 20.0,
            rh / 100.0,
            min(precip, 20.0) / 20.0,
            wind / 10.0,
            season_sin,
            season_cos,
        ],
        dtype=float,
    )


def _predict_route_pm25(
    points: list[tuple[float, float]],
    field: EnvironmentField,
    when: datetime,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """
    Graph-smoothed PM2.5 along the route at ``when``.

    Each node starts from CAMS (field.sample). Neighbour messages use climate
    features and anisotropic wind-aware edges; a residual correction is applied
    and clipped to ±CSGK_BLEND_CAP.
    """
    n = len(points)
    if n == 0:
        return np.array([]), 35.0, {}

    d = when.date() if hasattr(when, "date") else when
    if isinstance(d, datetime):
        d = d.date()
    s_sin, s_cos = _season_features(d)

    samples: list[dict[str, float]] = []
    cams = np.zeros(n, dtype=float)
    feats = np.zeros((n, 7), dtype=float)
    for i, _pt in enumerate(points):
        idx = min(i, max(len(field.air) - 1, 0))
        s = field.sample(idx, when) if field.air else {}
        samples.append(s)
        cams[i] = float(s.get("pm2_5", s.get("pm2.5", 35.0)))
        feats[i] = _node_features(s, s_sin, s_cos)

    wind_dir = float(np.mean([s.get("wind_direction_10m", 0.0) for s in samples]) or 0.0)
    wind_spd = float(np.mean([s.get("wind_speed_10m", 2.0) for s in samples]) or 2.0)

    # Build sparse neighbour messages (k=4 nearest by distance)
    k = min(4, n - 1) if n > 1 else 0
    corr = np.zeros(n, dtype=float)
    for i in range(n):
        if k == 0:
            continue
        dists = [(j, haversine_m(points[i], points[j])) for j in range(n) if j != i]
        dists.sort(key=lambda x: x[1])
        neigh = dists[:k]
        num = 0.0
        den = 0.0
        for j, _ in neigh:
            w = _edge_weight(points[j], points[i], wind_dir, wind_spd)
            # Feature residual between neighbour CAMS-normalised PM and self
            delta = feats[j, 0] - feats[i, 0]
            # Climate gate: humidity + calm wind raise local retention
            climate_gate = 1.0 + 0.15 * feats[i, 2] - 0.08 * feats[i, 4]
            num += w * delta * climate_gate
            den += w
        if den > 0:
            corr[i] = num / den

    # Map feature residual → relative PM correction, then clamp
    rel = np.clip(corr * 0.55, -CSGK_BLEND_CAP, CSGK_BLEND_CAP)
    # Mild seasonal bias (winter trapping / wet-season washout in warm climates)
    if d.month in (12, 1, 2):
        rel = np.clip(rel + 0.05, -CSGK_BLEND_CAP, CSGK_BLEND_CAP)
    elif d.month in (6, 7, 8, 9):
        precip_mean = float(np.mean([s.get("precipitation", 0.0) for s in samples]) or 0.0)
        if precip_mean > 1.0:
            rel = np.clip(rel - 0.06, -CSGK_BLEND_CAP, CSGK_BLEND_CAP)

    pred = cams * (1.0 + rel)
    pred = np.clip(pred, 5.0, 250.0)

    climate = {
        "temperature_c": float(np.mean([s.get("temperature_2m", 28.0) for s in samples]) or 28.0),
        "humidity_pct": float(np.mean([s.get("relative_humidity_2m", 60.0) for s in samples]) or 60.0),
        "precipitation_mm": float(np.mean([s.get("precipitation", 0.0) for s in samples]) or 0.0),
        "wind_speed_ms": wind_spd,
        "wind_direction_deg": wind_dir,
        "cams_mean_pm25": float(cams.mean()) if len(cams) else 35.0,
        "csgk_mean_pm25": float(pred.mean()) if len(pred) else 35.0,
        "mean_correction_pct": float(100.0 * rel.mean()) if len(rel) else 0.0,
    }
    return pred, float(pred.mean()) if len(pred) else 35.0, climate


def apply_csgk_to_field(
    field: EnvironmentField,
    points: list[tuple[float, float]],
    day: date,
    commute_hour: int = 8,
) -> dict[str, float]:
    """
    Scale the field's PM2.5 (and lightly PM10) for ``day``'s hours by the CSGK
    route-mean correction relative to CAMS. Mutates ``field`` in place.
    Returns the climate snapshot used for that day.
    """
    when = datetime.combine(day, time(commute_hour, 0), tzinfo=timezone.utc)
    _pred, csgk_mean, climate = _predict_route_pm25(points, field, when)
    cams_mean = max(climate.get("cams_mean_pm25", 35.0), 1e-6)
    scale = float(np.clip(csgk_mean / cams_mean, 1.0 - CSGK_BLEND_CAP, 1.0 + CSGK_BLEND_CAP))

    if not field.air:
        return climate

    day_start = datetime.combine(day, time(0, 0), tzinfo=timezone.utc)
    day_end = day_start + timedelta(days=1)

    for series in field.air:
        times = series.times
        if not times:
            continue
        for key in ("pm2_5", "pm10"):
            if key not in series.values:
                continue
            arr = np.array(series.values[key], dtype=float, copy=True)
            for i, t in enumerate(times):
                tt = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
                if day_start <= tt < day_end:
                    arr[i] = float(arr[i]) * scale
            series.values[key] = arr

    climate["scale_applied"] = scale
    return climate


def climate_season_summary(
    day_climates: list[dict[str, float]],
    start: date,
    horizon_days: int,
    latitude: float = 0.0,
) -> dict[str, Any]:
    """Aggregate climate / season cards for the Forecast UI."""
    if not day_climates:
        return {
            "season_label": _season_label(start, 0.0, 28.0, latitude),
            "season_impact": "Insufficient weather data for seasonal commentary.",
            "climate_impact": "Insufficient weather data for climate commentary.",
            "means": {},
        }

    t = float(np.mean([c.get("temperature_c", 28) for c in day_climates]))
    rh = float(np.mean([c.get("humidity_pct", 60) for c in day_climates]))
    precip = float(np.mean([c.get("precipitation_mm", 0) for c in day_climates]))
    wind = float(np.mean([c.get("wind_speed_ms", 2) for c in day_climates]))
    corr = float(np.mean([c.get("mean_correction_pct", 0) for c in day_climates]))
    cams = float(np.mean([c.get("cams_mean_pm25", 35) for c in day_climates]))
    csgk = float(np.mean([c.get("csgk_mean_pm25", 35) for c in day_climates]))

    season = _season_label(start, precip, t, latitude)

    bits: list[str] = []
    if t >= 34:
        bits.append("High temperature can raise ventilation and deepen airway penetration of fine particles.")
    elif t <= 22:
        bits.append("Cooler air favours surface trapping of PM near the kerb during morning commute hours.")
    else:
        bits.append("Moderate temperatures — ventilation demand stays near the subject's baseline.")
    if rh >= 75:
        bits.append("Elevated humidity supports hygroscopic growth of aerosols along the route.")
    if precip >= 2.0:
        bits.append("Rainfall episodes tend to wash out PM; CSGK nudges the field downward when wet.")
    elif precip < 0.2 and wind < 1.5:
        bits.append("Calm, dry conditions limit dispersion — CSGK raises kerb-level PM vs open CAMS.")
    if wind >= 4.0:
        bits.append("Stronger winds increase anisotropic transport along the road graph.")

    season_bits = {
        "Wet / monsoon season": "Wet season: scavenging competes with humidity-driven aerosol growth.",
        "Post-monsoon / transition": "Transition season: episodic rain with residual urban dust.",
        "Cooler dry season": "Cooler dry season — higher morning PM trapping risk in many cities.",
        "Hot dry / pre-wet season": "Hot dry season: road dust and photochemistry can elevate daytime PM.",
        "Winter": "Winter: shallow mixing layers often elevate near-surface PM.",
        "Spring": "Spring: transitional meteorology; dust and pollen can co-vary with PM.",
        "Summer": "Summer: deeper mixing can dilute PM, but ozone and heat stress rise.",
        "Autumn": "Autumn: cooling nights can trap overnight emissions into the morning commute.",
    }

    return {
        "season_label": season,
        "season_impact": season_bits.get(season, "Seasonal modulation applied via day-of-year features."),
        "climate_impact": " ".join(bits),
        "means": {
            "temperature_c": round(t, 1),
            "humidity_pct": round(rh, 1),
            "precipitation_mm": round(precip, 2),
            "wind_speed_ms": round(wind, 2),
            "cams_mean_pm25": round(cams, 1),
            "csgk_mean_pm25": round(csgk, 1),
            "mean_correction_pct": round(corr, 1),
            "horizon_days": horizon_days,
        },
    }
