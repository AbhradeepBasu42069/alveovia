"""Route hazard notifications from forecast pollution and NASA FIRMS fire data."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from ..data.http import shared_ssl_context

from ..config import settings
from ..data.openmeteo import fetch_environment
from ..service_route import _cpcb_aqi, _apply_vellore_floors, _route_length_km
from ..fusion.hyperlocal import downscale
from ..data.vellore_roads import roads_for_route

__all__ = ["scan_route_hazards"]


async def _fetch_firms_hotspots(lat: float, lon: float, radius_km: float = 25.0) -> list[dict]:
    """NASA FIRMS VIIRS hotspots (free, no API key for CSV endpoint)."""
    # Bounding box approx
    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * max(0.2, math.cos(math.radians(lat))))
    url = (
        "https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        "VIIRS_SNPP_NRT/{key}/{west},{south},{east},{north}"
    )
    key = getattr(settings, "firms_map_key", "") or "firms_public"
    if key == "firms_public":
        return []  # requires free MAP_KEY from NASA FIRMS
    try:
        bbox = f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}"
        full_url = url.format(key=key, west=lon - dlon, south=lat - dlat, east=lon + dlon, north=lat + dlat)
        async with httpx.AsyncClient(verify=shared_ssl_context(), timeout=15.0) as client:
            r = await client.get(full_url)
            if r.status_code != 200:
                return []
            lines = r.text.strip().split("\n")
            if len(lines) < 2:
                return []
            headers = lines[0].split(",")
            out = []
            for line in lines[1:6]:
                parts = line.split(",")
                if len(parts) >= len(headers):
                    row = dict(zip(headers, parts))
                    out.append(row)
            return out
    except Exception:
        return []


async def scan_route_hazards(
    waypoints: list[tuple[float, float]],
    vehicle: str = "two_wheeler",
) -> list[dict[str, Any]]:
    """Scan route corridor for pollution spikes and environmental hazards."""
    if len(waypoints) < 2:
        return [_all_clear()]

    lats = [p[0] for p in waypoints]
    lons = [p[1] for p in waypoints]
    center = (sum(lats) / len(lats), sum(lons) / len(lons))
    notifications: list[dict[str, Any]] = []

    try:
        field = await fetch_environment([center], past_days=0, forecast_days=3)
        network = roads_for_route(waypoints)
        now = datetime.now(timezone.utc)
        conc = field.sample(0, now)
        conc = _apply_vellore_floors(conc)
        local = downscale(conc, center, network, now)
        pm25 = local.concentrations.get("pm2_5", conc.get("pm2_5", 35))
        pm10 = local.concentrations.get("pm10", conc.get("pm10", 55))
        aqi = _cpcb_aqi(pm25, pm10)

        if aqi > 200:
            notifications.append({
                "id": "aqi-severe",
                "severity": "high",
                "title": "Severe air quality on route",
                "body": f"Modelled CPCB AQI ~{aqi:.0f} near your corridor. Consider rescheduling or closed-cabin mode.",
                "timestamp": now.isoformat(),
                "read": False,
            })
        elif aqi > 100:
            notifications.append({
                "id": "aqi-moderate",
                "severity": "medium",
                "title": "Elevated pollution expected",
                "body": f"Modelled AQI ~{aqi:.0f} along route. Sensitive phenotypes should use a filtered mode.",
                "timestamp": now.isoformat(),
                "read": False,
            })

        from datetime import timedelta
        tomorrow = now + timedelta(days=1)
        tomorrow = tomorrow.replace(hour=8, minute=0, second=0, microsecond=0)
        conc_tmr = field.sample(0, tomorrow)
        pm25_tmr = conc_tmr.get("pm2_5", pm25)
        if pm25_tmr > pm25 * 1.25:
            notifications.append({
                "id": "spike-tomorrow",
                "severity": "medium",
                "title": "PM2.5 spike forecast tomorrow",
                "body": f"Tomorrow 08:00 modelled PM2.5 {pm25_tmr:.0f} µg/m³ vs {pm25:.0f} today — plan route timing.",
                "timestamp": now.isoformat(),
                "read": False,
            })
    except Exception:
        pass

    fires = await _fetch_firms_hotspots(center[0], center[1])
    for i, fire in enumerate(fires[:2]):
        notifications.append({
            "id": f"fire-{i}",
            "severity": "high",
            "title": "Fire activity near corridor",
            "body": "NASA FIRMS detected thermal anomaly near your route — smoke may elevate PM2.5.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "read": False,
        })

    if not notifications:
        notifications.append(_all_clear())
    return notifications


def _all_clear() -> dict[str, Any]:
    return {
        "id": "all-clear",
        "severity": "info",
        "title": "All clear on your route",
        "body": "No emergency environmental hazards detected. Modelled air quality and fire activity are within the normal range for this corridor.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "read": False,
    }
