"""Live map context: weather + pollution snapshot."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..data.openmeteo import fetch_environment
from ..data.vellore_roads import roads_for_route
from ..fusion.hyperlocal import downscale
from ..service_route import _apply_vellore_floors, _cpcb_aqi

__all__ = ["get_map_context"]


async def get_map_context(lat: float, lon: float) -> dict[str, Any]:
    point = (lat, lon)
    field = await fetch_environment([point], past_days=0, forecast_days=1)
    network = roads_for_route([point])
    now = datetime.now(timezone.utc)
    regional = field.sample(0, now)
    regional = _apply_vellore_floors(regional)
    local = downscale(regional, point, network, now)
    conc = local.concentrations
    pm25 = conc.get("pm2_5", 0)
    pm10 = conc.get("pm10", 0)
    return {
        "lat": lat,
        "lon": lon,
        "timestamp": now.isoformat(),
        "temperature_c": regional.get("temperature_2m"),
        "humidity_pct": regional.get("relative_humidity_2m"),
        "wind_speed_kmh": regional.get("wind_speed_10m"),
        "pm2_5": round(pm25, 1),
        "pm10": round(pm10, 1),
        "cpcb_aqi": round(_cpcb_aqi(pm25, pm10), 0),
        "dust": round(conc.get("dust", 0), 1),
        "no2": round(conc.get("no2", 0), 1),
        "source": "Open-Meteo CAMS + hyperlocal downscaling",
        "disclaimer": "Modelled forecast, not live street monitor.",
    }
