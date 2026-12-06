"""
Open-Meteo ingestion: the regional environmental field.

Open-Meteo re-serves the Copernicus CAMS global/European air-quality
reanalysis and forecast, plus ECMWF/GFS meteorology, with no API key and no
rate-limit registration. Two properties make it the right backbone here:

    * it accepts comma-separated coordinate lists, so an entire commute
      polyline can be resolved in a single request rather than one per point;
    * it exposes ``boundary_layer_height``, without which you cannot reason
      about why a city's concentrations collapse at 15:00 and triple at 06:00.

What this module deliberately does *not* do is pretend that an 11 km CAMS cell
is a hyperlocal measurement. It returns the regional background; the
downscaling to street level happens in :mod:`pneuma.fusion.hyperlocal`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Sequence

import httpx

from .http import shared_ssl_context
import numpy as np

from ..config import settings
from .cache import get_cache

__all__ = [
    "AirQualitySeries",
    "WeatherSeries",
    "EnvironmentField",
    "fetch_air_quality",
    "fetch_weather",
    "fetch_environment",
    "fetch_archive",
    "fetch_long_term_pm25",
]

AIR_VARIABLES: tuple[str, ...] = (
    "pm10",
    "pm2_5",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "dust",
    "aerosol_optical_depth",
    "uv_index",
)

WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "boundary_layer_height",
    "shortwave_radiation",
)

#: Open-Meteo variable name -> ALVEOVIA pollutant key.
POLLUTANT_ALIASES: dict[str, str] = {
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
    "carbon_monoxide": "co",
    "sulphur_dioxide": "so2",
}


@dataclass
class AirQualitySeries:
    latitude: float
    longitude: float
    times: list[datetime]
    values: dict[str, np.ndarray] = field(default_factory=dict)

    def at(self, when: datetime) -> dict[str, float]:
        idx = _nearest_index(self.times, when)
        return {k: float(v[idx]) for k, v in self.values.items() if np.isfinite(v[idx])}


@dataclass
class WeatherSeries:
    latitude: float
    longitude: float
    times: list[datetime]
    values: dict[str, np.ndarray] = field(default_factory=dict)

    def at(self, when: datetime) -> dict[str, float]:
        idx = _nearest_index(self.times, when)
        return {k: float(v[idx]) for k, v in self.values.items() if np.isfinite(v[idx])}


@dataclass
class EnvironmentField:
    """Paired air-quality and meteorology for one or more locations."""

    air: list[AirQualitySeries]
    weather: list[WeatherSeries]

    def sample(self, index: int, when: datetime) -> dict[str, float]:
        """Merged pollutant + meteorology snapshot at one location and time."""
        out: dict[str, float] = {}
        if index < len(self.air):
            for om_key, value in self.air[index].at(when).items():
                out[POLLUTANT_ALIASES.get(om_key, om_key)] = value
        if index < len(self.weather):
            out.update(self.weather[index].at(when))
        return out

    @property
    def times(self) -> list[datetime]:
        return self.air[0].times if self.air else []


def _nearest_index(times: Sequence[datetime], when: datetime) -> int:
    if not times:
        raise ValueError("empty time axis")
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    target = when.timestamp()
    stamps = [t.timestamp() for t in times]
    lo, hi = 0, len(stamps) - 1
    if target <= stamps[0]:
        return 0
    if target >= stamps[-1]:
        return hi
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if stamps[mid] <= target:
            lo = mid
        else:
            hi = mid
    return lo if abs(stamps[lo] - target) <= abs(stamps[hi] - target) else hi


def _parse_times(raw: Iterable[str]) -> list[datetime]:
    return [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in raw]


def _coerce_list(payload) -> list[dict]:
    """Open-Meteo returns a dict for one location and a list for many."""
    return payload if isinstance(payload, list) else [payload]


async def _get_json(client: httpx.AsyncClient, url: str, params: dict, ttl: float):
    cache = get_cache()
    key = cache.make_key(url.rsplit("/", 1)[-1], url=url, **params)
    cached = cache.get(key)
    if cached is not None:
        return cached
    response = await client.get(url, params=params)
    response.raise_for_status()
    payload = response.json()
    cache.set(key, payload, ttl)
    return payload


def _format_coords(points: Sequence[tuple[float, float]]) -> tuple[str, str]:
    lats = ",".join(f"{p[0]:.5f}" for p in points)
    lons = ",".join(f"{p[1]:.5f}" for p in points)
    return lats, lons


async def fetch_air_quality(
    points: Sequence[tuple[float, float]],
    past_days: int = 2,
    forecast_days: int = 5,
    variables: Sequence[str] = AIR_VARIABLES,
    start: date | None = None,
    end: date | None = None,
) -> list[AirQualitySeries]:
    """Hourly air quality for a batch of coordinates (archived if dates given)."""
    lats, lons = _format_coords(points)
    params = {
        "latitude": lats,
        "longitude": lons,
        "hourly": ",".join(variables),
        "timezone": "GMT",
    }
    if start is not None:
        params.update(start_date=start.isoformat(), end_date=(end or start).isoformat())
    else:
        params.update(past_days=str(min(past_days, 92)), forecast_days=str(min(forecast_days, 7)))
    async with httpx.AsyncClient(verify=shared_ssl_context(),
        timeout=settings.http_timeout_seconds,
        headers={"User-Agent": settings.user_agent},
    ) as client:
        payload = await _get_json(client, settings.open_meteo_air_url, params,
                                  settings.ttl_archive if start else settings.ttl_air_quality)

    out: list[AirQualitySeries] = []
    for i, block in enumerate(_coerce_list(payload)):
        hourly = block.get("hourly", {})
        times = _parse_times(hourly.get("time", []))
        values = {
            v: np.asarray(hourly.get(v, []), dtype=np.float64)
            for v in variables
            if v in hourly
        }
        out.append(
            AirQualitySeries(
                latitude=float(block.get("latitude", points[i][0])),
                longitude=float(block.get("longitude", points[i][1])),
                times=times,
                values=values,
            )
        )
    return out


async def fetch_weather(
    points: Sequence[tuple[float, float]],
    past_days: int = 2,
    forecast_days: int = 5,
    variables: Sequence[str] = WEATHER_VARIABLES,
    start: date | None = None,
    end: date | None = None,
) -> list[WeatherSeries]:
    """Hourly meteorology for a batch of coordinates (archived if dates given).

    Past dates use the historical-forecast archive, which stores the same
    forecast model output (including boundary-layer height) that the live
    service reads.
    """
    lats, lons = _format_coords(points)
    params = {
        "latitude": lats,
        "longitude": lons,
        "hourly": ",".join(variables),
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    url = settings.open_meteo_weather_url
    if start is not None:
        params.update(start_date=start.isoformat(), end_date=(end or start).isoformat())
        url = settings.open_meteo_historical_forecast_url
    else:
        params.update(past_days=str(min(past_days, 92)), forecast_days=str(min(forecast_days, 16)))
    async with httpx.AsyncClient(verify=shared_ssl_context(),
        timeout=settings.http_timeout_seconds,
        headers={"User-Agent": settings.user_agent},
    ) as client:
        payload = await _get_json(client, url, params, settings.ttl_archive if start else settings.ttl_weather)

    out: list[WeatherSeries] = []
    for i, block in enumerate(_coerce_list(payload)):
        hourly = block.get("hourly", {})
        times = _parse_times(hourly.get("time", []))
        values = {
            v: np.asarray(hourly.get(v, []), dtype=np.float64)
            for v in variables
            if v in hourly
        }
        out.append(
            WeatherSeries(
                latitude=float(block.get("latitude", points[i][0])),
                longitude=float(block.get("longitude", points[i][1])),
                times=times,
                values=values,
            )
        )
    return out


async def fetch_environment(
    points: Sequence[tuple[float, float]],
    past_days: int = 2,
    forecast_days: int = 5,
    start: date | None = None,
    end: date | None = None,
) -> EnvironmentField:
    """Fetch air quality and meteorology concurrently."""
    air, weather = await asyncio.gather(
        fetch_air_quality(points, past_days, forecast_days, start=start, end=end),
        fetch_weather(points, past_days, forecast_days, start=start, end=end),
    )
    return EnvironmentField(air=air, weather=weather)


#: Urban PM2.5 floor applied to hourly values, identical to the runtime floor.
LONG_TERM_PM25_FLOOR: float = 35.0
#: Fallback lifetime mean when the history request fails (generic urban prior).
LONG_TERM_PM25_FALLBACK: float = 42.0


async def fetch_long_term_pm25(latitude: float, longitude: float, days: int = 365,
                               end_date: date | None = None) -> dict:
    """
    Mean PM2.5 over the preceding year at a location, as a lifetime-exposure proxy.

    The coordinate is snapped to a 0.25-degree grid (the CAMS global field is
    ~0.4 degrees) so that nearby routes share one cached request. Hourly values
    receive the same 35 ug/m3 urban floor that the exposure walk applies, so the
    chronic seed and the commute see a consistent field.
    """
    lat = round(latitude * 4.0) / 4.0
    lon = round(longitude * 4.0) / 4.0
    end = end_date or (datetime.now(timezone.utc) - timedelta(days=1)).date()
    start = end - timedelta(days=days - 1)
    params = {
        "latitude": f"{lat:.2f}",
        "longitude": f"{lon:.2f}",
        "hourly": "pm2_5",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "GMT",
    }
    try:
        async with httpx.AsyncClient(verify=shared_ssl_context(), timeout=60.0, headers={"User-Agent": settings.user_agent}) as client:
            payload = await _get_json(client, settings.open_meteo_air_url, params, settings.ttl_archive)
        values = np.asarray(
            [v for v in _coerce_list(payload)[0].get("hourly", {}).get("pm2_5", []) if v is not None],
            dtype=np.float64,
        )
        if values.size < 24 * 30:
            raise ValueError(f"only {values.size} hourly values")
        from ..model_options import OPTIONS, correct_regional

        if OPTIONS.urban_floor:
            # Submitted model: same hourly floor as the exposure walk.
            lifetime = float(np.maximum(values, LONG_TERM_PM25_FLOOR).mean())
            how = "past-year mean of floored hourly PM2.5"
        else:
            corrected = np.array([correct_regional({"pm2_5": float(v)}, (lat, lon))["pm2_5"] for v in values])
            lifetime = float(corrected.mean())
            how = ("past-year mean of bias-corrected hourly PM2.5" if OPTIONS.bias_correction
                   else "past-year mean of hourly PM2.5")
        return {
            "lifetime_pm25": lifetime,
            "raw_mean_pm25": float(values.mean()),
            "hours": int(values.size),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "grid": [lat, lon],
            "source": f"CAMS (Open-Meteo), {how}",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "lifetime_pm25": LONG_TERM_PM25_FALLBACK,
            "raw_mean_pm25": None,
            "hours": 0,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "grid": [lat, lon],
            "source": f"generic urban prior (history unavailable: {exc})",
        }


async def fetch_archive(
    latitude: float,
    longitude: float,
    start: date,
    end: date,
) -> tuple[AirQualitySeries, WeatherSeries]:
    """
    Multi-year hourly history for one location.

    Used to build the training corpus for the forecasting and fingerprinting
    models without relying on any dataset that needs credentials.
    """
    air_params = {
        "latitude": f"{latitude:.4f}",
        "longitude": f"{longitude:.4f}",
        "hourly": ",".join(AIR_VARIABLES),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "GMT",
    }
    weather_params = {
        "latitude": f"{latitude:.4f}",
        "longitude": f"{longitude:.4f}",
        "hourly": ",".join(
            v for v in WEATHER_VARIABLES if v != "boundary_layer_height"
        )
        + ",boundary_layer_height",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }

    async with httpx.AsyncClient(verify=shared_ssl_context(),
        timeout=120.0, headers={"User-Agent": settings.user_agent}
    ) as client:
        air_payload, weather_payload = await asyncio.gather(
            _get_json(
                client, settings.open_meteo_air_url, air_params, settings.ttl_archive
            ),
            _get_json(
                client,
                settings.open_meteo_archive_url,
                weather_params,
                settings.ttl_archive,
            ),
        )

    air_block = _coerce_list(air_payload)[0]
    weather_block = _coerce_list(weather_payload)[0]
    air_hourly = air_block.get("hourly", {})
    weather_hourly = weather_block.get("hourly", {})

    air = AirQualitySeries(
        latitude=latitude,
        longitude=longitude,
        times=_parse_times(air_hourly.get("time", [])),
        values={
            v: np.asarray(air_hourly.get(v, []), dtype=np.float64)
            for v in AIR_VARIABLES
            if v in air_hourly
        },
    )
    weather = WeatherSeries(
        latitude=latitude,
        longitude=longitude,
        times=_parse_times(weather_hourly.get("time", [])),
        values={
            k: np.asarray(v, dtype=np.float64)
            for k, v in weather_hourly.items()
            if k != "time"
        },
    )
    return air, weather
