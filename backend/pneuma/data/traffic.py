"""TomTom traffic flow proxy."""

from __future__ import annotations

from typing import Any

import httpx

from .http import shared_ssl_context

from ..config import settings

__all__ = ["fetch_traffic_flow"]


async def fetch_traffic_flow(
    min_lat: float, min_lon: float, max_lat: float, max_lon: float,
) -> dict[str, Any]:
    key = getattr(settings, "tomtom_api_key", "") or ""
    if not key:
        return {"available": False, "segments": [], "message": "TOMTOM_API_KEY not configured"}
    bbox = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    url = f"https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
    params = {"key": key, "bbox": bbox}
    try:
        async with httpx.AsyncClient(verify=shared_ssl_context(), timeout=20.0) as client:
            r = await client.get(url, params=params)
            r.raise_for_status()
            data = r.json()
            segments = []
            for item in data.get("flowSegmentData", []) if isinstance(data.get("flowSegmentData"), list) else [data.get("flowSegmentData", {})]:
                if not item:
                    continue
                coords = item.get("coordinates", {}).get("coordinate", [])
                segments.append({
                    "current_speed": item.get("currentSpeed"),
                    "free_flow_speed": item.get("freeFlowSpeed"),
                    "confidence": item.get("confidence"),
                    "coordinates": [[c["latitude"], c["longitude"]] for c in coords if "latitude" in c],
                })
            return {"available": True, "segments": segments[:50]}
    except Exception as exc:
        return {"available": False, "segments": [], "message": str(exc)}
