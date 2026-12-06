"""Archived regional fields (CAMS air quality + forecast meteorology) for the study year.

Points: every monitor, a 3x3 grid over each city box, and the 0.25-degree
snapped points used for the lifetime (chronic) seed. Same variables and
endpoints as the service (pneuma.data.openmeteo).

    python scripts/revision/fetch_regional.py 2025-12-01 2026-11-30
Output: data_revision/regional/<name>.npz with hourly UTC arrays.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pneuma.data.openmeteo import AIR_VARIABLES, WEATHER_VARIABLES  # noqa: E402

OUT = ROOT / "data_revision" / "regional"
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX = "https://historical-forecast-api.open-meteo.com/v1/forecast"
BOXES = {"delhi": (28.48, 77.05, 28.72, 77.33), "vellore": (12.802, 78.962, 13.038, 79.298)}


def points() -> dict[str, tuple[float, float]]:
    pts = {}
    for st in json.loads((ROOT / "data_revision" / "monitors" / "stations.json").read_text()):
        pts[f"st{st['id']}"] = (st["lat"], st["lon"])
    for city, (a, b, c, d) in BOXES.items():
        for i in range(3):
            for j in range(3):
                pts[f"{city}_g{i}{j}"] = (a + (c - a) * (i + 0.5) / 3, b + (d - b) * (j + 0.5) / 3)
    for lat, lon in ((28.5, 77.0), (28.5, 77.25), (28.75, 77.0), (28.75, 77.25), (28.5, 77.5), (28.75, 77.5),
                     (13.0, 79.0), (13.0, 79.25), (12.75, 79.0), (12.75, 79.25), (13.25, 79.0), (13.25, 79.25)):
        pts[f"snap_{lat:.2f}_{lon:.2f}"] = (lat, lon)
    return pts


def get(url: str, params: dict) -> dict:
    for attempt in range(6):
        try:
            r = httpx.get(url, params=params, timeout=120.0)
            if r.status_code == 429:
                time.sleep(30 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            print("   retry", exc, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def main(start: str, end: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    for name, (lat, lon) in points().items():
        path = OUT / f"{name}.npz"
        if path.exists():
            continue
        s0 = d0 - timedelta(days=365) if name.startswith("snap_") else d0
        base = {"latitude": f"{lat:.5f}", "longitude": f"{lon:.5f}", "timezone": "GMT",
                "start_date": s0.isoformat(), "end_date": d1.isoformat()}
        air = get(AIR, {**base, "hourly": ",".join(AIR_VARIABLES)})["hourly"]
        arrays = {"time": np.array(air["time"], dtype="datetime64[m]")}
        for k in AIR_VARIABLES:
            arrays[k] = np.array([np.nan if v is None else v for v in air.get(k, [])], float)
        if not name.startswith("snap_"):
            wx = get(WX, {**base, "hourly": ",".join(WEATHER_VARIABLES), "wind_speed_unit": "ms"})["hourly"]
            assert wx["time"] == air["time"], name
            for k in WEATHER_VARIABLES:
                arrays[k] = np.array([np.nan if v is None else v for v in wx.get(k, [])], float)
        np.savez_compressed(path, lat=lat, lon=lon, **arrays)
        print(name, len(arrays["time"]), "h, pm2_5 mean %.1f" % np.nanmean(arrays["pm2_5"]), flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
