"""One-time script to build backend/data/vellore_roads.json from Overpass."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pneuma.data.osm import fetch_road_network
from pneuma.vellore import VELLORE_BOUNDS

OUT = Path(__file__).resolve().parents[1] / "data" / "vellore_roads.json"


async def main() -> None:
    center_lat = (VELLORE_BOUNDS["min_lat"] + VELLORE_BOUNDS["max_lat"]) / 2
    center_lon = (VELLORE_BOUNDS["min_lon"] + VELLORE_BOUNDS["max_lon"]) / 2
    grid = []
    for lat in [VELLORE_BOUNDS["min_lat"], center_lat, VELLORE_BOUNDS["max_lat"]]:
        for lon in [VELLORE_BOUNDS["min_lon"], center_lon, VELLORE_BOUNDS["max_lon"]]:
            grid.append((lat, lon))

    print("Fetching Vellore road network from Overpass (may take 30-60s)...")
    network = await fetch_road_network(grid, pad_m=2000.0)

    payload = {
        "bbox": list(network.bbox) if network.bbox else [
            VELLORE_BOUNDS["min_lat"], VELLORE_BOUNDS["min_lon"],
            VELLORE_BOUNDS["max_lat"], VELLORE_BOUNDS["max_lon"],
        ],
        "mean_building_height_m": network.mean_building_height_m,
        "building_count": network.building_count,
        "segments": [
            {
                "highway": s.highway,
                "lanes": s.lanes,
                "name": s.name,
                "maxspeed_kmh": s.maxspeed_kmh,
                "tunnel": s.tunnel,
                "geometry": [[lat, lon] for lat, lon in s.geometry],
            }
            for s in network.segments
        ],
        "green_polygons": [[[lat, lon] for lat, lon in p] for p in network.green_polygons],
        "industrial_polygons": [[[lat, lon] for lat, lon in p] for p in network.industrial_polygons],
        "water_polygons": [[[lat, lon] for lat, lon in p] for p in network.water_polygons],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Saved {len(network.segments)} segments to {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
