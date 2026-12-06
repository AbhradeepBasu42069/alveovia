"""One-time script to build backend/data/<region>_roads.json from Overpass.

Usage:
    python -m scripts.build_region_roads delhi 28.48 77.05 28.72 77.33

Dense megacity boxes carry tens of thousands of residential ways, which makes
per-step nearest-road queries too slow for an interactive request. The regional
cache therefore keeps tertiary-and-above roads, links and unclassified roads
(residential emission weight is only 0.10), green/industrial land use, and
building levels for the mean street-canyon height.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pneuma.data.osm import GREEN_LANDUSE, INDUSTRIAL_LANDUSE, WATER_LANDUSE  # noqa: E402

MIRRORS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)
USER_AGENT = "ALVEOVIA-DigitalLungTwin/1.0 (academic research project)"

QUERIES = {
    "roads": 'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|'
             'motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$"]({bbox});out geom;',
    "landuse": 'way["landuse"~"^(forest|grass|meadow|recreation_ground|village_green|industrial|'
               'quarry|landfill|brownfield|construction|reservoir|basin)$"]({bbox});out geom;',
    "leisure": 'way["leisure"~"^(park|garden|nature_reserve)$"]({bbox});out geom;',
    "natural": 'way["natural"~"^(wood|scrub|heath|water|wetland)$"]({bbox});out geom;',
    "buildings": 'way["building"]["building:levels"]({bbox});out tags;',
}


def overpass(query: str) -> dict:
    last: Exception | None = None
    for attempt in range(3):
        for url in MIRRORS:
            try:
                r = httpx.post(url, data={"data": f"[out:json][timeout:180];{query}"},
                               headers={"User-Agent": USER_AGENT}, timeout=240.0)
                r.raise_for_status()
                return r.json()
            except Exception as exc:  # noqa: BLE001
                last = exc
                print(f"  {url} failed ({exc}); trying next", flush=True)
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"all Overpass mirrors failed: {last}")


def main(region: str, min_lat: float, min_lon: float, max_lat: float, max_lon: float) -> None:
    bbox = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    segments, green, industrial, water, heights = [], [], [], [], []

    for name, template in QUERIES.items():
        print(f"Fetching {name} ...", flush=True)
        payload = overpass(template.replace("{bbox}", bbox))
        for el in payload.get("elements", []):
            tags = el.get("tags", {})
            if name == "buildings":
                try:
                    heights.append(float(str(tags["building:levels"]).split(";")[0]) * 3.2)
                except (KeyError, ValueError):
                    pass
                continue
            geom = [[g["lat"], g["lon"]] for g in el.get("geometry", [])]
            if len(geom) < 2:
                continue
            if name == "roads":
                try:
                    lanes = float(str(tags.get("lanes", "2")).split(";")[0])
                except ValueError:
                    lanes = 2.0
                try:
                    maxspeed = float(str(tags.get("maxspeed", "50")).split()[0])
                except ValueError:
                    maxspeed = 50.0
                segments.append({
                    "highway": tags["highway"], "lanes": lanes, "name": tags.get("name", ""),
                    "maxspeed_kmh": maxspeed,
                    "tunnel": tags.get("tunnel") in ("yes", "building_passage"),
                    "geometry": geom,
                })
                continue
            landuse = tags.get("landuse") or tags.get("leisure") or tags.get("natural")
            if landuse in GREEN_LANDUSE:
                green.append(geom)
            elif landuse in INDUSTRIAL_LANDUSE:
                industrial.append(geom)
            elif landuse in WATER_LANDUSE:
                water.append(geom)
        time.sleep(3)

    out = Path(__file__).resolve().parents[1] / "data" / f"{region}_roads.json"
    payload = {
        "bbox": [min_lat, min_lon, max_lat, max_lon],
        "mean_building_height_m": (sum(heights) / len(heights)) if heights else 12.0,
        "building_count": len(heights),
        "road_classes": "tertiary and above, links, unclassified (residential excluded)",
        "segments": segments,
        "green_polygons": green,
        "industrial_polygons": industrial,
        "water_polygons": water,
    }
    out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {len(segments)} segments, {len(green)} green, {len(industrial)} industrial, "
          f"{len(heights)} buildings (mean height {payload['mean_building_height_m']:.1f} m) to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], *map(float, sys.argv[2:]))
