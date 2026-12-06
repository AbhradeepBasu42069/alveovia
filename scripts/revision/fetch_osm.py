"""Fetch OSM ways with node ids and geometry for the two study boxes.

Two layers per city, each split into tiles so no Overpass request times out:
  drive : motorway ... unclassified, residential, living_street and links
  foot  : footway, pedestrian, path, steps (added to the drive layer for walking)

Output: data_revision/osm_<city>_<layer>.json.gz  (list of ways)

    python scripts/revision/fetch_osm.py
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data_revision"
MIRRORS = (
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
UA = "ALVEOVIA-research/1.0 (academic)"
BOXES = {
    "delhi": (28.48, 77.05, 28.72, 77.33),
    "vellore": (12.80203377650018, 78.96156711494297, 13.03796622349982, 79.29843288505704),
}
LAYERS = {
    "drive": "^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|"
             "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$",
    "foot": "^(footway|pedestrian|path|steps)$",
}
KEEP_TAGS = ("highway", "name", "lanes", "maxspeed", "oneway", "tunnel", "junction", "foot", "access")


def overpass(q: str) -> dict:
    last = None
    for attempt in range(4):
        for url in MIRRORS:
            try:
                r = httpx.post(url, data={"data": q}, headers={"User-Agent": UA}, timeout=400.0)
                r.raise_for_status()
                return r.json()
            except Exception as exc:  # noqa: BLE001
                last = exc
                print(f"   {url}: {exc}", flush=True)
                time.sleep(10 * (attempt + 1))
    raise RuntimeError(last)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cities = sys.argv[1:] or list(BOXES)
    for city in cities:
        a, b, c, d = BOXES[city]
        for layer, regex in LAYERS.items():
            path = OUT / f"osm_{city}_{layer}.json.gz"
            if path.exists():
                print(f"{path.name} exists", flush=True)
                continue
            ways: dict[int, dict] = {}
            n = 3
            for i in range(n):
                for j in range(n):
                    la0, la1 = a + (c - a) * i / n, a + (c - a) * (i + 1) / n
                    lo0, lo1 = b + (d - b) * j / n, b + (d - b) * (j + 1) / n
                    q = (f'[out:json][timeout:360];way["highway"~"{regex}"]'
                         f'({la0},{lo0},{la1},{lo1});out body geom;')
                    payload = overpass(q)
                    for el in payload.get("elements", []):
                        if el.get("type") != "way" or el["id"] in ways:
                            continue
                        geom = [[g["lat"], g["lon"]] for g in el.get("geometry", [])]
                        if len(geom) < 2:
                            continue
                        ways[el["id"]] = {"id": el["id"], "nodes": el.get("nodes", []), "geometry": geom,
                                          "tags": {k: v for k, v in el.get("tags", {}).items() if k in KEEP_TAGS}}
                    print(f"{city} {layer} tile {i},{j}: total {len(ways)} ways", flush=True)
                    time.sleep(3)
            with gzip.open(path, "wt", encoding="utf-8") as f:
                json.dump(list(ways.values()), f)
            print(f"wrote {path.name}: {len(ways)} ways", flush=True)


if __name__ == "__main__":
    main()
