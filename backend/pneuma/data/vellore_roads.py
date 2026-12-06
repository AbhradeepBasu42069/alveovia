"""
Pre-baked regional road network caches — avoids slow Overpass calls at simulation time.

Every ``backend/data/*_roads.json`` file (built once from Overpass) is a region.
A route is served from the region whose bounding box contains most of its
points; outside every cached region the network is empty and the hyperlocal
layer degrades to the regional CAMS field plus urban floors.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .osm import RoadNetwork, RoadSegment, GREEN_LANDUSE, INDUSTRIAL_LANDUSE, WATER_LANDUSE

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_DATA_PATH = _DATA_DIR / "vellore_roads.json"
_cached: dict[str, RoadNetwork] = {}


def _load_network(path: Path) -> RoadNetwork:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)

    network = RoadNetwork(bbox=tuple(payload.get("bbox", (0, 0, 0, 0))))

    for seg in payload.get("segments", []):
        geom = [(p[0], p[1]) for p in seg.get("geometry", [])]
        if len(geom) < 2:
            continue
        network.segments.append(
            RoadSegment(
                highway=seg.get("highway", "residential"),
                lanes=float(seg.get("lanes", 2)),
                geometry=geom,
                name=seg.get("name", ""),
                maxspeed_kmh=float(seg.get("maxspeed_kmh", 50)),
                tunnel=bool(seg.get("tunnel", False)),
            )
        )

    for poly in payload.get("green_polygons", []):
        network.green_polygons.append([(p[0], p[1]) for p in poly])
    for poly in payload.get("industrial_polygons", []):
        network.industrial_polygons.append([(p[0], p[1]) for p in poly])
    for poly in payload.get("water_polygons", []):
        network.water_polygons.append([(p[0], p[1]) for p in poly])

    network.mean_building_height_m = float(payload.get("mean_building_height_m", 8.0))
    network.building_count = int(payload.get("building_count", 0))
    return network


def load_regional_networks() -> dict[str, RoadNetwork]:
    """Load every cached regional network from disk (once per process)."""
    if _cached:
        return _cached
    for path in sorted(_DATA_DIR.glob("*_roads.json")):
        try:
            _cached[path.stem.removesuffix("_roads")] = _load_network(path)
            logger.info("Loaded %d cached road segments from %s",
                        len(_cached[path.stem.removesuffix("_roads")].segments), path.name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load %s: %s", path.name, exc)
    return _cached


def load_vellore_roads() -> RoadNetwork:
    """Back-compat accessor for the Vellore cache."""
    return load_regional_networks().get("vellore", RoadNetwork())


def _points_inside(network: RoadNetwork, points: list[tuple[float, float]]) -> int:
    min_lat, min_lon, max_lat, max_lon = network.bbox
    return sum(1 for p in points if min_lat <= p[0] <= max_lat and min_lon <= p[1] <= max_lon)


def roads_for_route(points: list[tuple[float, float]], pad_deg: float = 0.015) -> RoadNetwork:
    """Return cached roads clipped to the route bounding box for fast lookups."""
    networks = load_regional_networks()
    if not points or not networks:
        return RoadNetwork()

    region, full = max(networks.items(), key=lambda kv: _points_inside(kv[1], points))
    if _points_inside(full, points) == 0 or not full.segments:
        return RoadNetwork()

    lats = [p[0] for p in points]
    lons = [p[1] for p in points]
    min_lat, max_lat = min(lats) - pad_deg, max(lats) + pad_deg
    min_lon, max_lon = min(lons) - pad_deg, max(lons) + pad_deg

    clipped = RoadNetwork(bbox=(min_lat, min_lon, max_lat, max_lon))
    clipped.mean_building_height_m = full.mean_building_height_m
    clipped.building_count = full.building_count

    for seg in full.segments:
        mid_lat = sum(p[0] for p in seg.geometry) / len(seg.geometry)
        mid_lon = sum(p[1] for p in seg.geometry) / len(seg.geometry)
        if min_lat <= mid_lat <= max_lat and min_lon <= mid_lon <= max_lon:
            clipped.segments.append(seg)

    for poly in full.green_polygons:
        if poly and min_lat <= poly[0][0] <= max_lat:
            clipped.green_polygons.append(poly)
    for poly in full.industrial_polygons:
        if poly and min_lat <= poly[0][0] <= max_lat:
            clipped.industrial_polygons.append(poly)

    logger.info("Clipped %s network to %d segments for route", region, len(clipped.segments))
    return clipped
