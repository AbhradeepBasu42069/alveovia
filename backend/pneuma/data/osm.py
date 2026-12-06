"""
OpenStreetMap ingestion: the built environment that turns a regional
concentration into a street-level one.

Three services, all free and key-less:

    Nominatim  place name -> coordinates
    OSRM       coordinates -> a routable polyline, per travel mode
    Overpass   bounding box -> road network, buildings, land use

The road network is the important one. A CAMS grid cell is 11 km across; the
concentration gradient across a single street is steeper than the gradient
across that entire cell. Everything hyperlocal about this project comes from
knowing where the roads are, how big they are, and where you are standing
relative to them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

import httpx

from .http import shared_ssl_context
import numpy as np

from ..config import settings
from .cache import get_cache

__all__ = [
    "RoadSegment",
    "RoadNetwork",
    "Route",
    "geocode",
    "fetch_route",
    "fetch_road_network",
    "haversine_m",
    "resample_polyline",
]

TravelMode = Literal["walking", "cycling", "driving"]

OSRM_PROFILE = {"walking": "foot", "cycling": "bike", "driving": "driving"}

# ---------------------------------------------------------------------------
# Road class -> emission weight
# ---------------------------------------------------------------------------
# Relative traffic-emission strength by OSM highway tag. These are not vehicle
# counts; they are dimensionless weights that the dispersion kernel scales into
# a concentration increment, then calibrated against the regional background.
# Ordering follows typical annual average daily traffic by functional class.

ROAD_EMISSION_WEIGHT: dict[str, float] = {
    "motorway": 1.00,
    "motorway_link": 0.70,
    "trunk": 0.85,
    "trunk_link": 0.60,
    "primary": 0.70,
    "primary_link": 0.50,
    "secondary": 0.45,
    "secondary_link": 0.33,
    "tertiary": 0.28,
    "tertiary_link": 0.20,
    "unclassified": 0.12,
    "residential": 0.10,
    "living_street": 0.05,
    "service": 0.04,
    "pedestrian": 0.0,
    "footway": 0.0,
    "cycleway": 0.0,
    "path": 0.0,
    "track": 0.02,
}

#: Land-use classes that scavenge or dilute particulate matter.
GREEN_LANDUSE = {
    "forest", "wood", "grass", "meadow", "park", "recreation_ground",
    "village_green", "nature_reserve", "garden", "scrub", "heath",
}
INDUSTRIAL_LANDUSE = {"industrial", "quarry", "landfill", "brownfield", "construction"}
WATER_LANDUSE = {"water", "reservoir", "basin", "wetland"}


EARTH_RADIUS_M = 6371008.8


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in metres between two (lat, lon) points."""
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def _haversine_vec(a: tuple[float, float], lat: "np.ndarray", lon: "np.ndarray") -> "np.ndarray":
    """Vectorised ``haversine_m`` from one point to arrays of vertices (same formula)."""
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = np.radians(lat), np.radians(lon)
    h = np.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(h)))


def point_to_segment_distance_m(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> tuple[float, float]:
    """
    Distance from point ``p`` to line segment ``a``-``b``, and the bearing of
    that segment. Uses a local equirectangular projection, which is accurate to
    well under a metre at the scales that matter here.
    """
    lat0 = math.radians((a[0] + b[0]) / 2.0)
    kx = math.cos(lat0) * math.pi / 180.0 * EARTH_RADIUS_M
    ky = math.pi / 180.0 * EARTH_RADIUS_M

    ax, ay = a[1] * kx, a[0] * ky
    bx, by = b[1] * kx, b[0] * ky
    px, py = p[1] * kx, p[0] * ky

    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-9:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len2))
    cx, cy = ax + t * dx, ay + t * dy
    distance = math.hypot(px - cx, py - cy)
    bearing = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    return distance, bearing


def resample_polyline(
    points: Sequence[tuple[float, float]], n: int
) -> list[tuple[float, float]]:
    """Resample a polyline to ``n`` equally spaced points along its length."""
    if len(points) <= 1:
        return [tuple(points[0])] * n if points else []
    if n <= 1:
        return [tuple(points[0])]

    cumulative = [0.0]
    for i in range(1, len(points)):
        cumulative.append(cumulative[-1] + haversine_m(points[i - 1], points[i]))
    total = cumulative[-1]
    if total <= 0:
        return [tuple(points[0])] * n

    out: list[tuple[float, float]] = []
    for k in range(n):
        target = total * k / (n - 1)
        j = 0
        while j < len(cumulative) - 2 and cumulative[j + 1] < target:
            j += 1
        span = cumulative[j + 1] - cumulative[j]
        t = 0.0 if span <= 0 else (target - cumulative[j]) / span
        lat = points[j][0] + t * (points[j + 1][0] - points[j][0])
        lon = points[j][1] + t * (points[j + 1][1] - points[j][1])
        out.append((lat, lon))
    return out


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RoadSegment:
    highway: str
    lanes: float
    geometry: list[tuple[float, float]]
    name: str = ""
    maxspeed_kmh: float = 50.0
    tunnel: bool = False

    @property
    def emission_weight(self) -> float:
        base = ROAD_EMISSION_WEIGHT.get(self.highway, 0.05)
        # More lanes carry more traffic, sub-linearly.
        lane_factor = (max(self.lanes, 1.0) / 2.0) ** 0.6
        # Congested urban arterials emit more per vehicle-km than free-flowing
        # motorways because of stop-start driving, but carry fewer vehicles.
        speed_factor = 1.0
        if self.maxspeed_kmh <= 40:
            speed_factor = 1.25
        elif self.maxspeed_kmh >= 90:
            speed_factor = 0.85
        # A tunnel portal concentrates a whole tunnel's emissions at one point.
        tunnel_factor = 1.8 if self.tunnel else 1.0
        return base * lane_factor * speed_factor * tunnel_factor

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(min_lat, min_lon, max_lat, max_lon), cached after first use."""
        cached = self.__dict__.get("_bounds")
        if cached is None:
            lats = [g[0] for g in self.geometry]
            lons = [g[1] for g in self.geometry]
            cached = (min(lats), min(lons), max(lats), max(lons))
            self.__dict__["_bounds"] = cached
        return cached


@dataclass
class RoadNetwork:
    """Roads, green cover and industry near a point or route."""

    segments: list[RoadSegment] = field(default_factory=list)
    green_polygons: list[list[tuple[float, float]]] = field(default_factory=list)
    industrial_polygons: list[list[tuple[float, float]]] = field(default_factory=list)
    water_polygons: list[list[tuple[float, float]]] = field(default_factory=list)
    #: Mean building height in the area, metres. Drives street-canyon trapping.
    mean_building_height_m: float = 12.0
    building_count: int = 0
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def nearest_roads(
        self, point: tuple[float, float], max_distance_m: float = 600.0, limit: int | None = 24
    ) -> list[tuple[RoadSegment, float, float]]:
        """
        Roads within ``max_distance_m``, as (segment, distance_m, bearing_deg).
        """
        hits: list[tuple[RoadSegment, float, float]] = []
        # Bounding-box rejection: skips segments that cannot lie within range.
        lat_pad = 1.05 * max_distance_m / 111_320.0
        lon_pad = lat_pad / max(0.15, math.cos(math.radians(point[0])))
        for seg in self._candidates(point, lat_pad, lon_pad):
            b = seg.bounds
            if (point[0] < b[0] - lat_pad or point[0] > b[2] + lat_pad
                    or point[1] < b[1] - lon_pad or point[1] > b[3] + lon_pad):
                continue
            if seg.emission_weight <= 0:
                continue
            best_d, best_b = math.inf, 0.0
            for i in range(len(seg.geometry) - 1):
                d, b = point_to_segment_distance_m(
                    point, seg.geometry[i], seg.geometry[i + 1]
                )
                if d < best_d:
                    best_d, best_b = d, b
            if best_d <= max_distance_m:
                hits.append((seg, best_d, best_b))
        hits.sort(key=lambda h: h[1])
        return hits[:limit] if limit else hits

    #: Grid cell size of the segment index, degrees (~550 m).
    _GRID_DEG = 0.005

    def _candidates(self, point, lat_pad: float, lon_pad: float) -> list[RoadSegment]:
        """Segments whose bounds may lie within the padded box around ``point``.

        A uniform grid over segment bounding boxes replaces the linear scan so
        that dense networks (residential streets included) stay interactive.
        Candidates are returned in their original order, so the result of
        :meth:`nearest_roads`, including tie-breaking, is identical to a scan
        of every segment.
        """
        index = self.__dict__.get("_grid")
        if index is None or self.__dict__.get("_grid_n") != len(self.segments):
            index = {}
            g = self._GRID_DEG
            for i, seg in enumerate(self.segments):
                b = seg.bounds
                for gy in range(int(math.floor(b[0] / g)), int(math.floor(b[2] / g)) + 1):
                    for gx in range(int(math.floor(b[1] / g)), int(math.floor(b[3] / g)) + 1):
                        index.setdefault((gy, gx), []).append(i)
            self.__dict__["_grid"] = index
            self.__dict__["_grid_n"] = len(self.segments)
        g = self._GRID_DEG
        found: set[int] = set()
        for gy in range(int(math.floor((point[0] - lat_pad) / g)), int(math.floor((point[0] + lat_pad) / g)) + 1):
            for gx in range(int(math.floor((point[1] - lon_pad) / g)), int(math.floor((point[1] + lon_pad) / g)) + 1):
                found.update(index.get((gy, gx), ()))
        return [self.segments[i] for i in sorted(found)]

    def _vertex_array(self, attr: str):
        """Cached (lat, lon) vertex arrays of a polygon layer (vectorised distance tests)."""
        key = "_va_" + attr
        polys = getattr(self, attr)
        n = sum(len(p) for p in polys)
        cached = self.__dict__.get(key)
        if cached is None or cached[0] != n:
            pts = np.array([v for poly in polys for v in poly], dtype=float).reshape(-1, 2)
            cached = (n, pts[:, 0].copy(), pts[:, 1].copy())
            self.__dict__[key] = cached
        return cached[1], cached[2]

    def green_fraction(self, point: tuple[float, float], radius_m: float = 300.0) -> float:
        """
        Crude but effective proxy for vegetation cover in a buffer: the share
        of green polygon vertices that fall inside the buffer, normalised.
        Vegetated surroundings both dilute traffic emissions and scavenge
        coarse particles by dry deposition.
        """
        if not self.green_polygons:
            return 0.0
        lat, lon = self._vertex_array("green_polygons")
        if lat.size == 0:
            return 0.0
        inside = int((_haversine_vec(point, lat, lon) <= radius_m).sum())
        # Normalise against a saturation count so dense park mapping does not
        # produce absurd values.
        return min(1.0, inside / 40.0)

    def industrial_proximity(self, point: tuple[float, float]) -> float:
        """0-1 score for closeness to mapped industrial land."""
        if not self.industrial_polygons:
            return 0.0
        lat, lon = self._vertex_array("industrial_polygons")
        best = float(_haversine_vec(point, lat, lon).min()) if lat.size else math.inf
        if not math.isfinite(best):
            return 0.0
        return float(math.exp(-best / 900.0))


@dataclass
class Route:
    mode: TravelMode
    geometry: list[tuple[float, float]]
    distance_m: float
    duration_s: float
    name: str = ""

    def sampled(self, n: int) -> list[tuple[float, float]]:
        return resample_polyline(self.geometry, n)


# ---------------------------------------------------------------------------
# Service calls
# ---------------------------------------------------------------------------

async def _get(url: str, params: dict, ttl: float, timeout: float | None = None):
    cache = get_cache()
    key = cache.make_key("http", url=url, **params)
    cached = cache.get(key)
    if cached is not None:
        return cached
    async with httpx.AsyncClient(verify=shared_ssl_context(),
        timeout=timeout or settings.http_timeout_seconds,
        headers={"User-Agent": settings.user_agent},
        follow_redirects=True,
    ) as client:
        response = await client.get(url, params=params)
        response.raise_for_status()
        payload = response.json()
    cache.set(key, payload, ttl)
    return payload


async def geocode(
    query: str,
    limit: int = 5,
    *,
    viewbox: tuple[float, float, float, float] | None = None,
    bounded: bool = False,
) -> list[dict]:
    """Nominatim forward geocoding.

    ``viewbox`` is ``(min_lon, min_lat, max_lon, max_lat)`` to optionally bias
    results toward a region. When ``bounded`` is True, Nominatim restricts
    results to that box.
    """
    params: dict[str, str] = {
        "q": query,
        "format": "jsonv2",
        "limit": str(limit),
        "addressdetails": "1",
    }
    if viewbox is not None:
        params["viewbox"] = ",".join(f"{v:.5f}" for v in viewbox)
        params["bounded"] = "1" if bounded else "0"
    payload = await _get(
        f"{settings.nominatim_url}/search",
        params,
        settings.ttl_geocode,
    )
    return [
        {
            "label": item.get("display_name", ""),
            "latitude": float(item["lat"]),
            "longitude": float(item["lon"]),
            "type": item.get("type", ""),
        }
        for item in payload
    ]


async def fetch_route(
    origin: tuple[float, float],
    destination: tuple[float, float],
    mode: TravelMode = "driving",
    alternatives: bool = True,
) -> list[Route]:
    """
    Route between two points via the public OSRM demo server.

    Alternatives are requested because the optimiser needs a *choice set*: the
    whole point of route recommendations is to compare the fast arterial route
    against the slower residential one on dose rather than on time.
    """
    profile = OSRM_PROFILE.get(mode, "driving")
    coords = f"{origin[1]:.6f},{origin[0]:.6f};{destination[1]:.6f},{destination[0]:.6f}"
    url = f"{settings.osrm_url}/route/v1/{profile}/{coords}"
    if mode == "walking":
        # The public OSRM demo serves only the car profile. Walking is routed
        # on the FOSSGIS foot profile, which uses footways, pedestrian streets
        # and paths and ignores one-way restrictions.
        url = f"{settings.osrm_foot_url}/route/v1/foot/{coords}"
    payload = await _get(
        url,
        {
            "overview": "full",
            "geometries": "geojson",
            "alternatives": "true" if alternatives else "false",
            "steps": "false",
        },
        settings.ttl_route,
    )
    routes: list[Route] = []
    for i, r in enumerate(payload.get("routes", [])):
        geometry = [(c[1], c[0]) for c in r["geometry"]["coordinates"]]
        routes.append(
            Route(
                mode=mode,
                geometry=geometry,
                distance_m=float(r.get("distance", 0.0)),
                duration_s=float(r.get("duration", 0.0)),
                name="Fastest" if i == 0 else f"Alternative {i}",
            )
        )
    return routes


def _bbox_for(points: Sequence[tuple[float, float]], pad_m: float = 800.0) -> tuple[float, float, float, float]:
    lats = [p[0] for p in points]
    lons = [p[1] for p in points]
    lat_pad = pad_m / 111_320.0
    lon_pad = pad_m / (111_320.0 * max(0.15, math.cos(math.radians(sum(lats) / len(lats)))))
    return (
        min(lats) - lat_pad,
        min(lons) - lon_pad,
        max(lats) + lat_pad,
        max(lons) + lon_pad,
    )


OVERPASS_QUERY = """
[out:json][timeout:60];
(
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$"]({bbox});
  way["landuse"~"^(forest|grass|meadow|recreation_ground|village_green|industrial|quarry|landfill|brownfield|construction|reservoir|basin)$"]({bbox});
  way["leisure"~"^(park|garden|nature_reserve)$"]({bbox});
  way["natural"~"^(wood|scrub|heath|water|wetland)$"]({bbox});
  way["building"]["building:levels"]({bbox});
);
out geom;
"""


async def fetch_road_network(
    points: Sequence[tuple[float, float]], pad_m: float = 800.0
) -> RoadNetwork:
    """
    Pull the road network, land use and building heights around a set of points.

    Kept to a single Overpass call per bounding box and cached for a month:
    the built environment does not change on the timescale of a demo.
    """
    if not points:
        return RoadNetwork()
    bbox = _bbox_for(points, pad_m)
    bbox_str = f"{bbox[0]:.5f},{bbox[1]:.5f},{bbox[2]:.5f},{bbox[3]:.5f}"
    query = OVERPASS_QUERY.replace("{bbox}", bbox_str)

    cache = get_cache()
    key = cache.make_key("overpass", bbox=bbox_str)
    payload = cache.get(key)
    if payload is None:
        try:
            async with httpx.AsyncClient(verify=shared_ssl_context(),
                timeout=90.0, headers={"User-Agent": settings.user_agent}
            ) as client:
                response = await client.post(settings.overpass_url, data={"data": query})
                response.raise_for_status()
                payload = response.json()
            cache.set(key, payload, settings.ttl_osm)
        except Exception:
            # Overpass is a shared community resource and does go down. The
            # rest of the system degrades to the regional field rather than
            # failing, so a network hiccup never takes the twin offline.
            return RoadNetwork(bbox=bbox)

    network = RoadNetwork(bbox=bbox)
    heights: list[float] = []

    for element in payload.get("elements", []):
        if element.get("type") != "way":
            continue
        tags = element.get("tags", {})
        geom = [(g["lat"], g["lon"]) for g in element.get("geometry", [])]
        if len(geom) < 2:
            continue

        if "highway" in tags:
            try:
                lanes = float(str(tags.get("lanes", "2")).split(";")[0])
            except ValueError:
                lanes = 2.0
            try:
                raw_speed = str(tags.get("maxspeed", "50")).split()[0]
                maxspeed = float(raw_speed)
                if "mph" in str(tags.get("maxspeed", "")):
                    maxspeed *= 1.609
            except ValueError:
                maxspeed = 50.0
            network.segments.append(
                RoadSegment(
                    highway=tags["highway"],
                    lanes=lanes,
                    geometry=geom,
                    name=tags.get("name", ""),
                    maxspeed_kmh=maxspeed,
                    tunnel=tags.get("tunnel") in ("yes", "building_passage"),
                )
            )
            continue

        if "building" in tags:
            levels = tags.get("building:levels")
            if levels:
                try:
                    heights.append(float(str(levels).split(";")[0]) * 3.2)
                    network.building_count += 1
                except ValueError:
                    pass
            continue

        landuse = tags.get("landuse") or tags.get("leisure") or tags.get("natural")
        if landuse in GREEN_LANDUSE:
            network.green_polygons.append(geom)
        elif landuse in INDUSTRIAL_LANDUSE:
            network.industrial_polygons.append(geom)
        elif landuse in WATER_LANDUSE:
            network.water_polygons.append(geom)

    if heights:
        network.mean_building_height_m = float(sum(heights) / len(heights))
    return network
