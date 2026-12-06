"""
Vectorised re-implementation of the service's exposure path for batch studies.

The service evaluates one point at a time (``fusion.hyperlocal.downscale`` ->
``concentrations.enrich_concentrations`` -> ``ExposureWalker._build_step``).
The revision experiments need millions of point-hours (hundreds of OD pairs,
whole road graphs, many departure hours, Monte Carlo and Morris samples), so
this module precomputes each receptor's road neighbourhood once and then
evaluates any hour with array operations. ``validate()`` checks it against the
scalar service code; agreement is at round-off level.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from pneuma.concentrations import ROAD_DUST_MULTIPLIER  # noqa: E402
from pneuma.data.osm import RoadNetwork  # noqa: E402
from pneuma.fusion.hyperlocal import (  # noqa: E402
    BACKGROUND_TRAFFIC_SHARE, MIN_EFFECTIVE_WIND, O3_TITRATION_COEFFICIENT,
    REFERENCE_EMISSION_UG_M_S, UPWIND_BACKMIX_FRACTION,
)
from pneuma.fusion.physics_ml_engine import get_physics_ml_engine  # noqa: E402
from pneuma.model_options import OPTIONS, TRAFFIC_PROFILE  # noqa: E402
from pneuma.physiology.constants import ACTIVITIES, MICRO_ENVIRONMENTS  # noqa: E402

POLS = ("pm2_5", "pm10", "no2", "co", "so2")
IND_K = {"pm2_5": 9.0, "pm10": 16.0, "no2": 7.0, "so2": 14.0, "co": 60.0}
VEG_E = {"pm2_5": 0.06, "pm10": 0.14, "no2": 0.04, "co": 0.0, "so2": 0.03}
MET_KEYS = ("wind_speed_10m", "wind_direction_10m", "boundary_layer_height", "shortwave_radiation",
            "cloud_cover", "precipitation", "relative_humidity_2m")
REG_KEYS = ("pm2_5", "pm10", "no2", "o3", "co", "so2") + MET_KEYS
DEFAULTS = {"wind_speed_10m": 2.5, "wind_direction_10m": 270.0, "boundary_layer_height": 700.0,
            "shortwave_radiation": 0.0, "cloud_cover": 50.0, "precipitation": 0.0, "relative_humidity_2m": 55.0}


@dataclass
class Receptors:
    lat: np.ndarray
    lon: np.ndarray
    # receptor-road pairs
    p_rec: np.ndarray
    p_w: np.ndarray
    p_x: np.ndarray        # max(distance, 4)
    p_bearing: np.ndarray  # road sub-segment bearing (deg)
    p_rbear: np.ndarray    # bearing from nearest road vertex to receptor (deg), nan = coincident
    # per receptor
    near_d: np.ndarray     # nearest road distance (inf if none)
    green: np.ndarray
    industrial: np.ndarray
    dust_mult: np.ndarray  # road-dust multiplier (1 if no road within 80 m)
    dust_prox: np.ndarray
    spatial: np.ndarray    # spatial ML correction factor on PM (1 outside its box)
    mean_height: float

    @property
    def n(self) -> int:
        return self.lat.size

    def repeat(self, n: int) -> "Receptors":
        """The same single receptor repeated n times (e.g. one monitor over many hours)."""
        assert self.lat.size == 1
        m = self.p_rec.size
        rep = lambda a: np.repeat(a, n)  # noqa: E731
        return Receptors(rep(self.lat), rep(self.lon), np.repeat(np.arange(n), m), np.tile(self.p_w, n),
                         np.tile(self.p_x, n), np.tile(self.p_bearing, n), np.tile(self.p_rbear, n),
                         rep(self.near_d), rep(self.green), rep(self.industrial), rep(self.dust_mult),
                         rep(self.dust_prox), rep(self.spatial), self.mean_height)


R_EARTH = 6_371_008.8


def _unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def _chord(d_m):
    return 2.0 * np.sin(np.asarray(d_m) / (2.0 * R_EARTH))


def haversine_v(lat1, lon1, lat2, lon2):
    """Vectorised ``osm.haversine_m``."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl, dn = p2 - p1, np.radians(lon2) - np.radians(lon1)
    h = np.sin(dl / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dn / 2) ** 2
    return 2.0 * R_EARTH * np.arcsin(np.minimum(1.0, np.sqrt(h)))


def _green_industrial(net: RoadNetwork, lat, lon):
    """Exact vectorised ``green_fraction`` / ``industrial_proximity`` (chord = haversine)."""
    from scipy.spatial import cKDTree
    rec = _unit(lat, lon)
    green = np.zeros(lat.size)
    if net.green_polygons:
        gv = np.array([v for poly in net.green_polygons for v in poly])
        tree = cKDTree(_unit(gv[:, 0], gv[:, 1]))
        cnt = tree.query_ball_point(rec, r=float(_chord(300.0)) * (1 + 1e-12), return_length=True)
        green = np.minimum(1.0, np.asarray(cnt) / 40.0)
    ind = np.zeros(lat.size)
    if net.industrial_polygons:
        iv = np.array([v for poly in net.industrial_polygons for v in poly])
        tree = cKDTree(_unit(iv[:, 0], iv[:, 1]))
        _, j = tree.query(rec)
        d = haversine_v(lat, lon, iv[j, 0], iv[j, 1])
        ind = np.exp(-d / 900.0)
    return green, ind


class RoadArrays:
    """Array form of a RoadNetwork for vectorised neighbour searches."""

    PIECE_M = 50.0

    def __init__(self, net: RoadNetwork):
        from scipy.spatial import cKDTree
        segs = [s for s in net.segments if s.emission_weight > 0]
        self.weight = np.array([s.emission_weight for s in segs])
        self.dust = np.array([ROAD_DUST_MULTIPLIER.get(s.highway, 1.1) for s in segs])
        nv = np.array([len(s.geometry) for s in segs])
        self.vstart = np.r_[0, np.cumsum(nv)[:-1]]
        self.vend = np.cumsum(nv)
        v = np.array([g for s in segs for g in s.geometry], float)
        self.vlat, self.vlon = v[:, 0], v[:, 1]
        # sub-segments (consecutive vertex pairs within a way)
        idx = np.concatenate([np.arange(a, b - 1) for a, b in zip(self.vstart, self.vend)])
        self.sw = np.repeat(np.arange(len(segs)), nv - 1)
        self.sorder = idx - self.vstart[self.sw]
        self.alat, self.alon = self.vlat[idx], self.vlon[idx]
        self.blat, self.blon = self.vlat[idx + 1], self.vlon[idx + 1]
        lat0 = np.radians((self.alat + self.blat) / 2.0)
        self.kx = np.cos(lat0) * np.pi / 180.0 * R_EARTH
        ky = np.pi / 180.0 * R_EARTH
        self.ky = ky
        ax, ay = self.alon * self.kx, self.alat * ky
        bx, by = self.blon * self.kx, self.blat * ky
        self.dx, self.dy = bx - ax, by - ay
        self.len2 = self.dx ** 2 + self.dy ** 2
        self.bearing = np.where(self.len2 <= 1e-9, 0.0, (np.degrees(np.arctan2(self.dx, self.dy)) + 360.0) % 360.0)
        # index pieces of <= PIECE_M along each sub-segment
        L = np.sqrt(self.len2)
        npc = np.maximum(1, np.ceil(L / self.PIECE_M).astype(int))
        sid = np.repeat(np.arange(L.size), npc)
        k = np.arange(sid.size) - np.repeat(np.cumsum(npc) - npc, npc)
        f = (k + 0.5) / npc[sid]
        plat = self.alat[sid] + f * (self.blat[sid] - self.alat[sid])
        plon = self.alon[sid] + f * (self.blon[sid] - self.alon[sid])
        self.piece_sid = sid
        self.half = float((L / npc).max()) / 2.0 if L.size else 0.0
        self.tree = cKDTree(_unit(plat, plon))

    def pairs(self, lat, lon, max_d=600.0, max_roads=0, chunk=3000):
        """(receptor, way, distance, bearing, receptor bearing from nearest vertex), service order."""
        out = []
        r = float(_chord(max_d + self.half + 1.0))
        for c0 in range(0, lat.size, chunk):
            la, lo = lat[c0:c0 + chunk], lon[c0:c0 + chunk]
            hits = self.tree.query_ball_point(_unit(la, lo), r=r)
            rr = np.repeat(np.arange(la.size), [len(h) for h in hits])
            if rr.size == 0:
                continue
            ss = self.piece_sid[np.concatenate([np.asarray(h, int) for h in hits])]
            key = np.unique(rr.astype(np.int64) * (self.sw.size + 1) + ss)
            rr, ss = key // (self.sw.size + 1), key % (self.sw.size + 1)
            # exact service distance on each candidate sub-segment
            kx = self.kx[ss]
            px, py = lo[rr] * kx, la[rr] * self.ky
            ax, ay = self.alon[ss] * kx, self.alat[ss] * self.ky
            dx, dy, l2 = self.dx[ss], self.dy[ss], self.len2[ss]
            t = np.where(l2 <= 1e-9, 0.0, np.clip(((px - ax) * dx + (py - ay) * dy) / np.where(l2 <= 1e-9, 1.0, l2), 0, 1))
            d = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
            w = self.sw[ss]
            # per (receptor, way): first sub-segment attaining the strict minimum
            o = np.lexsort((self.sorder[ss], d, w, rr))
            rr, ss, d, w = rr[o], ss[o], d[o], w[o]
            first = np.r_[True, (rr[1:] != rr[:-1]) | (w[1:] != w[:-1])]
            rr, ss, d, w = rr[first], ss[first], d[first], w[first]
            keep = d <= max_d
            rr, ss, d, w = rr[keep], ss[keep], d[keep], w[keep]
            # service order: by distance, ties by way index; truncate to max_roads
            o = np.lexsort((w, d, rr))
            rr, ss, d, w = rr[o], ss[o], d[o], w[o]
            if max_roads:
                start = np.r_[0, np.flatnonzero(rr[1:] != rr[:-1]) + 1]
                rank = np.arange(rr.size) - np.repeat(start, np.diff(np.r_[start, rr.size]))
                m = rank < max_roads
                rr, ss, d, w = rr[m], ss[m], d[m], w[m]
            # nearest vertex of each way (first minimum of haversine), then receptor bearing
            nvx = self.vend[w] - self.vstart[w]
            pair = np.repeat(np.arange(rr.size), nvx)
            vi = np.repeat(self.vstart[w], nvx) + (np.arange(pair.size) - np.repeat(np.cumsum(nvx) - nvx, nvx))
            hv = haversine_v(la[rr][pair], lo[rr][pair], self.vlat[vi], self.vlon[vi])
            o = np.lexsort((vi, hv, pair))
            firstv = np.r_[True, pair[o][1:] != pair[o][:-1]]
            nv_idx = vi[o][firstv]
            dlat = la[rr] - self.vlat[nv_idx]
            dlon = (lo[rr] - self.vlon[nv_idx]) * np.cos(np.radians(la[rr]))
            coincide = (np.abs(dlat) < 1e-9) & (np.abs(dlon) < 1e-9)
            rb = np.where(coincide, np.nan, (np.degrees(np.arctan2(dlon, dlat)) + 360.0) % 360.0)
            out.append((rr + c0, w, d, self.bearing[ss], rb))
        if not out:
            e = np.zeros(0)
            return e.astype(int), e.astype(int), e, e, e
        return tuple(np.concatenate(x) for x in zip(*out))


def build_receptors(net: RoadNetwork, points, arrays: RoadArrays | None = None,
                    max_roads: int | None = None) -> Receptors:
    """Precompute the road neighbourhood of each receptor (service definitions, vectorised)."""
    lat = np.array([p[0] for p in points], dtype=float)
    lon = np.array([p[1] for p in points], dtype=float)
    ra = arrays or RoadArrays(net)
    mr = OPTIONS.max_roads if max_roads is None else max_roads
    rr, w, d, brg, rb = ra.pairs(lat, lon, 600.0, mr)
    near_d = np.full(lat.size, np.inf)
    first = np.r_[True, rr[1:] != rr[:-1]] if rr.size else np.zeros(0, bool)
    near_d[rr[first]] = d[first]
    near_w = np.full(lat.size, -1)
    near_w[rr[first]] = w[first]
    has = (near_d <= 80.0) & (near_w >= 0)
    dmult = np.where(has, ra.dust[np.maximum(near_w, 0)], 1.0)
    dprox = np.where(has, np.maximum(0.3, 1.0 - near_d / 80.0), 0.0)
    green, ind = _green_industrial(net, lat, lon)
    spatial = _spatial_factor(lat, lon)
    return Receptors(lat, lon, rr, ra.weight[w], np.maximum(d, 4.0), brg, rb,
                     near_d, green, ind, dmult, dprox, spatial, float(net.mean_building_height_m))


def _spatial_factor(lat, lon):
    eng = get_physics_ml_engine()
    m = getattr(eng, "_spatial_model", None)
    if not m:
        return np.ones(lat.size)
    lo_, la_ = lat - m.get("center_lat", 12.9165), lon - m.get("center_lon", 79.1325)
    dom = float(m.get("domain_half_width_deg", 0.2))
    f = np.clip(1.0 + m.get("pm25_coef_lat", 0) * lo_ + m.get("pm25_coef_lon", 0) * la_, 0.6, 1.4)
    return np.where((np.abs(lo_) > dom) | (np.abs(la_) > dom), 1.0, f)


def _stability(u, rad, cloud):
    """Pasquill-Gifford class index 0..5 (A..F), same table as classify_stability."""
    day = rad > 20.0
    ins = np.where(rad >= 700, 3, np.where(rad >= 350, 2, np.where(rad >= 100, 1, 0)))
    table = {  # (u band) -> class by insolation 1,2,3
        0: (1, 0, 0), 1: (2, 1, 0), 2: (2, 1, 1), 3: (3, 2, 2), 4: (3, 3, 2)}
    band = np.where(u < 2, 0, np.where(u < 3, 1, np.where(u < 5, 2, np.where(u < 6, 3, 4))))
    cls_day = np.full(u.shape, 3)
    for b, (c1, c2, c3) in table.items():
        m = band == b
        cls_day = np.where(m & (ins == 1), c1, cls_day)
        cls_day = np.where(m & (ins == 2), c2, cls_day)
        cls_day = np.where(m & (ins == 3), c3, cls_day)
    cls_day = np.where(ins == 0, 3, cls_day)
    over = cloud >= 50.0
    cls_night = np.where(u < 3, np.where(over, 4, 5), np.where(u < 5, np.where(over, 3, 4), 3))
    return np.where(day, cls_day, cls_night)


def _sigma_z(x, cls):
    ab = x * 0.24 * (1.0 + 0.001 * x) ** -0.5
    c = 0.20 * x
    d = 0.14 * x * (1.0 + 0.0003 * x) ** -0.5
    ef = 0.08 * x * (1.0 + 0.0015 * x) ** -0.5
    return np.where(cls <= 1, ab, np.where(cls == 2, c, np.where(cls == 3, d, ef)))


def local_concentrations(rc: Receptors, reg: dict[str, np.ndarray], local_hour: np.ndarray | int) -> dict[str, np.ndarray]:
    """Downscaled + enriched concentrations at every receptor.

    ``reg`` holds per-receptor regional values (already bias-corrected if the
    option is on) for REG_KEYS. Returns pm2_5, pm10, no2, so2, o3 and the
    traffic/canyon/industrial PM2.5 increments used by the source mix.
    """
    n = rc.n
    g = {k: np.nan_to_num(np.asarray(reg.get(k, np.full(n, DEFAULTS.get(k, 0.0))), float),
                          nan=DEFAULTS.get(k, 0.0)) for k in REG_KEYS}
    # The scalar code uses `x or default`, so zeros of these fall back too.
    for k in ("wind_speed_10m", "wind_direction_10m", "boundary_layer_height", "cloud_cover"):
        g[k] = np.where(g[k] == 0.0, DEFAULTS[k], g[k])
    u10 = g["wind_speed_10m"]
    wdir = g["wind_direction_10m"]
    blh = np.clip(g["boundary_layer_height"], 60.0, 4000.0)
    cls = _stability(u10, g["shortwave_radiation"], g["cloud_cover"])
    u_min = MIN_EFFECTIVE_WIND * OPTIONS.m("u_min")
    eff = np.maximum(u10, u_min)
    lh = np.broadcast_to(np.asarray(local_hour), (n,))
    escale = (np.array(TRAFFIC_PROFILE)[lh] if OPTIONS.traffic_profile else np.ones(n)) * OPTIONS.m("q")

    i = rc.p_rec
    wind_to = (wdir[i] + 180.0) % 360.0
    diff = np.abs((wind_to - rc.p_bearing + 180.0) % 360.0 - 180.0)
    angle = np.minimum(diff, 180.0 - diff)
    sin_a = np.maximum(np.sin(np.radians(angle)), 0.28 * OPTIONS.m("sin_floor"))
    u_eff = np.maximum(eff[i] * sin_a, u_min)
    sz = _sigma_z(np.maximum(rc.p_x, 1.0), cls[i])
    disp = np.where(sz >= 0.8 * blh[i], 1.0 / (blh[i] * u_eff), 2.0 / (math.sqrt(2.0 * math.pi) * sz * u_eff))
    rdiff = np.abs((rc.p_rbear - wind_to + 180.0) % 360.0 - 180.0)
    down = np.where(np.isnan(rc.p_rbear), True, rdiff < 90.0)
    geo = np.where(down, 1.0, UPWIND_BACKMIX_FRACTION * OPTIONS.m("backmix"))
    rain = g["precipitation"][i]
    wet = np.where(rain > 0.1, np.exp(-0.35 * OPTIONS.m("rain") * np.minimum(rain, 8.0)), 1.0)
    base_pair = rc.p_w * disp * geo * escale[i]
    tr = {}
    for p in POLS:
        v = REFERENCE_EMISSION_UG_M_S[p] * base_pair * (wet if p in ("pm2_5", "pm10") else 1.0)
        tr[p] = np.bincount(i, weights=v, minlength=n)

    has_road = np.isfinite(rc.near_d)
    width = np.clip(2.0 * np.maximum(np.where(has_road, rc.near_d, 6.0), 6.0), 12.0, 60.0)
    ratio = np.where(has_road, rc.mean_height / width, 0.0)
    gain = np.where(ratio > 0, np.minimum(1.6, 0.85 * OPTIONS.m("canyon") * np.maximum(0.0, ratio - 0.35)), 0.0)
    gain = np.where(eff > 6.0, gain * 0.35, gain)

    out, bg = {}, {}
    canyon, ind = {}, {}
    for p in POLS:
        base = g[p] if p in g else np.zeros(n)
        share = BACKGROUND_TRAFFIC_SHARE.get(p, 0.2)
        resolved = np.minimum(tr[p], base * share)
        adj = base - resolved * 0.65 * OPTIONS.m("bg_discount")
        bg[p] = adj
        canyon[p] = tr[p] * gain
        ind[p] = IND_K[p] * rc.industrial
        total = adj + tr[p] + canyon[p] + ind[p]
        removed = total * VEG_E[p] * rc.green
        out[p] = np.maximum(0.0, total - removed)
    out["o3"] = np.maximum(0.0, g["o3"] - O3_TITRATION_COEFFICIENT * np.maximum(0.0, out["no2"] - bg["no2"]))

    # enrich_concentrations: floors (option) -> road dust -> spatial correction
    pm25, pm10 = out["pm2_5"], out["pm10"]
    if OPTIONS.urban_floor:
        pm25 = np.maximum(pm25, 35.0)
        pm10 = np.maximum(np.maximum(pm10, 55.0), pm25 * 1.4 + 20.0 * 0.3)
    else:
        pm10 = np.maximum(pm10, pm25)
    boost = rc.dust_mult - 1.0
    pm10 = pm10 * (1.0 + boost * rc.dust_prox)
    pm25 = pm25 * (1.0 + boost * rc.dust_prox * 0.25 * OPTIONS.m("road_dust"))
    pm25 = pm25 * rc.spatial
    pm10 = pm10 * rc.spatial
    return {"pm2_5": pm25, "pm10": pm10, "no2": out["no2"], "so2": out["so2"], "o3": out["o3"],
            "tr_pm25": tr["pm2_5"], "canyon_pm25": canyon["pm2_5"], "ind_pm25": ind["pm2_5"],
            "rh": g["relative_humidity_2m"], "bg_pm25": bg["pm2_5"]}


MODES = {  # mode -> (activity, micro-environment)
    "walking": ("walk", "outdoor"), "two_wheeler": ("motorbike", "outdoor"),
    "auto": ("auto_passenger", "car_fresh"), "car_covered": ("drive", "car_recirc"), "bus": ("bus", "bus"),
}


def breathed(loc: dict, mode: str) -> dict[str, np.ndarray]:
    """Concentration breathed in a mode (walker ``_build_step`` logic)."""
    act_key, micro_key = MODES[mode]
    act, micro = ACTIVITIES[act_key], MICRO_ENVIRONMENTS[micro_key]
    prox = 1.0 + (act.proximity_factor - 1.0) * OPTIONS.m("proximity")
    out = {}
    for p in ("pm2_5", "pm10", "no2", "so2", "o3"):
        f = 1.0 if micro_key == "outdoor" else min(1.0, micro.factors.get(p, 1.0) * OPTIONS.m("infiltration"))
        v = loc[p] * f + micro.indoor_source.get(p, 0.0) * OPTIONS.m("indoor_source")
        if act.outdoor and micro_key == "outdoor":
            v = v * prox
        elif micro_key in ("car_fresh", "bus", "car_recirc"):
            v = v * (1.0 + 0.35 * (prox - 1.0))
        if p in ("pm2_5", "pm10"):
            v = v * OPTIONS.mask_penetration
        out[p] = np.maximum(0.0, v)
    return out


SOURCE_NAMES = ("traffic", "biomass_burning", "industrial", "road_dust", "construction_dust",
                "secondary_photochemical")


def dominant_source(loc: dict, b: dict) -> np.ndarray:
    """Index into SOURCE_NAMES of the dominant source (``ExposureWalker._infer_source_mix``)."""
    pm25 = np.maximum(b["pm2_5"], 1e-6)
    pm10 = np.maximum(b["pm10"], pm25)
    ff = np.minimum(1.0, pm25 / pm10)
    no2, so2, o3 = b["no2"], b["so2"], b["o3"]
    ts = np.clip((loc["tr_pm25"] + loc["canyon_pm25"]) / pm25, 0.0, 1.0)
    s = [
        0.6 * ts + 0.5 * np.minimum(1.0, no2 / 60.0) + 0.3 * ff,
        0.9 * np.maximum(0.0, ff - 0.72) + 0.4 * np.maximum(0.0, 1.0 - no2 / 40.0) * np.minimum(1.0, pm25 / 60.0),
        1.1 * np.minimum(1.0, so2 / 25.0) + 0.3 * loc["ind_pm25"] / np.maximum(pm25, 1.0),
        1.2 * np.maximum(0.0, 0.55 - ff) + 0.3 * ts,
        1.0 * np.maximum(0.0, 0.45 - ff),
        0.7 * np.minimum(1.0, o3 / 110.0) * ff + 0.3 * np.maximum(0.0, 1.0 - ts),
    ]
    return np.argmax(np.stack([np.maximum(x, 0.0) for x in s]), axis=0)  # first max wins, as max(dict)


class DepositionTable:
    """PM2.5 deposition fraction by (dominant source, RH bucket) for a subject and activity."""

    SOURCES = SOURCE_NAMES

    def __init__(self, subject, activity: str):
        from pneuma.physiology.deposition import compute_deposition
        from pneuma.physiology.ventilation import ventilation_for_activity
        self.vent = ventilation_for_activity(activity, subject)
        self.table = np.zeros((len(self.SOURCES), 11))
        self.regional = np.zeros((len(self.SOURCES), 11, 4))
        for k, src in enumerate(self.SOURCES):
            for j in range(11):
                r = compute_deposition(0.6, 2.0, self.vent, subject, src, j / 10.0)
                self.table[k, j] = r.total
                self.regional[k, j] = [r.regional["extrathoracic"], r.regional["bronchial"],
                                       r.regional["bronchiolar"], r.regional["alveolar"]]

    def eta(self, src_class: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
        j = np.clip(np.rint(np.asarray(rh_pct) / 10.0).astype(int), 0, 10)
        return self.table[src_class, j]


def validate(net: RoadNetwork, points, regional: dict, when, n_check: int = 60) -> float:
    """Max relative difference between kernel and scalar service on random points."""
    from pneuma.concentrations import enrich_concentrations
    from pneuma.fusion.hyperlocal import downscale
    from pneuma.model_options import local_hour
    rng = np.random.default_rng(0)
    pts = [points[i] for i in rng.choice(len(points), size=min(n_check, len(points)), replace=False)]
    rc = build_receptors(net, pts)
    reg = {k: np.full(len(pts), regional[k]) for k in REG_KEYS if k in regional}
    loc = local_concentrations(rc, reg, local_hour(when))
    worst = 0.0
    for j, p in enumerate(pts):
        l = downscale(regional, p, net, when)
        e = enrich_concentrations(l.concentrations, net, p)
        for key in ("pm2_5", "pm10", "no2"):
            worst = max(worst, abs(loc[key][j] - e[key]) / max(abs(e[key]), 1e-9))
    return worst
