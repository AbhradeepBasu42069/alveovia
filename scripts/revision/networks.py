"""Identically built road/land-use caches and routing graphs for both study cities.

Reviewer 1 (comment 2) and Reviewer 2 noted that the submitted Delhi cache
excluded residential streets while the Vellore cache included them. Both
caches are rebuilt here from one Overpass snapshot with the same queries:

  * dispersion cache  ``<city>_roads.json``  (service format) in two variants,
    ``all`` (motorway ... unclassified, residential, living_street, links) and
    ``nores`` (residential and living_street excluded in both cities);
  * land use and building heights from the same queries as
    ``backend/scripts/build_region_roads.py``;
  * routing graphs: ``drive`` (one-way rules) and ``walk`` (drive layer without
    motorways, plus footway/pedestrian/path/steps, all two-way).

    python scripts/revision/networks.py fetch      # land use + buildings
    python scripts/revision/networks.py build      # caches + graphs
"""
from __future__ import annotations

import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "scripts"))

DATA = ROOT / "data_revision"
BOXES = {"delhi": (28.48, 77.05, 28.72, 77.33),
         "vellore": (12.80203377650018, 78.96156711494297, 13.03796622349982, 79.29843288505704)}
RESIDENTIAL = {"residential", "living_street"}
#: Free-flow speeds of the OSRM car profile (km/h), used for graph travel times.
CAR_SPEED = {"motorway": 90, "motorway_link": 45, "trunk": 85, "trunk_link": 40, "primary": 65,
             "primary_link": 30, "secondary": 55, "secondary_link": 25, "tertiary": 40,
             "tertiary_link": 20, "unclassified": 25, "residential": 25, "living_street": 10}
WALK_KMH = 4.8
#: Receptor spacing along each way (m).
REC_M = 75.0


def ways(city: str, layer: str) -> list[dict]:
    raw = json.load(gzip.open(DATA / f"osm_{city}_{layer}.json.gz"))
    seen, out = set(), []
    for w in raw:
        if w["id"] in seen or len(w.get("geometry", [])) < 2:
            continue
        seen.add(w["id"])
        out.append(w)
    return out


def fetch_landuse() -> None:
    from build_region_roads import QUERIES, overpass
    for city, (a, b, c, d) in BOXES.items():
        path = DATA / f"osm_{city}_landuse.json.gz"
        if path.exists():
            continue
        bbox = f"{a},{b},{c},{d}"
        res = {}
        for name in ("landuse", "leisure", "natural", "buildings"):
            print(city, name, flush=True)
            res[name] = overpass(QUERIES[name].replace("{bbox}", bbox)).get("elements", [])
            time.sleep(3)
        with gzip.open(path, "wt") as f:
            json.dump(res, f)


def _num(v, default):
    try:
        return float(str(v).split(";")[0].split()[0])
    except (ValueError, IndexError):
        return default


def build_caches() -> None:
    from pneuma.data.osm import GREEN_LANDUSE, INDUSTRIAL_LANDUSE, WATER_LANDUSE
    out_dir = DATA / "roads"
    out_dir.mkdir(exist_ok=True)
    for city, box in BOXES.items():
        lu = json.load(gzip.open(DATA / f"osm_{city}_landuse.json.gz"))
        green, industrial, water, heights = [], [], [], []
        for el in lu["buildings"]:
            try:
                heights.append(float(str(el["tags"]["building:levels"]).split(";")[0]) * 3.2)
            except (KeyError, ValueError):
                pass
        for name in ("landuse", "leisure", "natural"):
            for el in lu[name]:
                tags = el.get("tags", {})
                geom = [[g["lat"], g["lon"]] for g in el.get("geometry", [])]
                if len(geom) < 2:
                    continue
                kind = tags.get("landuse") or tags.get("leisure") or tags.get("natural")
                if kind in GREEN_LANDUSE:
                    green.append(geom)
                elif kind in INDUSTRIAL_LANDUSE:
                    industrial.append(geom)
                elif kind in WATER_LANDUSE:
                    water.append(geom)
        segs = []
        for w in ways(city, "drive"):
            t = w["tags"]
            segs.append({"highway": t["highway"], "lanes": _num(t.get("lanes", "2"), 2.0), "name": t.get("name", ""),
                         "maxspeed_kmh": _num(t.get("maxspeed", "50"), 50.0),
                         "tunnel": t.get("tunnel") in ("yes", "building_passage"), "geometry": w["geometry"]})
        common = {"bbox": list(box), "mean_building_height_m": float(np.mean(heights)) if heights else 12.0,
                  "building_count": len(heights), "green_polygons": green, "industrial_polygons": industrial,
                  "water_polygons": water}
        for variant, keep in (("all", segs), ("nores", [s for s in segs if s["highway"] not in RESIDENTIAL])):
            payload = {**common, "road_classes": variant, "segments": keep}
            (out_dir / f"{city}_{variant}_roads.json").write_text(json.dumps(payload))
            print(city, variant, len(keep), "segments; H=%.1f m from %d buildings; green %d industrial %d" % (
                common["mean_building_height_m"], len(heights), len(green), len(industrial)), flush=True)


def build_graph(city: str, mode: str) -> dict:
    """Directed edge list on OSM nodes. mode: 'drive' or 'walk'."""
    from pneuma.data.osm import haversine_m
    layers = [("drive", w) for w in ways(city, "drive")]
    if mode == "walk":
        layers += [("foot", w) for w in ways(city, "foot")]
    node_xy: dict[int, tuple[float, float]] = {}
    eu, ev, elen, etime, ecls, egeom, erec = [], [], [], [], [], [], []
    rec_lat, rec_lon = [], []
    for layer, w in layers:
        t = w["tags"]
        hw = t["highway"]
        if mode == "walk":
            if hw in ("motorway", "motorway_link") or t.get("foot") == "no" or t.get("access") in ("no", "private"):
                continue
            fwd, back = True, True
            speed = WALK_KMH
        else:
            if layer != "drive" or t.get("access") in ("no", "private"):
                continue
            ow = str(t.get("oneway", "")).lower()
            implied = hw in ("motorway",) or t.get("junction") in ("roundabout", "circular")
            if ow in ("yes", "1", "true") or (implied and ow != "no"):
                fwd, back = True, False
            elif ow == "-1":
                fwd, back = False, True
            else:
                fwd, back = True, True
            speed = CAR_SPEED.get(hw, 25)
            ms = _num(t.get("maxspeed", ""), 0.0)
            if ms > 5:
                speed = min(speed, ms)
        nodes, geom = w["nodes"], w["geometry"]
        if len(nodes) != len(geom):
            continue
        # receptors every <= REC_M along the way; each edge takes the receptor
        # of the piece containing its midpoint
        seg_len = [haversine_m(geom[i], geom[i + 1]) for i in range(len(geom) - 1)]
        cum = np.r_[0.0, np.cumsum(seg_len)]
        total = cum[-1]
        if total <= 0:
            continue
        npc = max(1, int(np.ceil(total / REC_M)))
        step = total / npc
        r0 = len(rec_lat)
        for k in range(npc):
            s_ = (k + 0.5) * step
            j = min(int(np.searchsorted(cum, s_, side="right") - 1), len(geom) - 2)
            f = 0.0 if seg_len[j] <= 0 else (s_ - cum[j]) / seg_len[j]
            rec_lat.append(geom[j][0] + f * (geom[j + 1][0] - geom[j][0]))
            rec_lon.append(geom[j][1] + f * (geom[j + 1][1] - geom[j][1]))
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i + 1]
            node_xy[a] = tuple(geom[i])
            node_xy[b] = tuple(geom[i + 1])
            L = seg_len[i]
            if L <= 0:
                continue
            rec = r0 + min(npc - 1, int((cum[i] + L / 2) / step))
            tt = L / (speed / 3.6)
            for (u, v, g) in (((a, b, (geom[i], geom[i + 1])),) if fwd else ()) + \
                             (((b, a, (geom[i + 1], geom[i])),) if back else ()):
                eu.append(u); ev.append(v); elen.append(L); etime.append(tt); ecls.append(hw); egeom.append(g)
                erec.append(rec)
    ids = np.array(sorted(node_xy))
    pos = {n: i for i, n in enumerate(ids)}
    xy = np.array([node_xy[n] for n in ids])
    g = {"node_id": ids, "lat": xy[:, 0], "lon": xy[:, 1],
         "u": np.array([pos[x] for x in eu]), "v": np.array([pos[x] for x in ev]),
         "length": np.array(elen), "time": np.array(etime), "cls": np.array(ecls),
         "a": np.array([x[0] for x in egeom]), "b": np.array([x[1] for x in egeom]),
         "rec": np.array(erec)}
    # largest strongly connected component
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = ids.size
    m = coo_matrix((np.ones(g["u"].size), (g["u"], g["v"])), shape=(n, n)).tocsr()
    _, lab = connected_components(m, directed=True, connection="strong")
    big = np.bincount(lab).argmax()
    keep_node = lab == big
    keep_e = keep_node[g["u"]] & keep_node[g["v"]]
    remap = -np.ones(n, int)
    remap[keep_node] = np.arange(keep_node.sum())
    out = {k: (v[keep_node] if k in ("node_id", "lat", "lon") else v[keep_e]) for k, v in g.items()}
    out["u"], out["v"] = remap[out["u"]], remap[out["v"]]
    # keep only receptors used by the retained edges
    used = np.unique(out["rec"])
    rmap = -np.ones(len(rec_lat), int)
    rmap[used] = np.arange(used.size)
    out["rec"] = rmap[out["rec"]]
    out["rec_lat"], out["rec_lon"] = np.array(rec_lat)[used], np.array(rec_lon)[used]
    return out


def build_graphs() -> None:
    gdir = DATA / "graphs"
    gdir.mkdir(exist_ok=True)
    for city in BOXES:
        for mode in ("drive", "walk"):
            g = build_graph(city, mode)
            with open(gdir / f"{city}_{mode}.pkl", "wb") as f:
                pickle.dump(g, f)
            print(city, mode, "nodes", g["lat"].size, "edges", g["u"].size, "receptors", g["rec_lat"].size,
                  "km %.0f" % (g["length"].sum() / 1000 / (2 if mode == "walk" else 1.5)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch_landuse()
    else:
        build_caches()
        build_graphs()
