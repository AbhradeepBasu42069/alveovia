"""Per-receptor PM2.5 fields on the routing graphs for every study day-hour.

For each city, model variant and day-hour this evaluates, at every graph
receptor (one per <= 75 m of every way), the ambient PM2.5 of the revised
service chain (bias correction -> line-source downscaling -> enrichment), and
for each travel mode the breathed PM2.5 and the PM2.5 deposition fraction.

Study days: the 15th of every month from Dec 2025 to Nov 2026 (this includes
15 Sep 2026, the day of the submitted experiments) and the four highest-PM
winter episode days in the Delhi CAMS record. Departure hours: 08, 13, 18, 21 IST.

    python scripts/revision/routing_fields.py <city> <variant>
variants: revised | floor | nores | submitted
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernel as K  # noqa: E402
from pneuma.data.vellore_roads import _load_network  # noqa: E402
from pneuma.model_options import SUBMITTED, configure  # noqa: E402
from pneuma.physiology.ventilation import Subject  # noqa: E402

DATA = ROOT / "data_revision"
DAYS = [f"2025-12-15"] + [f"2026-{m:02d}-15" for m in range(1, 12)] + \
       ["2025-12-14", "2025-12-22", "2026-01-17", "2026-11-12"]
HOURS_IST = (8, 13, 18, 21)
MODES = ("walking", "two_wheeler", "auto")
VARIANTS = {
    "revised": ({}, "all"),
    "floor": ({"urban_floor": True}, "all"),
    # R1(1): raw CAMS with and without the submitted floors, everything else revised
    "raw": ({"bias_correction": False}, "all"),
    "rawfloor": ({"bias_correction": False, "urban_floor": True}, "all"),
    "nores": ({}, "nores"),
    "submitted": (SUBMITTED, "nores"),
}
REG_MAP = {"no2": "nitrogen_dioxide", "o3": "ozone", "co": "carbon_monoxide", "so2": "sulphur_dioxide"}


def dayhours():
    out = []
    for d in DAYS:
        for h in HOURS_IST:
            t = np.datetime64(d + "T00:00") + np.timedelta64(h * 60 - 330, "m")  # IST -> UTC
            out.append((d, h, t))
    return out


def regional_grid(city: str):
    grid = []
    for i in range(3):
        for j in range(3):
            z = dict(np.load(DATA / "regional" / f"{city}_g{i}{j}.npz"))
            grid.append(z)
    return grid


def deposition_tables(subject: Subject) -> dict:
    path = DATA / "deposition_tables.pkl"
    cache = pickle.loads(path.read_bytes()) if path.exists() else {}
    key = (subject.age_years, subject.sex, subject.height_m, subject.weight_kg, subject.phenotype)
    out = {}
    for mode in MODES + ("bus", "car_covered"):
        act = K.MODES[mode][0]
        if (key, act) not in cache:
            tab = K.DepositionTable(subject, act)
            cache[(key, act)] = {"table": tab.table, "regional": tab.regional,
                                 "ve_m3_min": tab.vent.minute_ventilation_l_min / 1000.0}
            path.write_bytes(pickle.dumps(cache))
        out[mode] = cache[(key, act)]
    return out


def eta(tab, src, rh_pct):
    j = np.clip(np.rint(np.asarray(rh_pct) / 10.0).astype(int), 0, 10)
    return tab["table"][src, j]


def bias_correct(reg: dict, lat: np.ndarray, lon: np.ndarray) -> dict:
    """Array form of model_options.correct_regional."""
    from pneuma.model_options import OPTIONS, _bias_model
    if not OPTIONS.bias_correction:
        return reg
    out = dict(reg)
    for r in _bias_model().get("regions", []):
        a, b, c, d = r["bbox"]
        inside = (lat >= a) & (lat <= c) & (lon >= b) & (lon <= d)
        for pol in ("pm2_5", "pm10"):
            if r.get(pol) and inside.any():
                v = out[pol]
                corr = np.exp(r[pol]["a"] + r[pol]["b"] * np.log(np.maximum(v, 1.0)))
                out[pol] = np.where(inside & (v > 0), corr, v)
    return out


def compute(city: str, variant: str, chunk: int = 20000) -> None:
    opts, roads = VARIANTS[variant]
    configure(**opts)
    from pneuma.model_options import reload_bias_model
    reload_bias_model()
    net = _load_network(DATA / "roads" / f"{city}_{roads}_roads.json")
    arrays = K.RoadArrays(net)
    grid = regional_grid(city)
    glat = np.array([float(z["lat"]) for z in grid])
    glon = np.array([float(z["lon"]) for z in grid])
    tabs = deposition_tables(Subject())
    times = grid[0]["time"]
    dh = dayhours()
    for gmode in ("drive", "walk"):
        g = pickle.loads((DATA / "graphs" / f"{city}_{gmode}.pkl").read_bytes())
        lat, lon = g["rec_lat"], g["rec_lon"]
        n = lat.size
        near = np.argmin((lat[:, None] - glat) ** 2 + ((lon[:, None] - glon) * np.cos(np.radians(lat[:, None]))) ** 2, 1)
        modes = ("walking",) if gmode == "walk" else ("two_wheeler", "auto")
        amb = np.zeros((len(dh), n), np.float32)
        br = {m: np.zeros((len(dh), n), np.float32) for m in modes}
        et = {m: np.zeros((len(dh), n), np.float32) for m in modes}
        t0 = time.time()
        for c0 in range(0, n, chunk):
            sl = slice(c0, min(n, c0 + chunk))
            rc = K.build_receptors(net, list(zip(lat[sl], lon[sl])), arrays=arrays)
            for k, (_d, h, t) in enumerate(dh):
                ti = int(np.argmin(np.abs(times - t)))
                gi = near[sl]
                reg = {key: np.array([grid[q][REG_MAP.get(key, key)][ti] for q in range(9)])[gi]
                       for key in K.REG_KEYS}
                reg = bias_correct(reg, lat[sl], lon[sl])
                lh = np.full(sl.stop - sl.start, (h if True else 0))  # local hour of departure
                loc = K.local_concentrations(rc, reg, lh)
                amb[k, sl] = loc["pm2_5"]
                for m in modes:
                    b = K.breathed(loc, m)
                    src = K.dominant_source(loc, b)
                    br[m][k, sl] = b["pm2_5"]
                    et[m][k, sl] = eta(tabs[m], src, loc["rh"])
            print(f"{city} {variant} {gmode} receptors {sl.stop}/{n} ({time.time() - t0:.0f}s)", flush=True)
        out = DATA / "fields" / f"{city}_{variant}_{gmode}.npz"
        out.parent.mkdir(exist_ok=True)
        np.savez_compressed(out, amb=amb, **{f"br_{m}": br[m] for m in modes}, **{f"eta_{m}": et[m] for m in modes},
                            days=np.array([d for d, _, _ in dh]), hours=np.array([h for _, h, _ in dh]))
    (DATA / "fields" / f"{city}_{variant}_meta.json").write_text(json.dumps(
        {"options": {k: v for k, v in opts.items()}, "roads": roads,
         "ve_m3_min": {m: tabs[m]["ve_m3_min"] for m in tabs}}, indent=1))


if __name__ == "__main__":
    compute(sys.argv[1], sys.argv[2])
