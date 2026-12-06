"""Sensitivity of the India Gate -> Nehru Place saving to the destination point (R2).

On the Delhi drive graph and the revised field of 15 Sep 2026, 08:00 IST, the
two-wheeler saving of (i) the exact dose-optimal route and (ii) the candidate
set (fastest + 3 penalty alternatives) is computed for the destination of the
live session, the harness destination, and 12 points on rings of 150 and 300 m
around the harness destination.

    python scripts/revision/destination_ring_graph.py
Writes docs/revision/destination_ring_graph.json
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from routing_study import Sub  # noqa: E402
from pneuma.model_options import CONGESTION_PROFILE  # noqa: E402

DATA = ROOT / "data_revision"
ORIGIN = (28.6129332, 77.2294928)
DESTS = {"session": (28.5492574, 77.2529526), "harness": (28.5494, 77.251)}


def nearest(g, p):
    d = (g["lat"] - p[0]) ** 2 + ((g["lon"] - p[1]) * math.cos(math.radians(p[0]))) ** 2
    return int(np.argmin(d))


def main():
    g = pickle.loads((DATA / "graphs" / "delhi_drive.pkl").read_bytes())
    f = np.load(DATA / "fields" / "delhi_revised_drive.npz")
    meta = json.loads((DATA / "fields" / "delhi_revised_meta.json").read_text())
    days, hours = list(f["days"]), list(f["hours"])
    k = next(i for i, (d, h) in enumerate(zip(days, hours)) if str(d) == "2026-09-15" and int(h) == 8)
    ve = meta["ve_m3_min"]["two_wheeler"]
    pts = dict(DESTS)
    for r_m in (150.0, 300.0):
        for j in range(6):
            a = 2 * math.pi * j / 6
            pts[f"r{int(r_m)}_{j}"] = (DESTS["harness"][0] + r_m * math.cos(a) / 111195.0,
                                       DESTS["harness"][1] + r_m * math.sin(a) / (111195.0 * math.cos(math.radians(28.55))))
    o = nearest(g, ORIGIN)
    out = {}
    for name, p in pts.items():
        t = nearest(g, p)
        sub = Sub(g, o, t)
        e = sub.e
        L, rs = g["length"][e], g["rec"][e]
        tmin = g["time"][e] * CONGESTION_PROFILE[8] / 60.0
        W = f["br_two_wheeler"][k, rs].astype(float) * ve * f["eta_two_wheeler"][k, rs].astype(float) * tmin
        p_t = sub.path(tmin)
        p_d = sub.path(W, Sub.bound(W, p_t))
        cands, wpen = [p_t], tmin.copy()
        for _ in range(3):
            wpen[cands[-1]] *= 1.4
            q = sub.path(wpen)
            if q is not None and not any(set(q.tolist()) == set(c.tolist()) for c in cands):
                cands.append(q)
        Dt = W[p_t].sum()
        best = min(cands, key=lambda c: W[c].sum())
        out[name] = {"lat": p[0], "lon": p[1], "T_fast": float(tmin[p_t].sum()), "D_fast": float(Dt),
                     "saving_exact": float(1 - W[p_d].sum() / Dt), "extra_exact": float(tmin[p_d].sum() - tmin[p_t].sum()),
                     "saving_cand": float(1 - W[best].sum() / Dt), "extra_cand": float(tmin[best].sum() - tmin[p_t].sum())}
        print(name, {kk: round(v, 3) for kk, v in out[name].items()}, flush=True)
    (ROOT / "docs" / "revision" / "destination_ring_graph.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
