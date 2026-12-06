"""Network-wide route study: hundreds of OD pairs x 16 days x 4 departure hours.

For every origin-destination pair (sampled on the largest strongly connected
component, away from the box edge) and every study day-hour this finds, by
Dijkstra on the full graph restricted to an ellipse around the OD pair:

  time      fastest route (the route a navigation app would give; the "user" route)
  conc      minimum ambient-PM2.5 x length (concentration-minimising baseline, refs [18],[20],[21])
  exposure  minimum breathed-PM2.5 x time (exposure baseline)
  dose      minimum deposited PM2.5 dose, W(e) = C_br(e) VE eta(e) t(e)
  dose_l1   minimum W(e) + lambda t(e), lambda = D_time/T_time (equal relative weight)
  cand      the submitted candidate-set rule: fastest route plus three alternatives
            (penalty method), best dose chosen when it saves > delta = 3 %

and records time, length, dose, exposure and concentration-length of each.

    python scripts/revision/routing_study.py <city> <mode> <variant> [n_od]
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pneuma.model_options import CONGESTION_PROFILE  # noqa: E402

DATA = ROOT / "data_revision"
OD_RANGE = {"walking": (1000.0, 4000.0), "two_wheeler": (3000.0, 10000.0), "auto": (3000.0, 10000.0)}
WALK_MS = 4.8 / 3.6
DELTA = 0.03
EPS = 1e-9


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_008.8 * np.arcsin(np.sqrt(h))


def sample_ods(g, mode, n, rng, bbox):
    lo, hi = OD_RANGE[mode]
    a, b, c, d = bbox
    margin = 0.012  # ~1.3 km from the box edge
    ok = np.flatnonzero((g["lat"] > a + margin) & (g["lat"] < c - margin) &
                        (g["lon"] > b + margin) & (g["lon"] < d - margin))
    ods = []
    while len(ods) < n:
        o, t = rng.choice(ok, 2)
        dist = hav(g["lat"][o], g["lon"][o], g["lat"][t], g["lon"][t])
        if lo <= dist <= hi:
            ods.append((int(o), int(t), float(dist)))
    return ods


class Sub:
    """Edges inside the ellipse around an OD pair, parallel edges kept separately."""

    def __init__(self, g, o, t, stretch=1.5, pad=1000.0):
        d_ot = hav(g["lat"][o], g["lon"][o], g["lat"][t], g["lon"][t])
        dn = hav(g["lat"], g["lon"], g["lat"][o], g["lon"][o]) + hav(g["lat"], g["lon"], g["lat"][t], g["lon"][t])
        inside = dn <= stretch * d_ot + pad
        e = np.flatnonzero(inside[g["u"]] & inside[g["v"]])
        nodes = np.flatnonzero(inside)
        remap = -np.ones(g["lat"].size, int)
        remap[nodes] = np.arange(nodes.size)
        self.e = e
        self.u, self.v = remap[g["u"][e]], remap[g["v"][e]]
        self.n = nodes.size
        self.o, self.t = int(remap[o]), int(remap[t])
        # Fixed sparse structure: one entry per (u, v) pair; parallel edges are
        # reduced to their minimum weight on every call.
        key = self.u.astype(np.int64) * self.n + self.v
        self.order = np.argsort(key, kind="stable")
        self.keys, self.starts, counts = np.unique(key[self.order], return_index=True, return_counts=True)
        self.group = np.repeat(np.arange(self.keys.size), counts)
        self.multi = bool((counts > 1).any())
        self.m = csr_matrix((np.ones(self.keys.size), (self.keys // self.n, self.keys % self.n)),
                            shape=(self.n, self.n))
        self.m.sort_indices()

    def path(self, w, limit=np.inf):
        """Edge indices (into self.e) of the shortest path under per-edge weights w.

        ``limit`` is an upper bound on the optimal cost (e.g. the cost of any
        feasible path under w); Dijkstra stops expanding beyond it, which does
        not change the result.
        """
        wo = w[self.order]
        if self.multi:
            wmin = np.minimum.reduceat(wo, self.starts)
            hit = np.flatnonzero(wo == wmin[self.group])
            _, first = np.unique(self.group[hit], return_index=True)
            eid = self.order[hit[first]]
        else:
            wmin, eid = wo, self.order
        self.m.data = wmin + EPS
        lim = limit * (1 + 1e-9) + 1e-6 if np.isfinite(limit) else np.inf
        dist, pred = dijkstra(self.m, indices=self.o, return_predecessors=True, limit=lim)
        if not np.isfinite(dist[self.t]):
            return None
        nodes = [self.t]
        while nodes[-1] != self.o:
            nodes.append(pred[nodes[-1]])
        nodes = nodes[::-1]
        keys = np.array(nodes[:-1], np.int64) * self.n + np.array(nodes[1:])
        return eid[np.searchsorted(self.keys, keys)]

    @staticmethod
    def bound(w, p):
        """Cost of path p under w including the per-edge EPS used by path()."""
        return float(w[p].sum() + EPS * p.size)


def run(city: str, mode: str, variant: str, n_od: int = 200, seed: int = 7) -> None:
    gmode = "walk" if mode == "walking" else "drive"
    g = pickle.loads((DATA / "graphs" / f"{city}_{gmode}.pkl").read_bytes())
    f = np.load(DATA / "fields" / f"{city}_{variant}_{gmode}.npz")
    meta = json.loads((DATA / "fields" / f"{city}_{variant}_meta.json").read_text())
    ve = meta["ve_m3_min"][mode]
    amb, br, et = f["amb"], f[f"br_{mode}"], f[f"eta_{mode}"]
    hours = f["hours"]
    from networks import BOXES
    rng = np.random.default_rng(seed + (0 if city == "delhi" else 1))
    ods = sample_ods(g, mode, n_od, rng, BOXES[city])
    L = g["length"]
    t_free = L / WALK_MS if mode == "walking" else g["time"]
    rec = g["rec"]
    rows = []
    saved_paths = []  # for the sensitivity / uncertainty analysis
    t0 = time.time()
    for oi, (o, t, dist) in enumerate(ods):
        sub = Sub(g, o, t)
        e = sub.e
        Ls, tf, rs = L[e], t_free[e], rec[e]
        p_time = sub.path(tf)
        if p_time is None:
            continue
        # candidate set: fastest + 3 penalty alternatives (time weights x1.4 on used edges)
        cands, wpen = [p_time], tf.copy()
        for _ in range(3):
            wpen[cands[-1]] *= 1.4
            p = sub.path(wpen)
            if p is not None and not any(set(p.tolist()) == set(c.tolist()) for c in cands):
                cands.append(p)
        for k in range(len(hours)):
            cong = 1.0 if mode == "walking" else CONGESTION_PROFILE[int(hours[k])]
            tmin = tf * cong / 60.0
            c_amb, c_br, eta = amb[k, rs].astype(float), br[k, rs].astype(float), et[k, rs].astype(float)
            W = {"time": tmin, "conc": c_amb * Ls, "exposure": c_br * tmin, "dose": c_br * ve * eta * tmin}

            def metrics(p):
                return [float(W["time"][p].sum()), float(Ls[p].sum()), float(W["dose"][p].sum()),
                        float(W["exposure"][p].sum()), float(W["conc"][p].sum())]

            res = {"od": oi, "k": k, "dist": dist, "time": metrics(p_time)}
            paths = {"time": p_time}
            for obj in ("conc", "exposure", "dose"):
                p = sub.path(W[obj], Sub.bound(W[obj], p_time))
                paths[obj] = p
                res[obj] = metrics(p)
            lam = res["time"][2] / max(res["time"][0], 1e-9)
            wl = W["dose"] + lam * W["time"]
            p = sub.path(wl, Sub.bound(wl, p_time))
            paths["dose_l1"] = p
            res["dose_l1"] = metrics(p)
            cm = [metrics(c) for c in cands]
            best = int(np.argmin([c[2] for c in cm]))
            res["cand_best"] = cm[best]
            res["cand_n"] = len(cands)
            # shared length with the dose-optimal route
            dset = set(paths["dose"].tolist())
            for obj in ("time", "conc", "exposure", "dose_l1"):
                shared = sum(Ls[x] for x in set(paths[obj].tolist()) & dset)
                res[f"overlap_{obj}"] = float(shared / max(Ls[paths["dose"]].sum(), 1e-9))
            rows.append(res)
            if oi < 30 and k % 4 == 0:  # 08:00 IST of every study day
                saved_paths.append({"od": oi, "k": k, "rec_time": rs[p_time], "rec_dose": rs[paths["dose"]],
                                    "len_time": Ls[p_time], "len_dose": Ls[paths["dose"]],
                                    "tf_time": tf[p_time], "tf_dose": tf[paths["dose"]]})
        if oi % 20 == 0:
            print(f"{city} {mode} {variant}: OD {oi + 1}/{len(ods)} ({time.time() - t0:.0f}s)", flush=True)
    out = DATA / "routing" / f"{city}_{mode}_{variant}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"ods": ods, "days": f["days"].tolist(), "hours": hours.tolist(), "rows": rows}))
    (out.parent / f"{city}_{mode}_{variant}_paths.pkl").write_bytes(pickle.dumps(saved_paths))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 200)
