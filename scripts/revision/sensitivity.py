"""Global sensitivity (Morris, Sobol) and Monte Carlo uncertainty of route doses.

Cases: the fastest route and the dose-optimal route of the first 20 OD pairs
at 08:00 IST on 8 of the 16 study days (every second day) (saved by routing_study.py). For
each parameter sample the PM2.5 dose of both routes is recomputed through the
full revised chain (kernel), giving

  D_fast   deposited dose on the fastest route (ug)
  S        relative saving of the dose-optimal route, 1 - D_dose / D_fast

Parameters (multipliers on the nominal model, uniform ranges; Table S-P):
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
import routing_fields as RF  # noqa: E402
from pneuma.data.vellore_roads import _load_network  # noqa: E402
from pneuma.model_options import CONGESTION_PROFILE, OPTIONS, configure  # noqa: E402

DATA = ROOT / "data_revision"
PARAMS = {  # name: (low, high, meaning)
    "q": (0.5, 2.0, "line-source emission strength"),
    "u_min": (0.5, 1.5, "minimum effective wind"),
    "sin_floor": (0.5, 1.5, "crosswind floor (CALINE)"),
    "backmix": (0.5, 1.5, "upwind back-mixing fraction"),
    "canyon": (0.0, 2.0, "street-canyon gain"),
    "bg_discount": (0.5, 1.5, "background traffic-share discount"),
    "road_dust": (0.0, 2.0, "road-dust PM2.5 boost"),
    "infiltration": (0.6, 1.4, "in-vehicle infiltration factor"),
    "indoor_source": (0.0, 2.0, "in-vehicle source term"),
    "proximity": (0.5, 1.5, "in-traffic proximity factor"),
    "background": (0.55, 1.65, "regional PM after bias correction (covers the seasonal residual bias)"),
    "ve": (0.8, 1.2, "minute ventilation"),
    "eta": (0.8, 1.2, "deposition fraction"),
}
NAMES = list(PARAMS)


class Cases:
    def __init__(self, city: str, mode: str, variant: str = "revised"):
        gmode = "walk" if mode == "walking" else "drive"
        configure()
        self.mode = mode
        g = pickle.loads((DATA / "graphs" / f"{city}_{gmode}.pkl").read_bytes())
        net = _load_network(DATA / "roads" / f"{city}_all_roads.json")
        arrays = K.RoadArrays(net)
        meta = json.loads((DATA / "fields" / f"{city}_{variant}_meta.json").read_text())
        self.ve = meta["ve_m3_min"][mode]
        self.tab = RF.deposition_tables(__import__("pneuma.physiology.ventilation", fromlist=["Subject"]).Subject())[mode]
        paths = pickle.loads((DATA / "routing" / f"{city}_{mode}_{variant}_paths.pkl").read_bytes())
        grid = RF.regional_grid(city)
        glat = np.array([float(z["lat"]) for z in grid]); glon = np.array([float(z["lon"]) for z in grid])
        times = grid[0]["time"]
        dh = RF.dayhours()
        self.cases = []
        for p in paths:
            if p["od"] >= 20 or (p["k"] // 4) % 2:  # 20 OD pairs x 8 of the 16 days
                continue
            recs = np.unique(np.r_[p["rec_time"], p["rec_dose"]])
            lat, lon = g["rec_lat"][recs], g["rec_lon"][recs]
            rc = K.build_receptors(net, list(zip(lat, lon)), arrays=arrays)
            _d, h, t = dh[p["k"]]
            ti = int(np.argmin(np.abs(times - t)))
            near = np.argmin((lat[:, None] - glat) ** 2 + (lon[:, None] - glon) ** 2, 1)
            reg = {key: np.array([grid[q][RF.REG_MAP.get(key, key)][ti] for q in range(9)])[near] for key in K.REG_KEYS}
            reg = RF.bias_correct(reg, lat, lon)
            cong = 1.0 if mode == "walking" else CONGESTION_PROFILE[h]
            pos = {r: i for i, r in enumerate(recs)}
            self.cases.append({"rc": rc, "reg": reg, "hour": h,
                               "it": np.array([pos[r] for r in p["rec_time"]]),
                               "id": np.array([pos[r] for r in p["rec_dose"]]),
                               "mt": p["tf_time"] * cong / 60.0, "md": p["tf_dose"] * cong / 60.0})

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """x: (n_samples, n_params) -> (n_samples, n_cases, 2) [D_fast, saving]."""
        out = np.zeros((x.shape[0], len(self.cases), 2))
        for s, row in enumerate(x):
            p = dict(zip(NAMES, row))
            configure(multipliers={k: v for k, v in p.items() if k not in ("background", "ve", "eta")})
            for c, case in enumerate(self.cases):
                reg = dict(case["reg"])
                reg["pm2_5"] = reg["pm2_5"] * p["background"]
                reg["pm10"] = reg["pm10"] * p["background"]
                loc = K.local_concentrations(case["rc"], reg, np.full(case["rc"].n, case["hour"]))
                b = K.breathed(loc, self.mode)
                src = K.dominant_source(loc, b)
                w = b["pm2_5"] * self.ve * p["ve"] * RF.eta(self.tab, src, loc["rh"]) * p["eta"]
                df = float((w[case["it"]] * case["mt"]).sum())
                dd = float((w[case["id"]] * case["md"]).sum())
                out[s, c] = (df, 1.0 - dd / max(df, 1e-12))
        configure()
        return out


def main(city: str, mode: str):
    from SALib.analyze import morris as morris_a
    from SALib.analyze import sobol as sobol_a
    from SALib.sample import morris as morris_s
    from SALib.sample import sobol as sobol_s
    problem = {"num_vars": len(NAMES), "names": NAMES, "bounds": [PARAMS[k][:2] for k in NAMES]}
    cs = Cases(city, mode)
    nominal = cs.evaluate(np.array([[1.0] * len(NAMES)]))[0]
    res = {"city": city, "mode": mode, "n_cases": len(cs.cases), "params": PARAMS,
           "nominal": {"D_fast": nominal[:, 0].tolist(), "saving": nominal[:, 1].tolist()}}
    t0 = time.time()
    # Morris
    X = morris_s.sample(problem, N=30, num_levels=4, seed=1)
    Y = cs.evaluate(X)
    res["morris"] = {}
    for j, name in enumerate(("log_D_fast", "saving")):
        mu, sig = [], []
        for c in range(len(cs.cases)):
            y = np.log(Y[:, c, 0]) if j == 0 else Y[:, c, 1]
            a = morris_a.analyze(problem, X, y, num_levels=4, seed=1)
            mu.append(a["mu_star"]); sig.append(a["sigma"])
        res["morris"][name] = {"mu_star_mean": np.mean(mu, 0).tolist(), "sigma_mean": np.mean(sig, 0).tolist()}
    print("morris done", time.time() - t0, flush=True)
    # Sobol on the pooled outputs (case-averaged log dose and mean saving)
    X = sobol_s.sample(problem, 128, calc_second_order=False, seed=2)
    Y = cs.evaluate(X)
    res["sobol"] = {}
    for j, name in enumerate(("log_D_fast", "saving")):
        y = np.log(Y[:, :, 0]).mean(1) if j == 0 else Y[:, :, 1].mean(1)
        a = sobol_a.analyze(problem, y, calc_second_order=False, seed=2)
        res["sobol"][name] = {"S1": a["S1"].tolist(), "S1_conf": a["S1_conf"].tolist(),
                              "ST": a["ST"].tolist(), "ST_conf": a["ST_conf"].tolist()}
    print("sobol done", time.time() - t0, flush=True)
    # Monte Carlo uncertainty: uniform over the ranges
    rng = np.random.default_rng(3)
    lo = np.array([PARAMS[k][0] for k in NAMES]); hi = np.array([PARAMS[k][1] for k in NAMES])
    Xmc = lo + (hi - lo) * rng.random((400, len(NAMES)))
    Ymc = cs.evaluate(Xmc)
    res["mc"] = {"D_fast_p05": np.percentile(Ymc[:, :, 0], 5, 0).tolist(),
                 "D_fast_p95": np.percentile(Ymc[:, :, 0], 95, 0).tolist(),
                 "saving_p05": np.percentile(Ymc[:, :, 1], 5, 0).tolist(),
                 "saving_p50": np.percentile(Ymc[:, :, 1], 50, 0).tolist(),
                 "saving_p95": np.percentile(Ymc[:, :, 1], 95, 0).tolist(),
                 "p_saving_positive": (Ymc[:, :, 1] > 0).mean(0).tolist()}
    out = ROOT / "docs" / "revision" / f"sensitivity_{city}_{mode}.json"
    out.write_text(json.dumps(res))
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
