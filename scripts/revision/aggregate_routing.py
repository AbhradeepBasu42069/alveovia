"""Aggregate the network-wide route study (routing_study.py outputs).

For each city x mode x variant, over all OD pairs x study day-hours:

  * reroute frequency: share of trips whose dose-optimal route (exact Dijkstra
    on W(e)), equal-weight dose+time route, or submitted candidate-set rule
    saves more than delta = 3 % of the fastest-route dose;
  * distributions (median, IQR, p90) of the saving and the extra travel time
    among rerouted trips;
  * baselines: dose of the concentration-minimising (conc x length) and
    exposure-minimising (breathed conc x time) routes relative to the
    dose-optimal route, and how often they disagree with it;
  * the share of the exact attainable saving recovered by the candidate set;
  * breakdown by season (winter = Dec-Feb plus the high-PM November day) and
    by departure hour.

Writes docs/revision/network_study.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "data_revision" / "routing"
DELTA = 0.03
T, L, D, E, C = range(5)


def q(x, ps=(10, 25, 50, 75, 90)):
    x = np.asarray(x, float)
    if x.size == 0:
        return {f"p{p}": None for p in ps}
    return {f"p{p}": float(np.percentile(x, p)) for p in ps}


def load(city, mode, variant):
    f = RT / f"{city}_{mode}_{variant}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    R = d["rows"]
    arr = {k: np.array([r[k] for r in R]) for k in ("time", "conc", "exposure", "dose", "dose_l1", "cand_best")}
    arr["od"] = np.array([r["od"] for r in R])
    arr["k"] = np.array([r["k"] for r in R])
    arr["dist"] = np.array([r["dist"] for r in R])
    for o in ("time", "conc", "exposure", "dose_l1"):
        arr[f"ov_{o}"] = np.array([r[f"overlap_{o}"] for r in R])
    arr["days"] = d["days"]
    arr["hours"] = d["hours"]
    return arr


def is_winter(day: str) -> bool:
    m = int(day[5:7])
    return m in (12, 1, 2) or day == "2026-11-12"


def summarise(a, mask=None):
    m = np.ones(a["od"].size, bool) if mask is None else mask
    Df = a["time"][m, D]
    Tf = a["time"][m, T]
    out = {"n_trips": int(m.sum()), "n_od": int(np.unique(a["od"][m]).size),
           "D_fast": q(Df), "T_fast_min": q(Tf)}
    for rule in ("dose", "dose_l1", "cand_best"):
        S = 1 - a[rule][m, D] / Df
        dT = a[rule][m, T] - Tf
        rr = S > DELTA
        out[rule] = {"reroute_frac": float(rr.mean()), "saving_all": q(S), "saving_rerouted": q(S[rr]),
                     "extra_min_rerouted": q(dT[rr]), "extra_rel_rerouted": q((dT / Tf)[rr]),
                     "mean_saving_all": float(S.mean()),
                     "mean_saving_if_followed": float(np.where(rr, S, 0).mean())}
    Dd = a["dose"][m, D]
    for base in ("conc", "exposure", "time"):
        pen = a[base][m, D] / Dd - 1
        out[f"{base}_vs_dose"] = {"dose_penalty": q(pen), "mean_penalty": float(pen.mean()),
                                  "frac_penalty_gt_delta": float((pen > DELTA).mean()),
                                  "frac_route_differs": float((a[f"ov_{base}"][m] < 0.95).mean())}
        # saving of the baseline route relative to the fastest route
        sb = 1 - a[base][m, D] / Df
        out[f"{base}_vs_dose"]["saving_vs_fastest"] = q(sb)
        out[f"{base}_vs_dose"]["frac_increases_dose"] = float((sb < -1e-9).mean())
    S_opt = 1 - Dd / Df
    S_cand = 1 - a["cand_best"][m, D] / Df
    big = S_opt > DELTA
    out["cand_vs_exact"] = {"captured_share": q(S_cand[big] / S_opt[big]),
                            "frac_missed": float(((S_cand <= DELTA) & big).mean() / max(big.mean(), 1e-12)),
                            "frac_exact_reroute": float(big.mean()), "frac_cand_reroute": float((S_cand > DELTA).mean())}
    # per-OD: fraction of day-hours with a >delta saving
    ods = np.unique(a["od"][m])
    per_od = np.array([(S_opt[a["od"][m] == o] > DELTA).mean() for o in ods])
    out["per_od_reroute_frac"] = {"never": float((per_od == 0).mean()), "always": float((per_od == 1).mean()),
                                  "dist": q(per_od)}
    return out


def main():
    res = {}
    for city in ("delhi", "vellore"):
        for mode in ("walking", "two_wheeler", "auto"):
            for variant in ("revised", "floor", "nores", "raw", "rawfloor"):
                a = load(city, mode, variant)
                if a is None:
                    continue
                key = f"{city}_{mode}_{variant}"
                days, hours = a["days"], a["hours"]
                day_of = np.array([days[k] for k in a["k"]])  # days/hours are stored per day-hour index
                hour_of = np.array([hours[k] for k in a["k"]])
                win = np.array([is_winter(d) for d in day_of])
                r = {"all": summarise(a), "winter": summarise(a, win), "other": summarise(a, ~win),
                     "by_hour": {int(h): summarise(a, hour_of == h) for h in sorted(set(hours))}}
                res[key] = r
                s = r["all"]
                print(f"{key:32s} n={s['n_trips']:6d} reroute dose {s['dose']['reroute_frac']:.3f} "
                      f"l1 {s['dose_l1']['reroute_frac']:.3f} cand {s['cand_best']['reroute_frac']:.3f} | "
                      f"saving med {s['dose']['saving_rerouted']['p50']} extra {s['dose']['extra_min_rerouted']['p50']} | "
                      f"conc pen med {s['conc_vs_dose']['dose_penalty']['p50']:.3f} >d {s['conc_vs_dose']['frac_penalty_gt_delta']:.3f} "
                      f"exp pen>d {s['exposure_vs_dose']['frac_penalty_gt_delta']:.3f}", flush=True)
    (ROOT / "docs" / "revision" / "network_study.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
