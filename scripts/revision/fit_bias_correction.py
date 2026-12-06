"""Evaluate the regional field against regulatory monitors and fit the CAMS bias correction.

For every monitor-hour of the study year (1 Dec 2025 - 30 Nov 2026):
  raw      CAMS PM2.5/PM10 at the monitor (Open-Meteo archive)
  floor    submitted model: raw with the hourly 35/55 ug/m3 urban floors
  ds       raw CAMS downscaled to the monitor by the line-source model
  bc       bias-corrected CAMS, ln C = a + b ln C_cams
  bc_ds    revised model: bias-corrected CAMS downscaled to the monitor

The correction is fitted through the downscaling chain (the monitor already
contains its local traffic increment, so fitting raw CAMS alone would double
count it). Skill is reported out of sample: blocked by week (odd/even ISO
weeks) and, in Delhi, leave-one-station-out.

    python scripts/revision/fit_bias_correction.py
Writes backend/data/cams_bias_correction.json and docs/revision/monitor_validation.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernel as K  # noqa: E402
from pneuma.data.vellore_roads import _load_network  # noqa: E402
from pneuma.model_options import configure  # noqa: E402

DATA = ROOT / "data_revision"
OUTDOC = ROOT / "docs" / "revision"
#: Vellore has no regulatory monitor; the nearest (Chittoor, 32 km, outside the
#: road box) supports a mean scaling only, so the slope is fixed at 1 there
#: (run with --loglinear-vellore for the fitted-slope sensitivity case).
FIXED_SLOPE = {"vellore": None if "--loglinear-vellore" in sys.argv else 1.0}
REGIONS = {"delhi": [28.40, 76.85, 28.90, 77.45], "vellore": [12.60, 78.80, 13.40, 79.50]}


def monitor_hourly(sid: int, t0: np.datetime64, n: int) -> dict[str, np.ndarray]:
    """Hourly UTC means; timestamps are interval ends in IST."""
    acc = {p: (np.zeros(n), np.zeros(n)) for p in ("pm25", "pm10")}
    with open(DATA / "monitors" / f"{sid}.csv") as f:
        for row in csv.DictReader(f):
            try:
                v = float(row["value"])
            except ValueError:
                continue
            if not (0 < v < 1500):
                continue
            t = datetime.fromisoformat(row["datetime"]).astimezone(timezone.utc) - timedelta(minutes=1)
            i = int((np.datetime64(t.replace(tzinfo=None), "h") - t0).astype(int))
            if 0 <= i < n:
                s, c = acc[row["parameter"]]
                s[i] += v
                c[i] += 1
    out = {}
    for p, (s, c) in acc.items():
        x = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        # stuck-sensor screen: identical value for >= 6 consecutive hours
        same = np.r_[False, np.diff(x) == 0]
        run = np.zeros(n, int)
        for i in range(1, n):
            run[i] = run[i - 1] + 1 if same[i] else 0
        bad = run >= 5
        for i in np.flatnonzero(bad):
            x[max(0, i - 5):i + 1] = np.nan
        out[p] = x
    return out


def stats(obs, mod, daily=True):
    """Hourly statistics, plus the same on daily means (days with >= 18 valid hours)."""
    out = _stats(obs, mod)
    if out and daily and obs.size % 24 == 0:
        o = obs.reshape(-1, 24); p = np.where(np.isfinite(obs), mod, np.nan).reshape(-1, 24)
        ok = np.isfinite(o).sum(1) >= 18
        od = np.where(ok, np.nanmean(np.where(np.isfinite(o), o, np.nan), 1), np.nan)
        pd = np.where(ok, np.nanmean(p, 1), np.nan)
        out["daily"] = _stats(od, pd)
    return out


def _stats(obs, mod):
    m = np.isfinite(obs) & np.isfinite(mod)
    o, p = obs[m], mod[m]
    if o.size < 10:
        return None
    return {"n": int(o.size), "mean_obs": float(o.mean()), "mean_mod": float(p.mean()),
            "bias": float((p - o).mean()), "nmb_pct": float(100 * (p - o).sum() / o.sum()),
            "rmse": float(np.sqrt(((p - o) ** 2).mean())), "r": float(np.corrcoef(o, p)[0, 1]),
            "fac2_pct": float(100 * np.mean((p / o >= 0.5) & (p / o <= 2.0)))}


class Chain:
    """Revised downscaling at each monitor-hour in closed form.

    With floors off, the kernel output for background B is
        G * (B - 0.65 min(tr, s B) + tr + CI),
    where tr (line-source increment), CI (canyon + industrial) and G
    (vegetation x road-dust x spatial multipliers) do not depend on B. Three
    kernel evaluations per monitor-hour recover them exactly, after which any
    corrected background is evaluated without re-running the kernel.
    """

    SHARE = {"pm2_5": 0.22, "pm10": 0.25}

    def __init__(self, stations, reg, net_by_city):
        from pneuma.model_options import SUBMITTED
        self.parts = {"pm2_5": [], "pm10": []}
        self.submitted = {"pm2_5": [], "pm10": []}
        n_t = reg[0]["time"].size
        hours = ((reg[0]["time"].astype("datetime64[h]").astype(int) + 6) % 24).astype(int)  # IST, hour midpoint
        B = 1e4
        for st, r in zip(stations, reg):
            pts = [(st["lat"], st["lon"])]
            regd = {k: r[k] for k in K.REG_KEYS if k in r}
            regd.update(no2=r["nitrogen_dioxide"], o3=r["ozone"], co=r["carbon_monoxide"], so2=r["sulphur_dioxide"])
            configure(**SUBMITTED)
            rc = K.build_receptors(net_by_city[st["city"]], pts).repeat(n_t)
            sub = K.local_concentrations(rc, regd, hours)
            configure(bias_correction=False)
            rc = K.build_receptors(net_by_city[st["city"]], pts).repeat(n_t)
            for pol in ("pm2_5", "pm10"):
                outs = []
                for base in (0.0, B, 2 * B):
                    d = dict(regd); d[pol] = np.full(n_t, base)
                    outs.append(K.local_concentrations(rc, d, hours)[pol])
                G = (outs[2] - outs[1]) / B
                tr = (B - (outs[1] - outs[0]) / G) / 0.65
                CI = outs[0] / G - tr
                self.parts[pol].append((G, tr, CI))
                self.submitted[pol].append(sub[pol])

    def ds(self, pol, j, base):
        G, tr, CI = self.parts[pol][j]
        return np.maximum(0.0, G * (base - 0.65 * np.minimum(tr, self.SHARE[pol] * base) + tr + CI))


def main() -> None:
    stations = json.loads((DATA / "monitors" / "stations.json").read_text())
    for st in stations:
        st.setdefault("city", "delhi")
        if st["city"] == "vellore_region":
            st["city"] = "vellore"
    reg = [dict(np.load(DATA / "regional" / f"st{st['id']}.npz")) for st in stations]
    t0 = reg[0]["time"][0].astype("datetime64[h]")
    n = reg[0]["time"].size
    obs = [monitor_hourly(st["id"], t0, n) for st in stations]
    nets = {c: _load_network(DATA / "roads" / f"{c}_all_roads.json") for c in ("delhi", "vellore")}
    chain = Chain(stations, reg, nets)
    week = ((reg[0]["time"].astype("datetime64[D]").astype(int) + 3) // 7) % 2  # alternating weeks
    month = (reg[0]["time"].astype("datetime64[M]").astype(int) % 12) + 1

    results, coefs = {}, {"regions": []}
    for city in ("delhi", "vellore"):
        idx = [j for j, st in enumerate(stations) if st["city"] == city]
        cfg = {"bbox": REGIONS[city]}
        for pol, okey in (("pm2_5", "pm25"), ("pm10", "pm10")):
            cams = [reg[j][pol] for j in idx]
            ob = [obs[j][okey] for j in idx]

            def fit(mask_fn, members):
                def resid(ab):
                    out = []
                    for k, j in enumerate(idx):
                        if j not in members:
                            continue
                        m = mask_fn(k) & np.isfinite(ob[k]) & np.isfinite(cams[k]) & (ob[k] > 0)
                        base = np.exp(ab[0] + ab[1] * np.log(np.maximum(cams[k], 1.0)))
                        mod = chain.ds(pol, j, base)[m]
                        out.append(np.log(np.maximum(mod, 1.0)) - np.log(ob[k][m]))
                    return np.concatenate(out)
                if FIXED_SLOPE.get(city) is not None:
                    ab = np.array([0.0, FIXED_SLOPE[city]])
                else:
                    ab = least_squares(resid, x0=[0.0, 0.8], bounds=([-10.0, 0.0], [10.0, 1.2])).x
                # ratio-of-means (smearing) adjustment: the log fit is median-unbiased;
                # shift the intercept so the training-period mean is unbiased
                num = den = 0.0
                for k, j in enumerate(idx):
                    if j not in members:
                        continue
                    m = mask_fn(k) & np.isfinite(ob[k]) & np.isfinite(cams[k]) & (ob[k] > 0)
                    for _ in range(1):
                        base = np.exp(ab[0] + ab[1] * np.log(np.maximum(cams[k], 1.0)))
                        num += ob[k][m].sum(); den += chain.ds(pol, j, base)[m].sum()
                # downscaling is affine in the background, so iterate the scalar shift
                for _ in range(20):
                    num = den = 0.0
                    for k, j in enumerate(idx):
                        if j not in members:
                            continue
                        m = mask_fn(k) & np.isfinite(ob[k]) & np.isfinite(cams[k]) & (ob[k] > 0)
                        base = np.exp(ab[0] + ab[1] * np.log(np.maximum(cams[k], 1.0)))
                        num += ob[k][m].sum(); den += chain.ds(pol, j, base)[m].sum()
                    ab[0] += np.log(num / den)
                return ab

            def predict(ab, k, j):
                base = np.exp(ab[0] + ab[1] * np.log(np.maximum(cams[k], 1.0)))
                return base, chain.ds(pol, j, base)

            variants = defaultdict(lambda: ([], []))

            def add(name, o, p):
                variants[name][0].append(o)
                variants[name][1].append(p)

            # out-of-sample: alternate weeks
            for test_w in (0, 1):
                ab = fit(lambda k: week != test_w, set(idx))
                for k, j in enumerate(idx):
                    m = week == test_w
                    o = np.where(m, ob[k], np.nan)
                    raw = cams[k]
                    floor = np.maximum(raw, 35.0 if pol == "pm2_5" else 55.0)
                    if pol == "pm10":
                        floor = np.maximum(floor, np.maximum(reg[j]["pm2_5"], 35.0) * 1.4 + 6.0)
                    base, bcds = predict(ab, k, j)
                    add("raw", o, raw); add("floor", o, floor); add("ds", o, chain.ds(pol, j, raw))
                    add("submitted_chain", o, chain.submitted[pol][j])
                    add("bc", o, base); add("bc_ds", o, bcds)
            res = {name: stats(np.concatenate(o), np.concatenate(p)) for name, (o, p) in variants.items()}
            # leave-one-station-out (Delhi)
            if len(idx) > 2:
                lo_o, lo_p = [], []
                for k, j in enumerate(idx):
                    ab = fit(lambda kk: np.ones(n, bool), set(idx) - {j})
                    lo_o.append(ob[k]); lo_p.append(predict(ab, k, j)[1])
                res["bc_ds_loso"] = stats(np.concatenate(lo_o), np.concatenate(lo_p))
            # by season, out-of-sample bc_ds vs raw
            seasons = {"winter_DJF": (12, 1, 2), "premonsoon_MAM": (3, 4, 5), "monsoon_JJAS": (6, 7, 8, 9),
                       "postmonsoon_ON": (10, 11)}
            res["season"] = {}
            for sname, mons in seasons.items():
                ms = np.isin(month, mons)
                res["season"][sname] = {
                    v: stats(np.concatenate([np.where(ms, x, np.nan) for x in variants[v][0]]),
                             np.concatenate(variants[v][1])) for v in ("raw", "floor", "submitted_chain", "bc_ds")}
            ab_all = fit(lambda k: np.ones(n, bool), set(idx))
            cfg[pol] = {"a": float(ab_all[0]), "b": float(ab_all[1])}
            res["coefficients_all_data"] = cfg[pol]
            results[f"{city}_{pol}"] = res
            for k, v in res.items():
                if k in ("season", "coefficients_all_data") or not v:
                    continue
                print(f"{city} {pol} {k:16s} hourly bias {v['bias']:7.1f} NMB {v['nmb_pct']:6.1f}% RMSE {v['rmse']:6.1f} "
                      f"r {v['r']:.2f} | daily NMB {v['daily']['nmb_pct']:6.1f}% RMSE {v['daily']['rmse']:6.1f} "
                      f"r {v['daily']['r']:.2f}", flush=True)
            print(city, pol, cfg[pol], flush=True)
        coefs["regions"].append(cfg)
    coefs["fitted_on"] = "OpenAQ archive of CPCB/DPCC/IMD/IITM/UPPCB/HSPCB/APPCB hourly PM, 2025-12-01..2026-11-30"
    coefs["form"] = "ln C = a + b ln C_cams, fitted through the line-source downscaling at the monitor sites"
    tag = "_loglinear_vellore" if "--loglinear-vellore" in sys.argv else ""
    if not tag:
        (ROOT / "backend" / "data" / "cams_bias_correction.json").write_text(json.dumps(coefs, indent=1))
    OUTDOC.mkdir(parents=True, exist_ok=True)
    (OUTDOC / f"monitor_validation{tag}.json").write_text(json.dumps(
        {"stations": stations, "results": results}, indent=1))


if __name__ == "__main__":
    main()
