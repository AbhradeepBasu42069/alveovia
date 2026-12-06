"""Identical-twin test of the EnKF that assimilates home spirometry into the lung twin.

A synthetic "true" subject (two 30-min two-wheeler commutes a day, the trips
the router would compute, and the rest of the day at home and work with an
indoor/outdoor ratio of 0.6 and an indoor source of 4 ug/m3, as in Section V-G)
with an unknown inflammatory sensitivity theta and
an unknown personal FEV1 offset b breathes the bias-corrected Delhi CAMS
PM2.5 of 1 Dec 2025 - 28 Feb 2026 (90 winter days). One FEV1 reading a day
(sigma = 100 mL, home spirometer) is assimilated by a 40-member ensemble
whose prior knows only the declared phenotype: theta ~ theta_ph * logN(0, 0.4),
b ~ N(0, 400 mL). The true theta deviates from the phenotype value by a
factor 0.7, 1.0 or 1.4 (personal variation within a phenotype).
The open-loop ensemble (same prior, no assimilation) is the reference.

    python scripts/revision/da_identical_twin.py
Writes docs/revision/da_identical_twin.json
"""
from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pneuma.model_options import correct_regional  # noqa: E402
from pneuma.physiology.constants import MICRO_ENVIRONMENTS  # noqa: E402
from pneuma.physiology.deposition import compute_deposition  # noqa: E402
from pneuma.physiology.ventilation import Subject, ventilation_for_activity  # noqa: E402
from pneuma.twin.assimilation import EnsembleTwin  # noqa: E402
from pneuma.twin.engine import ACUTE_FEV1_DECREMENT_ML_PER_AU, DepositionInput, LungTwinEngine  # noqa: E402
from pneuma.twin.state import StateIndex, TwinState, seed_lifetime_burden  # noqa: E402

DATA = ROOT / "data_revision"
TRIP_MIN = 30.0
IN_PLUME = 2.5
SIGMA_ML = 100.0
INPUT = sys.argv[1] if len(sys.argv) > 1 else "day"  # "day" or "commute"
QUICK = len(sys.argv) > 2  # test subset
N_DAYS = 90


def daily_inputs():
    """Daily twin input = the two commutes the router computes (as in the service).

    The twin is advanced by routed trips, not by 24-h ambient exposure: two
    30-min two-wheeler trips a day departing 08:00 and 18:00 IST (02:30 and
    12:30 UTC) at the bias-corrected regional PM2.5 times the two-wheeler
    in-plume factor (Table 3).
    """
    z = np.load(DATA / "regional" / "delhi_g11.npz")
    pm = z["pm2_5"][: N_DAYS * 24].reshape(N_DAYS, 24)
    lat, lon = float(z["lat"]), float(z["lon"])
    pm = np.array([[correct_regional({"pm2_5": v}, (lat, lon))["pm2_5"] for v in row] for row in pm])
    c = 0.5 * (pm[:, 2:4].mean(1) + pm[:, 12:14].mean(1))  # regional PM2.5 at the two departures
    s = Subject()
    vent = ventilation_for_activity("motorbike", s)
    frac = dict(compute_deposition(0.6, 2.0, vent, s, "traffic", 0.6).regional)
    vol_m3 = 2 * TRIP_MIN * vent.minute_ventilation_l_min / 1000.0
    rest = ventilation_for_activity("sitting", s)
    frac_h = dict(compute_deposition(0.6, 2.0, rest, s, "secondary_photochemical", 0.6).regional)
    vol_h = (1440.0 - 2 * TRIP_MIN) * rest.minute_ventilation_l_min / 1000.0
    home = MICRO_ENVIRONMENTS["home"]
    out = []
    for ci, day in zip(c, pm):
        trip = {r: ci * IN_PLUME * vol_m3 * f for r, f in frac.items()}
        if INPUT == "commute":
            out.append(DepositionInput(1.0, trip, source_mix={"traffic": 0.6, "secondary_photochemical": 0.4}))
            continue
        hc = day.mean() * home.factors["pm2_5"] + home.indoor_source["pm2_5"]
        indoor = {r: hc * vol_h * f for r, f in frac_h.items()}
        mt, mi = sum(trip.values()), sum(indoor.values())
        out.append(DepositionInput(1.0, {r: trip.get(r, 0.0) + indoor.get(r, 0.0) for r in set(trip) | set(indoor)},
                                   source_mix={"traffic": (mt + 0.5 * mi) / (mt + mi),
                                               "secondary_photochemical": 0.5 * mi / (mt + mi)}))
    return c, out


def make_engine(theta: float) -> LungTwinEngine:
    s = Subject()
    st = seed_lifetime_burden(TwinState(timestamp=datetime(2025, 12, 1, tzinfo=timezone.utc)), s.age_years, 90.0)
    e = LungTwinEngine(s, initial_state=st, start_time=datetime(2025, 12, 1, tzinfo=timezone.utc))
    e.phenotype = replace(e.phenotype, sensitivity=theta)
    return e


def experiment(theta_true: float, b_true: float, seed: int, inputs, theta_prior: float = 1.0) -> dict:
    rng = np.random.default_rng(1000 + seed)
    truth = make_engine(theta_true)
    template = make_engine(theta_prior)
    da = EnsembleTwin(template, n_members=40, theta_prior_mean=theta_prior, seed=seed)
    ol = EnsembleTwin(template, n_members=40, theta_prior_mean=theta_prior, seed=seed)
    inf_true, inf_da, inf_ol, th_mean, th_sd = [], [], [], [], []
    for day, inp in enumerate(inputs):
        truth.advance(inp); da.advance(inp); ol.advance(inp)
        y = truth.metrics().fev1_estimated_ml + b_true + rng.normal(0.0, SIGMA_ML)
        da.assimilate_fev1(y, SIGMA_ML, day=day)
        i_idx = StateIndex.response_by_key["inflammation"]
        inf_true.append(float(truth.state.vector[i_idx]))
        inf_da.append(float(np.mean([m.state.vector[i_idx] for m in da.members])))
        inf_ol.append(float(np.mean([m.state.vector[i_idx] for m in ol.members])))
        th_mean.append(float(da.theta.mean())); th_sd.append(float(da.theta.std(ddof=1)))
    it, idd, iol = map(np.array, (inf_true, inf_da, inf_ol))
    last = slice(30, None)
    return {"theta_true": theta_true, "theta_prior": theta_prior, "b_true": b_true, "seed": seed,
            "theta_final_mean": th_mean[-1], "theta_final_sd": th_sd[-1],
            "theta_open_loop_mean": float(ol.theta.mean()),
            "offset_final_mean": float(da.offset.mean()),
            "rmse_inflammation_da": float(np.sqrt(((idd - it)[last] ** 2).mean())),
            "rmse_inflammation_open_loop": float(np.sqrt(((iol - it)[last] ** 2).mean())),
            "theta_trajectory": th_mean, "theta_sd_trajectory": th_sd,
            "inflammation_true": inf_true, "inflammation_da": inf_da, "inflammation_open_loop": inf_ol}


def main():
    c, inputs = daily_inputs()
    runs = []
    phen = {"healthy": 1.0, "mild_asthma": 1.45, "moderate_asthma": 2.1, "copd": 2.4}
    k = 0
    for name, th0 in phen.items():
        if QUICK and name not in ("healthy", "moderate_asthma"):
            continue
        for dev in ((0.7, 1.4) if QUICK else (0.7, 1.0, 1.4)):
            for seed in range(1 if QUICK else 2):
                k += 1
                theta = th0 * dev
                b = float(np.random.default_rng(seed + 10 * k).normal(0, 400))
                r = experiment(theta, b, seed + 10 * k, inputs, theta_prior=th0)
                r["phenotype"] = name; r["deviation"] = dev
                runs.append(r)
                print(f"{name} theta {theta:.2f} (prior {th0}) seed {seed}: est {r['theta_final_mean']:.2f}+-{r['theta_final_sd']:.2f}; "
                      f"RMSE infl DA {r['rmse_inflammation_da']:.3f} vs open loop {r['rmse_inflammation_open_loop']:.3f}",
                      flush=True)
    out = ROOT / "docs" / "revision" / ("da_identical_twin_quick.json" if QUICK else "da_identical_twin.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"daily_pm25": c.tolist(), "sigma_ml": SIGMA_ML, "input": INPUT,
                               "gamma_ml_per_au": ACUTE_FEV1_DECREMENT_ML_PER_AU, "runs": runs}))


if __name__ == "__main__":
    main()
