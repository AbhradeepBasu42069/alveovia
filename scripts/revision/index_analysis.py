"""Response lag of the twin and the effect of a dose-reducing detour on LBI, CBI and RRI.

(1) Lag: a single 30-min two-wheeler commute deposit (no lifetime seed); the
    inflammation response is integrated hourly for 7 days and expressed as the
    share of its time integral falling on lag days 0, 1, 2, 3 and >=4, the
    quantity that distributed-lag epidemiology estimates.
(2) Detour: a healthy 28-year-old Delhi resident (lifetime seed from the
    bias-corrected past-year CAMS mean) commutes twice a day on every day of
    the study year, either on the fastest route or on a route that deposits
    (1 - s) times as much, for s = 5, 15 and 30 %. Outside the commute the
    subject is at home (naturally ventilated, sitting). Indices are reported
    as annual means and at year end.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pneuma.model_options import correct_regional  # noqa: E402
from pneuma.physiology.constants import MICRO_ENVIRONMENTS, PHENOTYPES  # noqa: E402
from pneuma.physiology.deposition import compute_deposition  # noqa: E402
from pneuma.physiology.ventilation import Subject, ventilation_for_activity  # noqa: E402
from pneuma.twin.engine import DepositionInput, LungTwinEngine  # noqa: E402
from pneuma.twin.state import StateIndex, TwinState, seed_lifetime_burden  # noqa: E402

DATA = ROOT / "data_revision"
T0 = datetime(2025, 12, 1, tzinfo=timezone.utc)


def regional_fracs(subject, activity, source="traffic", rh=0.7):
    v = ventilation_for_activity(activity, subject)
    d = compute_deposition(0.6, 2.0, v, subject, source, rh)
    return v.minute_ventilation_l_min / 1000.0, dict(d.regional), d.total


def lag_analysis():
    out = {}
    s = Subject(age_years=28, weight_kg=68, height_m=1.74)
    ve, fr, _ = regional_fracs(s, "motorbike")
    conc, minutes = 120.0, 30.0  # breathed PM2.5 on a Delhi commute (ug/m3), 30 min
    episode = minutes / 1440.0
    rate = {r: conc * ve * minutes * f / episode for r, f in fr.items()}
    for ph in ("healthy", "moderate_asthma", "copd"):
        e = LungTwinEngine(Subject(age_years=28, weight_kg=68, height_m=1.74, phenotype=ph), start_time=T0)
        e.advance(DepositionInput(episode, rate, source_mix={"traffic": 1.0}))
        series = []
        for h in range(7 * 24):
            e.advance(DepositionInput(1 / 24, {}, source_mix={"traffic": 1.0}))
            series.append(e.state.inflammation)
        x = np.array(series)
        area = x.sum()
        shares = [x[d * 24:(d + 1) * 24].sum() / area for d in range(4)] + [x[96:].sum() / area]
        out[ph] = {"peak_hour": int(np.argmax(x) + 1), "peak": float(x.max()),
                   "lag_share_0_1_2_3_4plus": [float(v) for v in shares], "hourly": x.tolist()}
        print(ph, "peak at", out[ph]["peak_hour"], "h; lag shares", [round(v, 2) for v in shares], flush=True)
    return out


def detour_analysis():
    z = np.load(DATA / "regional" / "delhi_g11.npz")
    pt = (float(z["lat"]), float(z["lon"]))
    hourly = np.array([correct_regional({"pm2_5": float(v)}, pt)["pm2_5"] for v in z["pm2_5"]])
    days = hourly.size // 24
    daily = hourly[: days * 24].reshape(days, 24)
    s = Subject(age_years=28, weight_kg=68, height_m=1.74)
    ph = PHENOTYPES[s.phenotype]
    seed = 83.4  # bias-corrected past-year mean at the Delhi origins (lifetime_floor.py)
    ve_c, fr_c, _ = regional_fracs(s, "motorbike")
    ve_h, fr_h, _ = regional_fracs(s, "sitting", "secondary_photochemical", 0.6)
    home = MICRO_ENVIRONMENTS["home"]
    commute_min = 30.0  # one way, two-wheeler
    prox = 2.5  # motorbike in-plume factor (Table 3)
    results = {}
    # share of the daily deposited mass that comes from the two commutes (no rerouting)
    dep_commute = dep_total = 0.0
    for d in range(days):
        c = daily[d]
        home_c = c.mean() * home.factors["pm2_5"] + home.indoor_source["pm2_5"]
        dc = (c[2] + c[12]) * prox * commute_min * ve_c * sum(fr_c.values())
        dh = home_c * (1440.0 - 2 * commute_min) * ve_h * sum(fr_h.values())
        dep_commute += dc; dep_total += dc + dh
    results["commute_share_of_annual"] = dep_commute / dep_total
    print("commute share", round(dep_commute / dep_total, 3), flush=True)
    for saving in (0.0, 0.05, 0.15, 0.30):
        st = seed_lifetime_burden(TwinState(timestamp=T0), s.age_years, seed, ph.clearance_modifier)
        e = LungTwinEngine(s, initial_state=st, start_time=T0)
        lbi, cbi, rri = [], [], []
        for d in range(days):
            c = daily[d]
            am, pm = c[2], c[12]  # 08:00 and 18:00 IST ~ 02:30 and 12:30 UTC
            home_c = c.mean() * home.factors["pm2_5"] + home.indoor_source["pm2_5"]
            for conc, mins, ve, fr, mix in (
                    (am * prox * (1 - saving), commute_min, ve_c, fr_c, {"traffic": 1.0}),
                    (home_c, 540.0, ve_h, fr_h, {"secondary_photochemical": 0.5, "traffic": 0.5}),
                    (pm * prox * (1 - saving), commute_min, ve_c, fr_c, {"traffic": 1.0}),
                    (home_c, 1440.0 - 540.0 - 2 * commute_min, ve_h, fr_h,
                     {"secondary_photochemical": 0.5, "traffic": 0.5})):
                dur = mins / 1440.0
                e.advance(DepositionInput(dur, {r: conc * ve * mins * f / dur for r, f in fr.items()}, source_mix=mix))
            m = e.metrics()
            lbi.append(m.lung_burden_index); cbi.append(m.chronic_burden_index); rri.append(m.respiratory_risk_index)
        results[f"{int(saving * 100)}pct"] = {"lbi_mean": float(np.mean(lbi)), "cbi_mean": float(np.mean(cbi)),
                                             "rri_mean": float(np.mean(rri)), "lbi_end": lbi[-1],
                                             "cbi_end": cbi[-1], "rri_end": rri[-1],
                                             "lbi_p95": float(np.percentile(lbi, 95))}
        print(saving, {k: round(v, 2) for k, v in results[f"{int(saving * 100)}pct"].items()}, flush=True)
    return results


def main():
    out = {"lag": lag_analysis(), "detour": detour_analysis()}
    (ROOT / "docs" / "revision" / "index_analysis.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
