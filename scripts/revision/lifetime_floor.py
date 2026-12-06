"""Lifetime PM2.5 seed and Chronic Burden Index with and without the urban floor (R1.1).

Seeds are the past-year (15 Sep 2025 - 14 Sep 2026) means of hourly CAMS PM2.5
at the 0.25-degree points the service snaps to, computed three ways:
raw, with the submitted 35 ug/m3 hourly floor, and with the monitor-fitted
bias correction (revised model). CBI is evaluated for the subjects reported
in the paper.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from pneuma.model_options import correct_regional  # noqa: E402
from pneuma.physiology.constants import PHENOTYPES  # noqa: E402
from pneuma.physiology.ventilation import Subject  # noqa: E402
from pneuma.twin.engine import LungTwinEngine  # noqa: E402
from pneuma.twin.state import TwinState, seed_lifetime_burden  # noqa: E402

DATA = ROOT / "data_revision"
POINTS = {"delhi": "snap_28.50_77.25", "vellore": "snap_13.00_79.25"}
SUBJECTS = {"healthy_28": Subject(age_years=28), "child_10": Subject(age_years=10, height_m=1.38, weight_kg=32),
            "copd_67": Subject(age_years=67, phenotype="copd")}


def cbi(subject: Subject, lifetime: float) -> float:
    ph = PHENOTYPES[subject.phenotype]
    st = seed_lifetime_burden(TwinState(timestamp=datetime(2026, 9, 15, tzinfo=timezone.utc)),
                              subject.age_years, lifetime, ph.clearance_modifier)
    return LungTwinEngine(subject, initial_state=st).metrics().chronic_burden_index


def main():
    out = {}
    for city, name in POINTS.items():
        z = np.load(DATA / "regional" / f"{name}.npz")
        t = z["time"]
        m = (t >= np.datetime64("2025-09-15T00:00")) & (t < np.datetime64("2026-09-15T00:00"))
        v = z["pm2_5"][m]
        v = v[np.isfinite(v)]
        pt = (float(z["lat"]), float(z["lon"]))
        seeds = {"raw": float(v.mean()), "floor_35": float(np.maximum(v, 35.0).mean()),
                 "bias_corrected": float(np.mean([correct_regional({"pm2_5": float(x)}, pt)["pm2_5"] for x in v]))}
        out[city] = {"hours": int(v.size), "seeds": seeds,
                     "cbi": {s: {k: cbi(subj, x) for k, x in seeds.items()} for s, subj in SUBJECTS.items()}}
        print(city, {k: round(x, 1) for k, x in seeds.items()},
              {s: {k: round(c, 1) for k, c in d.items()} for s, d in out[city]["cbi"].items()}, flush=True)
    for k in ("raw", "floor_35", "bias_corrected"):
        out.setdefault("contrast", {})[k] = out["delhi"]["seeds"][k] / out["vellore"]["seeds"][k]
    print("Delhi/Vellore seed ratio", {k: round(x, 2) for k, x in out["contrast"].items()})
    (ROOT / "docs" / "revision" / "lifetime_floor.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
