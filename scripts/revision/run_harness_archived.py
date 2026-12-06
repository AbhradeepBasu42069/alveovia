"""Re-run the submitted experiment harness on the archived fields of 15 Sep 2026.

The submitted numbers came from the live forecast of that morning. This
wrapper runs the same harness (scripts/run_paper_experiments.py) with the
CAMS analysis and forecast-model meteorology archived for that day, so every
number is reproducible, for a chosen model variant:

    revised     revised model (default options)
    floor       revised model with the submitted hourly urban floors
    submitted   submitted options (floors, no bias correction, no time-of-day
                profiles, no bus access legs, 40-road cap)

The CSGK forecast section is skipped (removed from the paper's contributions).

    python scripts/revision/run_harness_archived.py <variant>
"""
from __future__ import annotations

import asyncio
import datetime as _dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "backend"))

SIM = _dt.date(2026, 9, 15)


class _Date(_dt.date):
    @classmethod
    def today(cls):  # noqa: D401
        return SIM


def main(variant: str) -> int:
    from pneuma import service_route
    from pneuma.model_options import SUBMITTED, configure
    opts = {"revised": {}, "floor": {"urban_floor": True}, "submitted": SUBMITTED}[variant]
    configure(**opts)
    service_route.SIM_DAY = SIM

    import run_paper_experiments as H
    H.date = _Date
    H.OUT = ROOT / "docs" / "revision" / f"paper_experiments_{variant}.json"
    real_fetch = H.fetch_environment

    async def archived_fetch(points, past_days=2, forecast_days=5, **kw):
        return await real_fetch(points, start=SIM - _dt.timedelta(days=1), end=SIM + _dt.timedelta(days=1))

    H.fetch_environment = archived_fetch

    # Replay the candidate geometries of the submitted run (public OSRM data
    # change over time), so the variants differ only in the model.
    import json
    from types import SimpleNamespace
    from pneuma.model_options import congestion_factor
    arch = json.loads((ROOT / "docs" / "paper_experiments.json").read_text(encoding="utf-8"))["routing"]

    def corridor(o, d):
        return next(r for r in arch.values() if tuple(r["origin"]) == tuple(o) and tuple(r["destination"]) == tuple(d))

    def free_s(r, cid):
        return 60.0 * next(c for c in r["modes"]["two_wheeler"]["candidates"] if c["id"] == cid)["duration_min"]

    async def archived_routes(o, d, mode, alternatives=True):
        r = corridor(o, d)
        ids = sorted(k for k in r["geometries"] if k.startswith("osrm"))
        return [SimpleNamespace(geometry=[tuple(p) for p in r["geometries"][k]], duration_s=free_s(r, k)) for k in ids]

    async def archived_snap(waypoints, vehicle):
        o, via, d = waypoints
        r = corridor(o, d)
        for t, off in [(0.5, 1.0), (0.5, -1.0), (0.5, 2.0), (0.5, -2.0), (0.3, 1.2), (0.3, -1.2), (0.7, 1.2), (0.7, -1.2)]:
            v = H.offset_point(o, d, t, off)
            if abs(v[0] - via[0]) < 1e-9 and abs(v[1] - via[1]) < 1e-9:
                cid = f"via_{t}_{off:+.1f}"
                if cid not in r["geometries"]:  # dropped as a duplicate in the submitted run
                    return [tuple(p) for p in r["geometries"]["osrm0"]], free_s(r, "osrm0") * congestion_factor(service_route.departure_utc())
                return [tuple(p) for p in r["geometries"][cid]], free_s(r, cid) * congestion_factor(service_route.departure_utc())
        raise KeyError(via)

    H.fetch_route = archived_routes
    H._snap_route = archived_snap

    async def no_forecast(*a, **k):
        return {"skipped": "CSGK forecast removed from the revised paper"}

    H.run_health_forecast = no_forecast
    return asyncio.run(H.main())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
