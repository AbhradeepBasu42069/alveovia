"""Why the live session (28 %) and the harness (15.1 %) differed on India Gate -> Nehru Place.

Runs the service's route simulation for the healthy two-wheeler on the
archived fields of 15 Sep 2026, 08:00 IST, with
  * the destination geocoded in the live session,
  * the destination used by the harness (about 240 m away), and
  * eight destinations on a 200-m ring around the harness destination,
under the submitted and the revised model. Reports the OSRM alternative's
dose change and whether the deployed rule recommends it.

    python scripts/revision/destination_perturbation.py
Writes docs/revision/destination_perturbation.json
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ORIGIN = (28.6129332, 77.2294928)
DEST_SESSION = (28.5492574, 77.2529526)
DEST_HARNESS = (28.5494, 77.251)


def ring(c, r_m=200.0, n=8):
    out = []
    for k in range(n):
        a = 2 * math.pi * k / n
        dlat = r_m * math.cos(a) / 111_195.0
        dlon = r_m * math.sin(a) / (111_195.0 * math.cos(math.radians(c[0])))
        out.append((round(c[0] + dlat, 6), round(c[1] + dlon, 6)))
    return out


async def run_all(variant):
    import run_harness_archived as RH  # noqa: F401  (sets SIM date helpers)
    from pneuma import service_route
    from pneuma.model_options import SUBMITTED, configure
    import run_paper_experiments as H
    configure(**({} if variant == "revised" else SUBMITTED))
    service_route.SIM_DAY = RH.SIM
    H.date = RH._Date
    dests = [("session", DEST_SESSION), ("harness", DEST_HARNESS)] + [(f"ring{k}", d) for k, d in enumerate(ring(DEST_HARNESS))]
    rows = []
    for name, d in dests:
        r = await H.run_twin(ORIGIN, d, H.subject_in(), "two_wheeler", find_alternative=True)
        rows.append({"dest": name, "lat": d[0], "lon": d[1], "distance_km": r["distance_km"],
                     "duration_min": r["duration_min"], "deposited_ug": r["deposited_pm25_ug"],
                     "alt_reduction_pct": r.get("alt_dose_reduction_pct"), "alt_delta_min": r.get("alt_duration_delta_min"),
                     "comparison": r.get("alt_comparison_type"), "recommendation": r.get("recommendation")})
        print(variant, rows[-1], flush=True)
        await asyncio.sleep(0.5)
    return rows


def main():
    out = {v: asyncio.run(run_all(v)) for v in ("submitted", "revised")}
    (ROOT / "docs" / "revision" / "destination_perturbation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
