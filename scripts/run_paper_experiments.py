"""
Experiments for the ALVEOVIA IEEE paper.

Runs in-process against the backend package, so every number comes from the
same code path the FastAPI service executes. Output: docs/paper_experiments.json

    .venv\\Scripts\\python.exe scripts\\run_paper_experiments.py

Sections
--------
routing      candidate enumeration (OSRM alternatives + via-point perturbations),
             dose per candidate per mode, Pareto front, scalarised selection
decomposition  along-route PM2.5 split (regional / traffic / canyon) for the
             fastest and the minimum-dose candidate
modes        five vehicle modes on a short corridor per city (full twin)
matrix       user archetypes (phenotype x mode x anthropometry) per city
phenotypes   eleven phenotypes, fixed corridor and mode
forecast     CSGK 5-day outlook per city
spectrum     personal deposition curves vs the ICRP-66 reference
kinetics     retention and inflammation after a single commute episode
"""
from __future__ import annotations

import asyncio
import json
import math
import statistics
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from pneuma.data.openmeteo import fetch_environment  # noqa: E402
from pneuma.data.osm import fetch_route, haversine_m, resample_polyline  # noqa: E402
from pneuma.data.vellore_roads import roads_for_route  # noqa: E402
from pneuma.forecast.health_forecast import run_health_forecast  # noqa: E402
from pneuma.physiology.constants import PHENOTYPES  # noqa: E402
from pneuma.physiology.deposition import deposition_spectrum  # noqa: E402
from pneuma.physiology.ventilation import Subject, ventilation_for_activity  # noqa: E402
from pneuma.schemas.models import SubjectIn, WaypointIn  # noqa: E402
from pneuma.service_route import (  # noqa: E402
    ROUTE_SAMPLE_POINTS,
    STEP_MINUTES,
    _build_commute_routine,
    _geometries_distinct,
    _mode_duration_s,
    _route_length_km,
    _snap_route,
    departure_utc,
    run_route_simulation,
)
from pneuma.model_options import congestion_factor  # noqa: E402
from pneuma.simulation.exposure import ExposureWalker  # noqa: E402
from pneuma.simulation.routine import expand_routine  # noqa: E402
from pneuma.twin.engine import DepositionInput, LungTwinEngine  # noqa: E402
from pneuma.vellore import VEHICLE_MODES  # noqa: E402

OUT = ROOT / "docs" / "paper_experiments.json"
MODES = ("walking", "two_wheeler", "auto", "car_covered", "bus")

BASE_SUBJECT = dict(age_years=28, sex="male", height_m=1.74, weight_kg=68,
                    phenotype="healthy", fitness=0.5, nasal_breather=True)

ROUTING_ODS = {
    "delhi_indiagate_nehruplace": ("Delhi", "India Gate to Nehru Place", (28.6129, 77.2295), (28.5494, 77.2510)),
    "delhi_karolbagh_lajpatnagar": ("Delhi", "Karol Bagh to Lajpat Nagar", (28.6519, 77.1909), (28.5677, 77.2433)),
    "delhi_rajouri_ito": ("Delhi", "Rajouri Garden to ITO", (28.6415, 77.1209), (28.6280, 77.2410)),
    "delhi_chanakyapuri_mayurvihar": ("Delhi", "Chanakyapuri to Mayur Vihar", (28.5967, 77.1860), (28.6040, 77.2940)),
    "vellore_sathuvachari_katpadi": ("Vellore", "Sathuvachari to Katpadi", (12.9398, 79.1580), (12.9718, 79.1387)),
    "vellore_fort_vit": ("Vellore", "Vellore Fort to VIT", (12.9209, 79.1290), (12.9692, 79.1559)),
    "vellore_katpadi_vit": ("Vellore", "Katpadi Junction to VIT", (12.9718, 79.1387), (12.9692, 79.1559)),
}

SHORT_CORRIDORS = {
    "delhi": ("Delhi", "Lajpat Nagar to Nehru Place", (28.5708, 77.2365), (28.5494, 77.2510)),
    "vellore": ("Vellore", "Katpadi Junction to VIT", (12.9718, 79.1387), (12.9692, 79.1559)),
}

ARCHETYPES = [
    ("A1", "Asthmatic pedestrian", "walking",
     dict(age_years=34, sex="female", height_m=1.60, weight_kg=58, phenotype="moderate_asthma", fitness=0.4)),
    ("A2", "Healthy two-wheeler commuter", "two_wheeler",
     dict(age_years=28, sex="male", height_m=1.74, weight_kg=68, phenotype="healthy", fitness=0.5)),
    ("A3", "Auto-rickshaw passenger, allergic rhinitis", "auto",
     dict(age_years=41, sex="female", height_m=1.58, weight_kg=62, phenotype="allergic_rhinitis", fitness=0.4)),
    ("A4", "Closed-cabin (AC) car commuter", "car_covered",
     dict(age_years=45, sex="male", height_m=1.76, weight_kg=80, phenotype="healthy", fitness=0.4)),
    ("A5", "Older bus passenger with COPD", "bus",
     dict(age_years=67, sex="male", height_m=1.68, weight_kg=70, phenotype="copd", fitness=0.2)),
    ("A6", "Child pillion rider", "two_wheeler",
     dict(age_years=10, sex="male", height_m=1.38, weight_kg=32, phenotype="child", fitness=0.6)),
]


def log(*a):
    print(*a, flush=True)


def subject_in(**kw) -> SubjectIn:
    return SubjectIn(**{**BASE_SUBJECT, "nasal_breather": True, **kw})


def to_subject(s: SubjectIn) -> Subject:
    return Subject(age_years=s.age_years, sex=s.sex, height_m=s.height_m, weight_kg=s.weight_kg,
                   phenotype=s.phenotype, fitness=s.fitness, nasal_breather=s.nasal_breather)


def offset_point(o, d, t, off_km):
    """Point at fraction t along o->d, shifted off_km perpendicular (left positive)."""
    lat0 = math.radians((o[0] + d[0]) / 2)
    dx = (d[1] - o[1]) * 111.32 * math.cos(lat0)
    dy = (d[0] - o[0]) * 111.32
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L, dx / L
    px = dx * t + nx * off_km
    py = dy * t + ny * off_km
    return (o[0] + py / 111.32, o[1] + px / (111.32 * math.cos(lat0)))


def summarise_walk(res) -> dict:
    steps = res.steps
    return {
        "deposited_pm25_ug": float(res.total_deposited_ug.get("pm2_5", 0.0)),
        "inhaled_pm25_ug": float(res.total_inhaled_ug.get("pm2_5", 0.0)),
        "deposited_coarse_ug": float(res.total_deposited_ug.get("pm10", 0.0)),
        "regional_ug": {k: float(v) for k, v in res.regional_deposited_ug.items()},
        "time_weighted_breathed_pm25": float(res.time_weighted_pm25),
        "mean_ambient_pm25": float(np.mean([s.ambient.get("pm2_5", 0.0) for s in steps])) if steps else 0.0,
        "mean_ambient_pm10": float(np.mean([s.ambient.get("pm10", 0.0) for s in steps])) if steps else 0.0,
        "minute_ventilation_l_min": float(steps[0].minute_ventilation_l_min) if steps else 0.0,
        "deposition_fraction_pm25": float(steps[0].deposition_fraction) if steps else 0.0,
        "n_steps": len(steps),
        "air_m3": float(res.total_air_m3),
        "source_breakdown": [{"source": x["source"], "share": float(x["share"])} for x in res.source_breakdown],
    }


def walk_candidate(subject, field, network, samples, geom, osrm_dur_s, mode):
    duration = max(5.0, _mode_duration_s(mode, geom, osrm_dur_s) / 60.0)
    routine = _build_commute_routine(geom, mode, duration)
    timeline = expand_routine(routine, date.today(), {0: geom}, {0: duration}, fill_gaps=False)
    walker = ExposureWalker(subject, field, network, samples, STEP_MINUTES)
    res = walker.walk(timeline, engine=None)
    return duration, res


def pareto(points):
    """Indices of candidates not dominated in (duration, dose)."""
    idx = []
    for i, (t, d) in enumerate(points):
        if not any((t2 <= t and d2 <= d) and (t2 < t or d2 < d) for j, (t2, d2) in enumerate(points) if j != i):
            idx.append(i)
    return sorted(idx, key=lambda i: points[i][0])


def decomposition(res, geom) -> list[dict]:
    total_km = _route_length_km(geom)
    n = len(res.steps)
    out = []
    for i, s in enumerate(res.steps):
        attr = s.hyperlocal.get("attribution", {})
        met = s.hyperlocal.get("meteorology", {})
        out.append({
            "km": total_km * (i + 0.5) / max(n, 1),
            "lat": s.latitude, "lon": s.longitude,
            "regional": float(attr.get("regional_background", {}).get("pm2_5", 0.0)),
            "traffic": float(attr.get("traffic", {}).get("pm2_5", 0.0)),
            "canyon": float(attr.get("street_canyon", {}).get("pm2_5", 0.0)),
            "industrial": float(attr.get("industrial", {}).get("pm2_5", 0.0)),
            "vegetation": float(attr.get("vegetation_removal", {}).get("pm2_5", 0.0)),
            "ambient_enriched": float(s.ambient.get("pm2_5", 0.0)),
            "breathed": float(s.breathed.get("pm2_5", 0.0)),
            "deposited_ug": float(s.deposited_ug.get("pm2_5", 0.0)),
            "stability": met.get("stability_class"),
            "nearest_road": s.hyperlocal.get("urban_form", {}).get("nearest_road_name"),
            "nearest_road_m": s.hyperlocal.get("urban_form", {}).get("nearest_road_m"),
        })
    return out


async def routing_experiment(key, city, label, o, d) -> dict:
    log(f"[routing] {key}")
    routes = await fetch_route(o, d, "driving", alternatives=True)
    cands = []
    for i, r in enumerate(routes[:4]):
        cands.append({"id": f"osrm{i}", "kind": "osrm_alternative" if i else "osrm_fastest",
                      "geometry": r.geometry, "osrm_duration_s": r.duration_s})
    vias = [(0.5, 1.0), (0.5, -1.0), (0.5, 2.0), (0.5, -2.0), (0.3, 1.2), (0.3, -1.2), (0.7, 1.2), (0.7, -1.2)]
    for t, off in vias:
        via = offset_point(o, d, t, off)
        geom, dur = await _snap_route([o, via, d], "two_wheeler")
        # _snap_route returns a congestion-scaled time; walk_candidate scales the
        # free-flow OSRM time itself, so undo the scaling here (applied once).
        dur /= congestion_factor(departure_utc())
        await asyncio.sleep(0.4)
        if len(geom) < 2:
            continue
        cands.append({"id": f"via_{t}_{off:+.1f}", "kind": "via_perturbation", "via": via,
                      "geometry": geom, "osrm_duration_s": dur})

    distinct = []
    for c in cands:
        if all(_geometries_distinct(c["geometry"], k["geometry"]) for k in distinct):
            distinct.append(c)

    fastest_geom = routes[0].geometry
    samples = resample_polyline(fastest_geom, ROUTE_SAMPLE_POINTS)
    unique = list({(round(p[0], 4), round(p[1], 4)): p for p in samples}.values())
    envelope = list(unique)
    for c in distinct:
        envelope.extend(resample_polyline(c["geometry"], ROUTE_SAMPLE_POINTS))
    field = await fetch_environment(unique, past_days=0, forecast_days=2)
    network = await asyncio.to_thread(roads_for_route, envelope)

    when = datetime.combine(date.today(), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=2, minutes=30)
    raw = field.sample(len(unique) // 2, when)

    subject = to_subject(subject_in())
    per_mode = {}
    for mode in MODES:
        rows = []
        for c in distinct:
            dur, res = walk_candidate(subject, field, network, unique, c["geometry"], c["osrm_duration_s"], mode)
            rows.append({"id": c["id"], "kind": c["kind"], "distance_km": _route_length_km(c["geometry"]),
                         "duration_min": dur, **summarise_walk(res)})
        fastest = min(rows, key=lambda r: r["duration_min"])
        for r in rows:
            r["delta_time_min"] = r["duration_min"] - fastest["duration_min"]
            r["dose_reduction_pct"] = 100.0 * (fastest["deposited_pm25_ug"] - r["deposited_pm25_ug"]) / max(fastest["deposited_pm25_ug"], 1e-9)
        pts = [(r["duration_min"], r["deposited_pm25_ug"]) for r in rows]
        front = pareto(pts)
        t_min = min(p[0] for p in pts)
        d_min = min(p[1] for p in pts)
        sweep = []
        for lam in np.linspace(0, 1, 21):
            j = [(1 - lam) * t / t_min + lam * dd / d_min for t, dd in pts]
            k = int(np.argmin(j))
            sweep.append({"lambda": float(lam), "id": rows[k]["id"], "delta_time_min": rows[k]["delta_time_min"],
                          "dose_reduction_pct": rows[k]["dose_reduction_pct"]})
        # Deployed decision rule: user route = OSRM fastest, candidates = OSRM alternatives only.
        user = next(r for r in rows if r["id"] == "osrm0")
        osrm_alts = [r for r in rows if r["kind"] == "osrm_alternative"]
        best = min(osrm_alts, key=lambda r: r["deposited_pm25_ug"]) if osrm_alts else None
        rule = {"has_osrm_alternative": bool(osrm_alts),
                "recommended": bool(best and best["deposited_pm25_ug"] < 0.97 * user["deposited_pm25_ug"]),
                "alt_id": best["id"] if best else None,
                "alt_dose_reduction_pct": (100 * (user["deposited_pm25_ug"] - best["deposited_pm25_ug"]) / user["deposited_pm25_ug"]) if best else None,
                "alt_delta_time_min": (best["duration_min"] - user["duration_min"]) if best else None}
        per_mode[mode] = {"candidates": rows, "pareto_ids": [rows[i]["id"] for i in front],
                          "lambda_sweep": sweep, "deployed_rule": rule}
        log(f"   {mode:12s} n={len(rows)} fastest={fastest['deposited_pm25_ug']:.1f}ug "
            f"min={min(r['deposited_pm25_ug'] for r in rows):.1f}ug rule={rule['recommended']}")

    # Decomposition for two-wheeler: fastest vs minimum-dose candidate
    tw = per_mode["two_wheeler"]["candidates"]
    fast_id = min(tw, key=lambda r: r["duration_min"])["id"]
    low_id = min(tw, key=lambda r: r["deposited_pm25_ug"])["id"]
    decomp = {}
    for cid in {fast_id, low_id}:
        c = next(x for x in distinct if x["id"] == cid)
        _, res = walk_candidate(subject, field, network, unique, c["geometry"], c["osrm_duration_s"], "two_wheeler")
        decomp[cid] = decomposition(res, c["geometry"])

    return {
        "city": city, "label": label, "origin": o, "destination": d,
        "network_segments": len(network.segments),
        "cams_at_0800_ist": {k: raw.get(k) for k in ("pm2_5", "pm10", "no2", "o3", "co", "so2", "dust",
                                                      "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                                                      "wind_direction_10m", "boundary_layer_height",
                                                      "shortwave_radiation", "cloud_cover", "precipitation")},
        "geometries": {c["id"]: [[round(p[0], 5), round(p[1], 5)] for p in c["geometry"]] for c in distinct},
        "modes": per_mode,
        "decomposition": {"fastest_id": fast_id, "lowest_id": low_id, "series": decomp},
    }


def twin_summary(r: dict, elapsed_s: float) -> dict:
    m = r["metrics"]
    alt = r.get("alternative_route") or {}
    route = r["route"]
    return {
        "distance_km": route["distance_km"], "duration_min": route["duration_minutes"],
        "deposited_pm25_ug": m["deposited_today_ug"], "inhaled_pm25_ug": m["inhaled_today_ug"],
        "regional_ug": m["regional_burden_ug"], "lbi": m["lung_burden_index"],
        "cbi": m["chronic_burden_index"], "rri": m["respiratory_risk_index"],
        "inflammation": m["inflammation"], "antioxidant": m["antioxidant_reserve"],
        "pulmonary_age_delta_years": m["pulmonary_age_delta_years"],
        "lifetime_alveolar_ug": m.get("lifetime_alveolar_burden_ug"),
        "lifetime_pm25": (r.get("geo") or {}).get("lifetime_pm25"),
        "lifetime_pm25_raw": (r.get("geo") or {}).get("lifetime_pm25_raw"),
        "lifetime_source": (r.get("geo") or {}).get("lifetime_pm25_source"),
        "cbi_reference_ug": (r.get("geo") or {}).get("cbi_reference_ug"),
        "clearance_half_life_days": m["clearance_half_life_days"],
        "excess_risk": m["excess_risk"],
        "ug_per_km": m["deposited_today_ug"] / max(route["distance_km"], 1e-9),
        "ug_per_hour": m["deposited_today_ug"] / max(route["duration_minutes"] / 60.0, 1e-9),
        "route_pm25_mean": float(np.mean([p["pm2_5"] for p in r["route_pollution"]])) if r["route_pollution"] else None,
        "route_aqi_max": float(max(p["cpcb_aqi"] for p in r["route_pollution"])) if r["route_pollution"] else None,
        "route_aqi_mean": float(np.mean([p["cpcb_aqi"] for p in r["route_pollution"]])) if r["route_pollution"] else None,
        "attribution_headline": r["attribution"].get("headline"),
        "by_source": r["attribution"].get("by_source"),
        "recommendation": r["recommendation"],
        "alt_comparison_type": alt.get("comparison_type"),
        "alt_dose_reduction_pct": alt.get("dose_reduction_percent"),
        "alt_duration_delta_min": alt.get("duration_delta_min"),
        "elapsed_s": elapsed_s,
    }


async def run_twin(o, d, s: SubjectIn, vehicle: str, find_alternative=True) -> dict:
    t = time.perf_counter()
    r = await run_route_simulation(
        [WaypointIn(latitude=o[0], longitude=o[1]), WaypointIn(latitude=d[0], longitude=d[1])],
        s, vehicle, "Commute", find_alternative)
    return twin_summary(r, time.perf_counter() - t)


def spectrum_experiment() -> dict:
    out = {}
    healthy = Subject(age_years=28, sex="male", height_m=1.74, weight_kg=68)
    asthma = Subject(age_years=28, sex="male", height_m=1.74, weight_kg=68, phenotype="moderate_asthma")
    for key, act, subj in (("sitting_healthy", "sitting", healthy), ("motorbike_healthy", "motorbike", healthy),
                           ("cycle_healthy", "cycle", healthy), ("motorbike_moderate_asthma", "motorbike", asthma)):
        v = ventilation_for_activity(act, subj)
        spec = deposition_spectrum(v, subj)
        spec["ventilation"] = {"met": v.met, "ve_l_min": v.minute_ventilation_l_min, "vt_l": v.tidal_volume_l,
                               "f_bpm": v.breathing_frequency, "oral_fraction": v.oral_fraction}
        out[key] = spec
    return out


def ventilation_table() -> list[dict]:
    rows = []
    s = Subject(age_years=28, sex="male", height_m=1.74, weight_kg=68)
    for mode, vm in VEHICLE_MODES.items():
        v = ventilation_for_activity(vm["activity"], s)
        rows.append({"mode": mode, "activity": vm["activity"], "micro_environment": vm["micro_environment"],
                     "met": v.met, "ve_l_min": v.minute_ventilation_l_min, "vt_l": v.tidal_volume_l,
                     "f_bpm": v.breathing_frequency, "oral_fraction": v.oral_fraction})
    return rows


def kinetics_experiment(regional_rate_template: dict[str, float], source_mix: dict[str, float]) -> dict:
    """Single 30-min commute deposit (no lifetime seed), then clearance."""
    out = {}
    checkpoints = [0.0, 1 / 24, 3 / 24, 6 / 24, 12 / 24, 1, 2, 3, 5, 7, 14, 30, 60, 120, 240, 365]
    for ph in ("healthy", "moderate_asthma", "copd"):
        eng = LungTwinEngine(Subject(phenotype=ph), start_time=datetime(2026, 9, 15, tzinfo=timezone.utc))
        episode = 30 / (60 * 24)
        eng.advance(DepositionInput(duration_days=episode, regional_ug_per_day=regional_rate_template,
                                    source_mix=source_mix))
        series = []
        elapsed = 0.0
        for cp in checkpoints:
            if cp > elapsed:
                eng.advance(DepositionInput(duration_days=cp - elapsed, regional_ug_per_day={}, source_mix=source_mix))
                elapsed = cp
            st = eng.state
            series.append({"days": cp, "bronchial": st.bronchial_burden_ug, "bronchiolar": st.bronchiolar_burden_ug,
                           "alveolar": st.alveolar_burden_ug, "extrathoracic": st.extrathoracic_burden_ug})
        # inflammation response, hourly for 5 days after the same episode
        eng2 = LungTwinEngine(Subject(phenotype=ph), start_time=datetime(2026, 9, 15, tzinfo=timezone.utc))
        eng2.advance(DepositionInput(duration_days=episode, regional_ug_per_day=regional_rate_template,
                                     source_mix=source_mix))
        infl = []
        for h in range(0, 121):
            if h:
                eng2.advance(DepositionInput(duration_days=1 / 24, regional_ug_per_day={}, source_mix=source_mix))
            infl.append({"hours": h, "signal": eng2.state.signal, "inflammation": eng2.state.inflammation,
                         "antioxidant": eng2.state.antioxidant})
        out[ph] = {"retention": series, "response": infl}
    return out


#: Phenotypes that describe a life stage need a matching body, not the 28-year-old
#: reference adult; otherwise a "child" is simulated with an adult's age and mass.
PHENOTYPE_BODIES = {
    "child": dict(age_years=10, sex="male", height_m=1.38, weight_kg=32, fitness=0.6),
    "elderly": dict(age_years=70, sex="male", height_m=1.66, weight_kg=65, fitness=0.3),
    "pregnant": dict(age_years=28, sex="female", height_m=1.60, weight_kg=62, fitness=0.4),
}


async def phenotype_sweep() -> dict:
    out = {}
    for key, (city, label, o, d) in SHORT_CORRIDORS.items():
        out[key] = {"city": city, "label": label, "rows": []}
        for ph, p in PHENOTYPES.items():
            log(f"[phenotype] {key} {ph}")
            body = PHENOTYPE_BODIES.get(ph, {})
            row = await run_twin(o, d, subject_in(phenotype=ph, **body), "two_wheeler", find_alternative=False)
            out[key]["rows"].append({"phenotype": ph, "label": p.label, "sensitivity": p.sensitivity,
                                     "clearance": p.clearance_modifier, "calibre": p.airway_calibre_modifier,
                                     "body": {**BASE_SUBJECT, **body}, **row})
    return out


async def main() -> int:
    if "--only-phenotypes" in sys.argv:
        results = json.loads(OUT.read_text(encoding="utf-8"))
        results["phenotypes"] = await phenotype_sweep()
        OUT.write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
        log(f"updated phenotypes in {OUT}")
        return 0
    t0 = time.time()
    results: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(), "simulation_date": date.today().isoformat(),
                     "departure_local": "08:00 IST (02:30 UTC)", "base_subject": BASE_SUBJECT}

    results["ventilation"] = ventilation_table()
    results["spectrum"] = spectrum_experiment()

    results["routing"] = {}
    for key, (city, label, o, d) in ROUTING_ODS.items():
        try:
            results["routing"][key] = await routing_experiment(key, city, label, o, d)
        except Exception as exc:  # noqa: BLE001
            log(f"   routing {key} failed: {exc}")
            results["routing"][key] = {"error": str(exc)}

    results["modes"] = {}
    for key, (city, label, o, d) in SHORT_CORRIDORS.items():
        results["modes"][key] = {"city": city, "label": label, "origin": o, "destination": d, "runs": {}}
        for mode in MODES:
            log(f"[modes] {key} {mode}")
            results["modes"][key]["runs"][mode] = await run_twin(o, d, subject_in(), mode)

    results["matrix"] = {}
    for key, (city, label, o, d) in SHORT_CORRIDORS.items():
        results["matrix"][key] = {"city": city, "label": label, "rows": []}
        for aid, name, mode, prof in ARCHETYPES:
            log(f"[matrix] {key} {aid}")
            row = await run_twin(o, d, subject_in(**prof), mode)
            results["matrix"][key]["rows"].append({"id": aid, "name": name, "mode": mode, "profile": prof, **row})

    results["phenotypes"] = await phenotype_sweep()

    results["forecast"] = {}
    for key, od in (("delhi", ROUTING_ODS["delhi_indiagate_nehruplace"]), ("vellore", ROUTING_ODS["vellore_sathuvachari_katpadi"])):
        log(f"[forecast] {key}")
        city, label, o, d = od
        t = time.perf_counter()
        fc = await run_health_forecast([WaypointIn(latitude=o[0], longitude=o[1]), WaypointIn(latitude=d[0], longitude=d[1])],
                                       subject_in(), "two_wheeler", [3, 5])
        results["forecast"][key] = {"city": city, "label": label, "elapsed_s": time.perf_counter() - t, **fc}

    # Kinetics: regional rate from the Delhi two-wheeler fastest candidate, scaled to a 30-min episode
    tw = results["routing"]["delhi_indiagate_nehruplace"]["modes"]["two_wheeler"]["candidates"][0]
    minutes = tw["duration_min"]
    rate = {k: v / (minutes / (60 * 24)) for k, v in tw["regional_ug"].items()}
    mix = {x["source"]: x["share"] for x in tw["source_breakdown"]}
    results["kinetics"] = {"episode_regional_ug_per_day": rate, "source_mix": mix,
                           "series": kinetics_experiment(rate, mix)}

    lat = [r["elapsed_s"] for sec in ("modes",) for c in results[sec].values() for r in c["runs"].values()]
    lat += [r["elapsed_s"] for c in results["matrix"].values() for r in c["rows"]]
    results["latency"] = {"n": len(lat), "median_s": statistics.median(lat), "p90_s": float(np.percentile(lat, 90)),
                          "max_s": max(lat)}
    results["wall_time_s"] = time.time() - t0

    OUT.write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    log(f"wrote {OUT} in {results['wall_time_s']:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
