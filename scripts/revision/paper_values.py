import json, re, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "docs" / "figures" / "ui"
R = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
UI_DELHI = json.loads((UI / "delhi_hub" / "simulate_route_response.json").read_text(encoding="utf-8"))
UI_VELLORE = json.loads((UI / "vellore_hub" / "simulate_route_response.json").read_text(encoding="utf-8"))
UI_FC = json.loads((UI / "delhi_hub" / "forecast_health_response.json").read_text(encoding="utf-8"))


# ============================================================================ values
def f1(x):
    return "---" if x is None else f"{x:.1f}"


def f2(x):
    return "---" if x is None else f"{x:.2f}"


RT = R["routing"]


def rows_of(key, mode="two_wheeler"):
    return RT[key]["modes"][mode]["candidates"]


def cand(key, cid, mode="two_wheeler"):
    return next(r for r in rows_of(key, mode) if r["id"] == cid)


def fastest(key, mode="two_wheeler"):
    return min(rows_of(key, mode), key=lambda r: r["duration_min"])


def lowest(key, mode="two_wheeler"):
    return min(rows_of(key, mode), key=lambda r: r["deposited_pm25_ug"])


def rule(key, mode="two_wheeler"):
    return RT[key]["modes"][mode]["deployed_rule"]


def decomp_mean(key, cid, field):
    return statistics.mean(s[field] for s in RT[key]["decomposition"]["series"][cid])


IG, KB, RJ, CM = "delhi_indiagate_nehruplace", "delhi_karolbagh_lajpatnagar", "delhi_rajouri_ito", "delhi_chanakyapuri_mayurvihar"
SK, FV, KV = "vellore_sathuvachari_katpadi", "vellore_fort_vit", "vellore_katpadi_vit"
DELHI_ODS, VELLORE_ODS = [IG, KB, RJ, CM], [SK, FV, KV]

ig_f, ig_l, ig_r = fastest(IG), lowest(IG), rule(IG)
ig_alt = cand(IG, ig_r["alt_id"] or lowest(IG)["id"])
cm_r = rule(CM)
ig_fast_id = RT[IG]["decomposition"]["fastest_id"]
ig_low_id = RT[IG]["decomposition"]["lowest_id"]
ig_peak = max(RT[IG]["decomposition"]["series"][ig_fast_id], key=lambda s: s["ambient_enriched"])
cm_peak = max(RT[CM]["decomposition"]["series"][RT[CM]["decomposition"]["fastest_id"]], key=lambda s: s["ambient_enriched"])
modes_ig = {m: rule(IG, m)["alt_dose_reduction_pct"] for m in ("two_wheeler", "auto", "car_covered", "bus") if rule(IG, m)["alt_dose_reduction_pct"] is not None} or {"none": None}
n_cands = sum(len(rows_of(k)) for k in RT)
vellore_detour = [r["dose_reduction_pct"] for k in VELLORE_ODS for r in rows_of(k) if r["id"] != fastest(k)["id"]]
sk_osrm_alt = cand(SK, "osrm1")
brk_T = ig_f["duration_min"] / ig_alt["duration_min"]
brk_C = ig_alt["time_weighted_breathed_pm25"] / ig_f["time_weighted_breathed_pm25"]

cams_d, cams_v = RT[IG]["cams_at_0800_ist"], RT[SK]["cams_at_0800_ist"]
dm = R["modes"]["delhi"]["runs"]
vm = R["modes"]["vellore"]["runs"]
mx_d = {r["id"]: r for r in R["matrix"]["delhi"]["rows"]}
mx_v = {r["id"]: r for r in R["matrix"]["vellore"]["rows"]}
ph_d = {r["phenotype"]: r for r in R["phenotypes"]["delhi"]["rows"]}
kin = R["kinetics"]["series"]
lat = R["latency"]
vent = {v["mode"]: v for v in R["ventilation"]}
spec = R["spectrum"]


def kin_tb(ph, day):
    s = kin[ph]["retention"]
    d = {p["days"]: p for p in s}
    return (d[day]["bronchial"] + d[day]["bronchiolar"]) / (s[0]["bronchial"] + s[0]["bronchiolar"])


def kin_ai(ph, day):
    s = kin[ph]["retention"]
    d = {p["days"]: p for p in s}
    return d[day]["alveolar"] / s[0]["alveolar"]


def kin_peak(ph):
    return max(kin[ph]["response"], key=lambda x: x["inflammation"])


ud = UI_DELHI
ud_alt = ud["alternative_route"]
uv = UI_VELLORE

# ---- chronic-burden checks computed with the backend itself
sys.path.insert(0, str(ROOT / "backend"))
from datetime import datetime as _dt, timezone as _tz  # noqa: E402
from pneuma.physiology.constants import PHENOTYPES as _PH  # noqa: E402
from pneuma.physiology.ventilation import Subject as _Subject  # noqa: E402
from pneuma.twin.engine import LungTwinEngine as _Engine  # noqa: E402
from pneuma.twin.state import cbi_reference_burden_ug, seed_lifetime_burden  # noqa: E402

LIFE_D = R["matrix"]["delhi"]["rows"][0]["lifetime_pm25"]
LIFE_V = R["matrix"]["vellore"]["rows"][0]["lifetime_pm25"]
LIFE_D_RAW = R["matrix"]["delhi"]["rows"][0]["lifetime_pm25_raw"]
LIFE_V_RAW = R["matrix"]["vellore"]["rows"][0]["lifetime_pm25_raw"]


def seeded_cbi(phenotype, age, c_life, weight=68, height=1.74):
    s = _Subject(age_years=age, sex="male", height_m=height, weight_kg=weight, phenotype=phenotype)
    e = _Engine(s, start_time=_dt.now(_tz.utc))
    seed_lifetime_burden(e.state, age, c_life, _PH[phenotype].clearance_modifier)
    return e.metrics().chronic_burden_index


CHK = {
    "bench": seeded_cbi("healthy", 40, 40.0),
    "who": seeded_cbi("healthy", 28, 5.0),
    "child_v": seeded_cbi("child", 10, LIFE_V, 32, 1.38), "adult_v": seeded_cbi("healthy", 28, LIFE_V),
    "child_d": seeded_cbi("child", 10, LIFE_D, 32, 1.38), "adult_d": seeded_cbi("healthy", 28, LIFE_D),
    "copd_d": seeded_cbi("copd", 67, LIFE_D, 70, 1.68),
}

V = {
    "ig_T": f1(ig_f["duration_min"]), "ig_L": f2(ig_f["distance_km"]), "ig_D": f1(ig_f["deposited_pm25_ug"]),
    "ig_amb": f"{ig_f['mean_ambient_pm25']:.0f}", "ig_cb": f"{ig_f['time_weighted_breathed_pm25']:.0f}",
    "ig_rule_red": f1(ig_r["alt_dose_reduction_pct"]), "ig_rule_dt": f1(ig_r["alt_delta_time_min"]),
    "ig_alt_L": f2(ig_alt["distance_km"]), "ig_alt_D": f1(ig_alt["deposited_pm25_ug"]),
    "ig_best_red": f1(ig_l["dose_reduction_pct"]), "ig_best_dt": f1(ig_l["delta_time_min"]), "ig_best_L": f2(ig_l["distance_km"]),
    "ig_tr_f": f1(decomp_mean(IG, ig_fast_id, "traffic")), "ig_can_f": f1(decomp_mean(IG, ig_fast_id, "canyon")),
    "ig_tr_l": f1(decomp_mean(IG, ig_low_id, "traffic")), "ig_can_l": f1(decomp_mean(IG, ig_low_id, "canyon")),
    "ig_reg": f1(decomp_mean(IG, ig_fast_id, "regional")), "ig_kerb_f": f"{decomp_mean(IG, ig_fast_id, 'ambient_enriched'):.0f}",
    "ig_kerb_l": f"{decomp_mean(IG, ig_low_id, 'ambient_enriched'):.0f}", "ig_peak": f"{ig_peak['ambient_enriched']:.0f}",
    "ig_peak_km": f1(ig_peak["km"]), "ig_peak_road": ig_peak["nearest_road"] or "an arterial underpass",
    "cm_rule_red": f1(cm_r["alt_dose_reduction_pct"]), "cm_rule_dt": f1(cm_r["alt_delta_time_min"]),
    "cm_peak": f"{cm_peak['ambient_enriched']:.0f}", "cm_peak_road": cm_peak["nearest_road"] or "a flyover",
    "kb_alt_pen": f1(None if rule(KB)["alt_dose_reduction_pct"] is None else -rule(KB)["alt_dose_reduction_pct"]), "rj_best_red": f1(lowest(RJ)["dose_reduction_pct"]),
    "rj_best_dt": f1(lowest(RJ)["delta_time_min"]),
    "mode_inv_lo": f1(min(modes_ig.values()) if None not in modes_ig.values() else None), "mode_inv_hi": f1(max(modes_ig.values()) if None not in modes_ig.values() else None),
    "n_cands": str(n_cands), "n_ods": str(len(RT)),
    "vel_pen_min": f1(-max(vellore_detour)), "vel_pen_max": f1(-min(vellore_detour)),
    "sk_alt_pen": f1(-sk_osrm_alt["dose_reduction_pct"]), "sk_alt_dt": f1(sk_osrm_alt["delta_time_min"]),
    "brk_T": f"{brk_T:.3f}", "brk_C": f"{brk_C:.3f}",
    "cams_d_pm25": f1(cams_d["pm2_5"]), "cams_d_pm10": f1(cams_d["pm10"]), "cams_d_ws": f1(cams_d["wind_speed_10m"]),
    "cams_d_blh": f"{cams_d['boundary_layer_height']:.0f}", "cams_d_sw": f"{cams_d['shortwave_radiation']:.0f}",
    "cams_d_rh": f"{cams_d['relative_humidity_2m']:.0f}", "cams_d_t": f1(cams_d["temperature_2m"]),
    "cams_v_pm25": f1(cams_v["pm2_5"]), "cams_v_pm10": f1(cams_v["pm10"]), "cams_v_ws": f1(cams_v["wind_speed_10m"]),
    "cams_v_blh": f"{cams_v['boundary_layer_height']:.0f}", "cams_v_sw": f"{cams_v['shortwave_radiation']:.0f}",
    "cams_v_rh": f"{cams_v['relative_humidity_2m']:.0f}", "cams_v_t": f1(cams_v["temperature_2m"]),
    "dm_walk": f1(dm["walking"]["deposited_pm25_ug"]), "dm_tw": f1(dm["two_wheeler"]["deposited_pm25_ug"]),
    "dm_auto": f1(dm["auto"]["deposited_pm25_ug"]), "dm_car": f2(dm["car_covered"]["deposited_pm25_ug"]),
    "dm_bus": f2(dm["bus"]["deposited_pm25_ug"]), "dm_ratio": f"{dm['walking']['deposited_pm25_ug'] / dm['car_covered']['deposited_pm25_ug']:.0f}",
    "dm_rate_tw": f"{dm['two_wheeler']['ug_per_hour']:.0f}", "dm_rate_walk": f"{dm['walking']['ug_per_hour']:.0f}",
    "dm_rate_car": f"{dm['car_covered']['ug_per_hour']:.0f}", "dm_walk_T": f1(dm["walking"]["duration_min"]),
    "vm_walk": f1(vm["walking"]["deposited_pm25_ug"]), "vm_tw": f1(vm["two_wheeler"]["deposited_pm25_ug"]),
    "vm_rate_tw": f"{vm['two_wheeler']['ug_per_hour']:.0f}",
    "lat_med": f"{lat['median_s']:.2f}", "lat_p90": f"{lat['p90_s']:.2f}", "lat_max": f"{lat['max_s']:.2f}",
    "kin_tb1_h": f"{100 * kin_tb('healthy', 1):.1f}", "kin_tb1_c": f"{100 * kin_tb('copd', 1):.1f}",
    "kin_ai365_h": f"{100 * kin_ai('healthy', 365):.1f}", "kin_ai365_c": f"{100 * kin_ai('copd', 365):.1f}",
    "kin_pk_h": f"{kin_peak('healthy')['inflammation']:.2f}", "kin_pk_a": f"{kin_peak('moderate_asthma')['inflammation']:.2f}",
    "kin_pk_c": f"{kin_peak('copd')['inflammation']:.2f}", "kin_pk_hour": str(kin_peak("healthy")["hours"]),
    "ud_L": f2(ud["route"]["distance_km"]), "ud_T": f1(ud["route"]["duration_minutes"]), "ud_D": f1(ud["metrics"]["deposited_today_ug"]),
    "ud_alt_L": f2(ud_alt["distance_km"]), "ud_alt_T": f1(ud_alt["duration_minutes"]), "ud_alt_D": f1(ud_alt["deposited_ug"]),
    "ud_red": f"{ud_alt['dose_reduction_percent']:.0f}", "ud_rri": f1(ud["metrics"]["respiratory_risk_index"]),
    "ud_lbi": f1(ud["metrics"]["lung_burden_index"]), "ud_cbi": f1(ud["metrics"]["chronic_burden_index"]),
    "ud_inh": f1(ud["metrics"]["inhaled_today_ug"]),
    "ud_et": f2(ud["metrics"]["regional_burden_ug"]["extrathoracic"]), "ud_bb": f2(ud["metrics"]["regional_burden_ug"]["bronchial"]),
    "ud_bbl": f2(ud["metrics"]["regional_burden_ug"]["bronchiolar"]), "ud_ai": f2(ud["metrics"]["regional_burden_ug"]["alveolar"]),
    "ud_tot": f2(sum(ud["metrics"]["regional_burden_ug"].values())),
    "ud_aqi": f"{statistics.mean(p['cpcb_aqi'] for p in ud['route_pollution']):.0f}",
    "uv_L": f2(uv["route"]["distance_km"]), "uv_T": f1(uv["route"]["duration_minutes"]), "uv_D": f1(uv["metrics"]["deposited_today_ug"]),
    "uv_rri": f1(uv["metrics"]["respiratory_risk_index"]),
    "ufc3": f1(UI_FC["horizons"]["3"]["rri"]), "ufc5": f1(UI_FC["horizons"]["5"]["rri"]),
    "ufc3_lbi": f1(UI_FC["horizons"]["3"]["lbi"]), "ufc3_dep": f1(UI_FC["horizons"]["3"]["deposited_ug"]),
    "a1_d": f1(mx_d["A1"]["deposited_pm25_ug"]), "a1_rri": f1(mx_d["A1"]["rri"]), "a1_cbi": f1(mx_d["A1"]["cbi"]),
    "a4_d": f2(mx_d["A4"]["deposited_pm25_ug"]), "a5_d": f2(mx_d["A5"]["deposited_pm25_ug"]), "a5_rri": f1(mx_d["A5"]["rri"]),
    "a5_cbi": f1(mx_d["A5"]["cbi"]), "a2_rri": f1(mx_d["A2"]["rri"]), "a2_d": f1(mx_d["A2"]["deposited_pm25_ug"]),
    "a6_d": f1(mx_d["A6"]["deposited_pm25_ug"]), "a6_tb": f2(mx_d["A6"]["regional_ug"]["bronchial"] + mx_d["A6"]["regional_ug"]["bronchiolar"]),
    "a2_tb": f2(mx_d["A2"]["regional_ug"]["bronchial"] + mx_d["A2"]["regional_ug"]["bronchiolar"]),
    "a3_d": f2(mx_d["A3"]["deposited_pm25_ug"]), "a3_rri": f1(mx_d["A3"]["rri"]),
    "ph_h_rri": f1(ph_d["healthy"]["rri"]), "ph_c_rri": f1(ph_d["copd"]["rri"]), "ph_ma_rri": f1(ph_d["moderate_asthma"]["rri"]),
    "ph_h_d": f1(ph_d["healthy"]["deposited_pm25_ug"]), "ph_c_d": f1(ph_d["copd"]["deposited_pm25_ug"]),
    "ph_ma_d": f1(ph_d["moderate_asthma"]["deposited_pm25_ug"]),
    "ph_h_tb": f2(ph_d["healthy"]["regional_ug"]["bronchial"] + ph_d["healthy"]["regional_ug"]["bronchiolar"]),
    "ph_ma_tb": f2(ph_d["moderate_asthma"]["regional_ug"]["bronchial"] + ph_d["moderate_asthma"]["regional_ug"]["bronchiolar"]),
    "ph_ar_ai": f2(ph_d["allergic_rhinitis"]["regional_ug"]["alveolar"]), "ph_h_ai": f2(ph_d["healthy"]["regional_ug"]["alveolar"]),
    "ph_at_rri": f1(ph_d["athlete"]["rri"]), "ph_pr_d": f1(ph_d["pregnant"]["deposited_pm25_ug"]),
    "spec_min_rest": f"{min(spec['sitting_healthy']['total']):.2f}", "spec_min_cyc": f"{min(spec['cycle_healthy']['total']):.2f}",
    "spec_min_icrp": f"{min(spec['sitting_healthy']['icrp_total']):.2f}",
    "ve_walk": f1(vent["walking"]["ve_l_min"]), "ve_auto": f1(vent["auto"]["ve_l_min"]), "ve_bus": f1(vent["bus"]["ve_l_min"]),
    "dep_frac": f"{rows_of(IG)[0]['deposition_fraction_pm25']:.2f}",
    "ref_mg": f"{cbi_reference_burden_ug() / 1000:.1f}",
    "life_d": f1(LIFE_D), "life_v": f1(LIFE_V), "life_d_raw": f1(LIFE_D_RAW), "life_v_raw": f1(LIFE_V_RAW),
    "chk_who": f1(CHK["who"]), "chk_child_v": f1(CHK["child_v"]), "chk_adult_v": f1(CHK["adult_v"]),
    "chk_child_d": f1(CHK["child_d"]), "chk_adult_d": f1(CHK["adult_d"]), "chk_copd_d": f1(CHK["copd_d"]),
    "a1_cbi_v": f1(mx_v["A1"]["cbi"]), "a2_cbi": f1(mx_d["A2"]["cbi"]), "a2_cbi_v": f1(mx_v["A2"]["cbi"]),
    "a6_cbi": f1(mx_d["A6"]["cbi"]), "a6_cbi_v": f1(mx_v["A6"]["cbi"]), "a4_cbi": f1(mx_d["A4"]["cbi"]),
    "a1_rri_v": f1(mx_v["A1"]["rri"]), "a5_rri_v": f1(mx_v["A5"]["rri"]), "a4_rri": f1(mx_d["A4"]["rri"]),
    "a6_rri": f1(mx_d["A6"]["rri"]),
    "life_ratio": f"{LIFE_D / LIFE_V:.1f}",
    "ph_h_cbi": f1(ph_d["healthy"]["cbi"]), "ph_c_cbi": f1(ph_d["copd"]["cbi"]), "ph_child_cbi": f1(ph_d["child"]["cbi"]),
    "ph_rri_min": f1(min(r["rri"] for r in ph_d.values())), "ph_rri_max": f1(max(r["rri"] for r in ph_d.values())),
    "ph_rri_min_label": min(ph_d.values(), key=lambda r: r["rri"])["label"].replace("Child (under 12)", "child").replace("Endurance athlete", "athlete").lower(),
    "ph_rri_max_label": max(ph_d.values(), key=lambda r: r["rri"])["label"].replace("COPD", "COPD"),
}


DELTA_PCT = 3.0


def stability_of(key):
    return RT[key]["decomposition"]["series"][RT[key]["decomposition"]["fastest_id"]][0]["stability"]


def corridor_sentence(k):
    label, r, lo = RT[k]["label"], rule(k), lowest(k)
    if r["recommended"]:
        return (f"On {label} the OSRM alternative saved {r['alt_dose_reduction_pct']:.1f}% for "
                f"{r['alt_delta_time_min']:.1f} min and passed the significance margin.")
    if lo["dose_reduction_pct"] > DELTA_PCT:
        return (f"On {label} no OSRM alternative passed the margin, although a via-point candidate saved "
                f"{lo['dose_reduction_pct']:.1f}% for {lo['delta_time_min']:.1f} min.")
    if lo["dose_reduction_pct"] > 0.05:
        alt = (f" (the OSRM alternative would have changed dose by {-r['alt_dose_reduction_pct']:+.1f}%)"
               if r["alt_dose_reduction_pct"] is not None else "")
        return (f"On {label} the best candidate saved only {lo['dose_reduction_pct']:.1f}% at "
                f"{lo['delta_time_min']:.1f} min, below $\\delta$, so the user route was retained{alt}.")
    alt = (f"the OSRM alternative would have increased dose by {-r['alt_dose_reduction_pct']:.1f}%, and "
           if r["alt_dose_reduction_pct"] is not None else "")
    return f"On {label} {alt}no candidate improved on the fastest path."


def lambda_switches(k):
    sw = RT[k]["modes"]["two_wheeler"]["lambda_sweep"]
    return [s for i, s in enumerate(sw) if i and s["id"] != sw[i - 1]["id"]]


def lambda_sentence(k):
    sw = lambda_switches(k)
    if not sw:
        return f"on {RT[k]['label']} it never left the fastest path"
    steps = "; ".join(f"at $\\lambda={s['lambda']:.2f}$ to a candidate saving {s['dose_reduction_pct']:.1f}% for "
                      f"{s['delta_time_min']:.1f} extra min" for s in sw)
    return f"on {RT[k]['label']} the selection moved {steps}"


beneficial = [k for k in RT if lowest(k)["dose_reduction_pct"] > DELTA_PCT]

assert abs(CHK["bench"] - 50.0) < 0.5 and CHK["child_v"] < CHK["adult_v"] and CHK["child_d"] < CHK["adult_d"]
for k in sorted(V): print(k, V[k])
for k in RT: r=rule(k); lo=lowest(k); f=fastest(k); print("ROW", k, len(rows_of(k)), round(f["deposited_pm25_ug"],1), round(statistics.mean(s["ambient_enriched"] for s in RT[k]["decomposition"]["series"][RT[k]["decomposition"]["fastest_id"]])), r.get("recommended"), r.get("alt_dose_reduction_pct"), r.get("alt_delta_time_min"), round(lo["dose_reduction_pct"],1), round(lo["delta_time_min"],1), len(RT[k]["modes"]["two_wheeler"]["pareto_ids"]), round(f["distance_km"],1), round(f["duration_min"],1), RT[k]["cams_at_0800_ist"]["pm2_5"], RT[k]["cams_at_0800_ist"]["wind_speed_10m"], RT[k]["cams_at_0800_ist"]["boundary_layer_height"], stability_of(k))
print("BENEFICIAL", beneficial)
for k in ("delhi_indiagate_nehruplace",): print("LAMBDA", lambda_sentence(k))
