"""
Explaining a dose, honestly.

There are two very different questions hiding behind "explain my risk", and
conflating them is how explainability panels end up saying nothing:

    Structural   Where did the micrograms physically come from? This is a
                 conservation-of-mass question with an exact answer, because
                 the exposure walk already tracks every step's contribution.
                 No model is needed and none should be used: a SHAP value on a
                 quantity we can decompose exactly would be a worse answer
                 dressed up as a better one.

    Behavioural  What would have happened if you had done something else? This
                 is counterfactual and genuinely requires a model, because the
                 alternative day was never simulated. Here SHAP over the
                 physics surrogate earns its keep.

This module does both and keeps them clearly separated, then adds a third
layer - "what single change would help most" - by evaluating a fixed menu of
realistic interventions against the surrogate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..physiology.constants import (
    ACTIVITIES,
    MICRO_ENVIRONMENTS,
    PHENOTYPES,
    SOURCE_LABELS,
)
from ..simulation.exposure import ExposureResult, ExposureStep

__all__ = [
    "ExactAttribution",
    "attribute_exposure",
    "counterfactual_menu",
]


@dataclass
class AttributionItem:
    key: str
    label: str
    value: float
    share: float
    detail: str = ""
    minutes: float = 0.0

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "value": self.value,
            "share": self.share,
            "detail": self.detail,
            "minutes": self.minutes,
        }


@dataclass
class ExactAttribution:
    """A mass-conserving decomposition of the deposited dose."""

    total_deposited_ug: float
    by_activity: list[AttributionItem] = field(default_factory=list)
    by_micro_environment: list[AttributionItem] = field(default_factory=list)
    by_source: list[AttributionItem] = field(default_factory=list)
    by_emission_pathway: list[AttributionItem] = field(default_factory=list)
    by_hour: list[dict] = field(default_factory=list)
    by_lung_region: list[AttributionItem] = field(default_factory=list)
    #: The two-factor split that is the heart of the argument: how much of the
    #: dose came from the air being dirty, versus from how hard you breathed.
    concentration_vs_exertion: dict = field(default_factory=dict)
    headline: str = ""

    def as_dict(self) -> dict:
        return {
            "total_deposited_ug": self.total_deposited_ug,
            "by_activity": [i.as_dict() for i in self.by_activity],
            "by_micro_environment": [i.as_dict() for i in self.by_micro_environment],
            "by_source": [i.as_dict() for i in self.by_source],
            "by_emission_pathway": [i.as_dict() for i in self.by_emission_pathway],
            "by_hour": self.by_hour,
            "by_lung_region": [i.as_dict() for i in self.by_lung_region],
            "concentration_vs_exertion": self.concentration_vs_exertion,
            "headline": self.headline,
        }


REGION_LABELS = {
    "extrathoracic": "Nose, throat and larynx",
    "bronchial": "Trachea and bronchi",
    "bronchiolar": "Small airways",
    "alveolar": "Alveoli (gas exchange)",
}

REGION_DETAIL = {
    "extrathoracic": "Cleared within minutes by swallowing. Little long-term consequence.",
    "bronchial": "Cleared by the mucociliary escalator in a few hours.",
    "bronchiolar": "Cleared over roughly eight hours; drives cough and irritation.",
    "alveolar": "No cilia here. Half of this is still present in two years.",
}


def attribute_exposure(
    result: ExposureResult, *, trip_scope: bool = False
) -> ExactAttribution:
    """Exact decomposition of a simulated period's deposited dose."""
    steps = result.steps
    total = float(sum(s.deposited_ug.get("pm2_5", 0.0) for s in steps))
    if total <= 0 or not steps:
        return ExactAttribution(total_deposited_ug=0.0, headline="No exposure recorded.")

    def make_items(bucket: dict[str, dict]) -> list[AttributionItem]:
        items = [
            AttributionItem(
                key=k,
                label=v["label"],
                value=v["value"],
                share=v["value"] / total,
                detail=v.get("detail", ""),
                minutes=v.get("minutes", 0.0),
            )
            for k, v in bucket.items()
        ]
        items.sort(key=lambda i: -i.value)
        return items

    # ---- by activity ------------------------------------------------------
    activity_bucket: dict[str, dict] = {}
    for s in steps:
        d = s.deposited_ug.get("pm2_5", 0.0)
        entry = activity_bucket.setdefault(
            s.activity,
            {"label": ACTIVITIES[s.activity].label, "value": 0.0, "minutes": 0.0,
             "ve": 0.0, "conc": 0.0},
        )
        entry["value"] += d
        entry["minutes"] += s.minutes
        entry["ve"] += s.minute_ventilation_l_min * s.minutes
        entry["conc"] += s.breathed.get("pm2_5", 0.0) * s.minutes
    for key, entry in activity_bucket.items():
        mins = max(entry["minutes"], 1e-9)
        ve = entry["ve"] / mins
        conc = entry["conc"] / mins
        entry["detail"] = (
            f"{entry['minutes']:.0f} min at {ve:.0f} L/min in {conc:.0f} ug/m3"
        )

    # ---- by micro-environment --------------------------------------------
    micro_bucket: dict[str, dict] = {}
    for s in steps:
        d = s.deposited_ug.get("pm2_5", 0.0)
        entry = micro_bucket.setdefault(
            s.micro_environment,
            {"label": MICRO_ENVIRONMENTS[s.micro_environment].label,
             "value": 0.0, "minutes": 0.0, "conc": 0.0},
        )
        entry["value"] += d
        entry["minutes"] += s.minutes
        entry["conc"] += s.breathed.get("pm2_5", 0.0) * s.minutes
    for entry in micro_bucket.values():
        mins = max(entry["minutes"], 1e-9)
        entry["detail"] = f"mean {entry['conc'] / mins:.0f} ug/m3 breathed"

    # ---- by emission source ----------------------------------------------
    source_bucket: dict[str, dict] = {}
    for s in steps:
        d = s.deposited_ug.get("pm2_5", 0.0)
        for src, w in s.source_mix.items():
            entry = source_bucket.setdefault(
                src, {"label": SOURCE_LABELS.get(src, src), "value": 0.0, "minutes": 0.0}
            )
            entry["value"] += d * w
            entry["minutes"] += s.minutes * w

    # ---- by dispersion pathway -------------------------------------------
    # This is the part only a physical downscaling model can produce: how much
    # of the concentration you breathed was regional background versus a
    # specific nearby road versus a street canyon trapping it.
    pathway_totals = {
        "regional": 0.0, "traffic": 0.0, "canyon": 0.0,
        "industrial": 0.0, "indoor": 0.0,
    }
    for s in steps:
        d = s.deposited_ug.get("pm2_5", 0.0)
        hyper = s.hyperlocal.get("attribution", {})
        outdoor_total = max(s.ambient.get("pm2_5", 0.0), 1e-9)
        breathed_total = max(s.breathed.get("pm2_5", 0.0), 1e-9)

        micro = MICRO_ENVIRONMENTS[s.micro_environment]
        indoor_source = micro.indoor_source.get("pm2_5", 0.0)
        indoor_share = min(1.0, indoor_source / breathed_total)
        outdoor_share = 1.0 - indoor_share

        pathway_totals["indoor"] += d * indoor_share
        for key, bucket in (
            ("regional_background", "regional"),
            ("traffic", "traffic"),
            ("street_canyon", "canyon"),
            ("industrial", "industrial"),
        ):
            component = float(hyper.get(key, {}).get("pm2_5", 0.0))
            pathway_totals[bucket] += d * outdoor_share * max(0.0, component) / outdoor_total

    pathway_labels = {
        "regional": "Regional background",
        "traffic": "Nearby road traffic",
        "canyon": "Street-canyon trapping",
        "industrial": "Industrial proximity",
        "indoor": "Indoor sources (cooking, rail dust)",
    }
    pathway_details = {
        "regional": "City-wide air mass. Cannot be avoided by changing route.",
        "traffic": "Emitted by vehicles on roads within 600 m of you.",
        "canyon": "Emissions recirculating between buildings instead of dispersing.",
        "industrial": "Attributable to mapped industrial land use nearby.",
        "indoor": "Generated inside the space you were in.",
    }
    pathway_bucket = {
        k: {"label": pathway_labels[k], "value": v, "detail": pathway_details[k]}
        for k, v in pathway_totals.items()
        if v > 1e-6
    }

    # ---- by lung region ---------------------------------------------------
    region_bucket = {
        k: {
            "label": REGION_LABELS.get(k, k),
            "value": v,
            "detail": REGION_DETAIL.get(k, ""),
        }
        for k, v in result.regional_deposited_ug.items()
        if v > 1e-9
    }
    region_total = sum(v["value"] for v in region_bucket.values()) or 1.0
    region_items = [
        AttributionItem(k, v["label"], v["value"], v["value"] / region_total, v["detail"])
        for k, v in region_bucket.items()
    ]
    region_items.sort(key=lambda i: -i.value)

    # ---- concentration versus exertion -----------------------------------
    # Counterfactual: hold behaviour fixed and replace every concentration with
    # the day's time-weighted mean, then hold concentration fixed and replace
    # every ventilation rate with the resting rate. The gap between each and
    # the true dose is the marginal contribution of that factor.
    mean_conc = result.time_weighted_pm25
    total_minutes = sum(s.minutes for s in steps) or 1.0
    resting_ve = min(s.minute_ventilation_l_min for s in steps)

    dose_flat_conc = 0.0
    dose_flat_ve = 0.0
    for s in steps:
        fraction = s.deposition_fraction or 0.3
        air = s.air_volume_m3
        dose_flat_conc += mean_conc * air * fraction
        resting_air = resting_ve * s.minutes / 1000.0
        dose_flat_ve += s.breathed.get("pm2_5", 0.0) * resting_air * fraction

    exertion_effect = total - dose_flat_conc
    concentration_effect = total - dose_flat_ve

    # ---- hourly -----------------------------------------------------------
    hourly: dict[int, dict] = {}
    for s in steps:
        h = hourly.setdefault(
            s.start.hour,
            {"hour": s.start.hour, "deposited_ug": 0.0, "pm25": 0.0,
             "minutes": 0.0, "met": 0.0, "label": ""},
        )
        h["deposited_ug"] += s.deposited_ug.get("pm2_5", 0.0)
        h["pm25"] += s.breathed.get("pm2_5", 0.0) * s.minutes
        h["met"] += s.met * s.minutes
        h["minutes"] += s.minutes
        if not h["label"]:
            h["label"] = s.label
    for h in hourly.values():
        m = max(h["minutes"], 1e-9)
        h["pm25"] /= m
        h["met"] /= m

    activity_items = make_items(activity_bucket)
    micro_items = make_items(micro_bucket)
    source_items = make_items(source_bucket)
    pathway_items = make_items(pathway_bucket)

    top = activity_items[0] if activity_items else None
    headline = ""
    if top is not None:
        scope = "this commute" if trip_scope else "today"
        headline = (
            f"{top.share * 100:.0f}% of {scope}'s deposited dose came from "
            f"{top.minutes:.0f} minutes of {top.label.lower()}"
        )
        if not trip_scope and top.minutes / total_minutes < 0.25:
            headline += (
                f" - just {top.minutes / total_minutes * 100:.0f}% of your day"
            )
        headline += "."

    return ExactAttribution(
        total_deposited_ug=total,
        by_activity=activity_items,
        by_micro_environment=micro_items,
        by_source=source_items,
        by_emission_pathway=pathway_items,
        by_hour=sorted(hourly.values(), key=lambda h: h["hour"]),
        by_lung_region=region_items,
        concentration_vs_exertion={
            "total_ug": total,
            "attributable_to_exertion_ug": float(max(0.0, exertion_effect)),
            "attributable_to_concentration_variation_ug": float(
                max(0.0, concentration_effect)
            ),
            "exertion_share": float(np.clip(exertion_effect / total, 0.0, 1.0)),
            "explanation": (
                "Holding the air quality flat at the daily mean would have changed "
                f"your dose by {abs(exertion_effect):.0f} ug; breathing at rest all "
                f"day would have changed it by {abs(concentration_effect):.0f} ug. "
                "The larger of the two is what you should act on."
            ),
        },
        headline=headline,
    )


# ---------------------------------------------------------------------------
# Counterfactual menu
# ---------------------------------------------------------------------------

@dataclass
class Counterfactual:
    key: str
    title: str
    description: str
    delta_ug: float
    delta_percent: float
    feasibility: str
    category: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


#: Realistic interventions, each expressed as a transformation of the walk.
#: Deliberately excludes "move house" and "buy an air purifier for every room" -
#: a recommendation nobody can act on today is not a recommendation.
INTERVENTIONS: tuple[dict, ...] = (
    {
        "key": "shift_commute_later",
        "title": "Leave 45 minutes later",
        "description": "Departing after the morning traffic peak and the overnight inversion has lifted.",
        "category": "timing",
        "feasibility": "easy",
    },
    {
        "key": "shift_commute_earlier",
        "title": "Leave 40 minutes earlier",
        "description": "Beating the build-up of the morning rush, at the cost of a lower mixing layer.",
        "category": "timing",
        "feasibility": "easy",
    },
    {
        "key": "switch_to_recirculation",
        "title": "Switch the car to recirculation",
        "description": "Closing the fresh-air intake in traffic cuts in-cabin PM2.5 by roughly 60 %.",
        "category": "micro-environment",
        "feasibility": "trivial",
    },
    {
        "key": "quieter_route",
        "title": "Take the residential route",
        "description": "Slightly longer, but away from the arterial road that dominates your dose.",
        "category": "route",
        "feasibility": "easy",
    },
    {
        "key": "indoor_workout",
        "title": "Move the workout indoors",
        "description": "Exercise multiplies your dose rate; doing it in filtered air removes most of that.",
        "category": "activity",
        "feasibility": "moderate",
    },
    {
        "key": "ease_the_pace",
        "title": "Ride at an easier pace",
        "description": "Dropping from 19 km/h to 14 km/h cuts minute ventilation by about a third.",
        "category": "activity",
        "feasibility": "easy",
    },
    {
        "key": "kitchen_extraction",
        "title": "Use the extractor fan while cooking",
        "description": "Cooking is often the single biggest indoor PM peak of the day.",
        "category": "micro-environment",
        "feasibility": "trivial",
    },
    {
        "key": "home_filtration",
        "title": "Run a HEPA purifier in the bedroom",
        "description": "Eight sleeping hours at a lower concentration is a large share of the daily total.",
        "category": "micro-environment",
        "feasibility": "moderate",
    },
)


def counterfactual_menu(
    result: ExposureResult, attribution: ExactAttribution
) -> list[Counterfactual]:
    """
    Estimate the effect of each intervention analytically from the walk.

    Every estimate reuses the *actual* simulated steps rather than a generic
    rule of thumb, so an intervention that is irrelevant to this person's day
    correctly comes out near zero rather than quoting a textbook figure.
    """
    steps = result.steps
    total = attribution.total_deposited_ug
    if total <= 0:
        return []

    out: list[Counterfactual] = []

    def add(spec: dict, delta: float) -> None:
        if abs(delta) < 0.5:
            return
        out.append(
            Counterfactual(
                key=spec["key"],
                title=spec["title"],
                description=spec["description"],
                delta_ug=float(delta),
                delta_percent=float(100.0 * delta / total),
                feasibility=spec["feasibility"],
                category=spec["category"],
            )
        )

    by_key = {s["key"]: s for s in INTERVENTIONS}

    # --- timing shifts: re-price the commute at a different hour's air ------
    hourly_conc = {h["hour"]: h["pm25"] for h in attribution.by_hour}
    commute_steps = [s for s in steps if s.moving]
    for spec_key, offset in (("shift_commute_later", 1), ("shift_commute_earlier", -1)):
        delta = 0.0
        for s in commute_steps:
            here = s.breathed.get("pm2_5", 0.0)
            there = hourly_conc.get((s.start.hour + offset) % 24)
            if there is None or here <= 0:
                continue
            ratio = there / here
            delta += s.deposited_ug.get("pm2_5", 0.0) * (1.0 - ratio)
        add(by_key[spec_key], delta)

    # --- car recirculation ---------------------------------------------------
    car_steps = [s for s in steps if s.micro_environment == "car_fresh"]
    if car_steps:
        fresh = MICRO_ENVIRONMENTS["car_fresh"].factors["pm2_5"]
        recirc = MICRO_ENVIRONMENTS["car_recirc"].factors["pm2_5"]
        delta = sum(
            s.deposited_ug.get("pm2_5", 0.0) * (1.0 - recirc / fresh) for s in car_steps
        )
        add(by_key["switch_to_recirculation"], delta)

    # --- quieter route: strip the resolved traffic increment -----------------
    if commute_steps:
        delta = 0.0
        for s in commute_steps:
            hyper = s.hyperlocal.get("attribution", {})
            traffic = float(hyper.get("traffic", {}).get("pm2_5", 0.0))
            canyon = float(hyper.get("street_canyon", {}).get("pm2_5", 0.0))
            outdoor = max(s.ambient.get("pm2_5", 0.0), 1e-9)
            avoidable = max(0.0, traffic + canyon) / outdoor
            # A residential detour removes most, never all, of the road signal.
            delta += s.deposited_ug.get("pm2_5", 0.0) * avoidable * 0.62
        add(by_key["quieter_route"], delta)

    # --- outdoor exercise -> indoor -----------------------------------------
    outdoor_exercise = [
        s
        for s in steps
        if ACTIVITIES[s.activity].outdoor and ACTIVITIES[s.activity].met >= 4.0
    ]
    if outdoor_exercise:
        gym_factor = MICRO_ENVIRONMENTS["gym"].factors["pm2_5"]
        gym_source = MICRO_ENVIRONMENTS["gym"].indoor_source.get("pm2_5", 0.0)
        delta = 0.0
        for s in outdoor_exercise:
            outdoor = s.ambient.get("pm2_5", 0.0)
            indoor = outdoor * gym_factor + gym_source
            breathed = max(s.breathed.get("pm2_5", 0.0), 1e-9)
            delta += s.deposited_ug.get("pm2_5", 0.0) * (1.0 - indoor / breathed)
        add(by_key["indoor_workout"], delta)

        # Easing the pace: dose scales with minute ventilation, which scales
        # roughly linearly with MET at these intensities.
        delta = 0.0
        for s in outdoor_exercise:
            target_met = max(3.5, s.met * 0.68)
            delta += s.deposited_ug.get("pm2_5", 0.0) * (1.0 - target_met / s.met) * 0.85
        add(by_key["ease_the_pace"], delta)

    # --- kitchen extraction ---------------------------------------------------
    cooking = [s for s in steps if s.micro_environment == "kitchen_cooking"]
    if cooking:
        source = MICRO_ENVIRONMENTS["kitchen_cooking"].indoor_source.get("pm2_5", 0.0)
        delta = 0.0
        for s in cooking:
            breathed = max(s.breathed.get("pm2_5", 0.0), 1e-9)
            # A working extractor removes ~70 % of the cooking source term.
            delta += s.deposited_ug.get("pm2_5", 0.0) * (0.70 * source / breathed)
        add(by_key["kitchen_extraction"], delta)

    # --- home filtration -------------------------------------------------------
    home = [s for s in steps if s.micro_environment == "home"]
    if home:
        base = MICRO_ENVIRONMENTS["home"]
        filtered = MICRO_ENVIRONMENTS["home_filtered"]
        delta = 0.0
        for s in home:
            outdoor = s.ambient.get("pm2_5", 0.0)
            before = max(
                outdoor * base.factors["pm2_5"] + base.indoor_source.get("pm2_5", 0.0), 1e-9
            )
            after = outdoor * filtered.factors["pm2_5"] + filtered.indoor_source.get("pm2_5", 0.0)
            delta += s.deposited_ug.get("pm2_5", 0.0) * (1.0 - after / before)
        add(by_key["home_filtration"], delta)

    out.sort(key=lambda c: -c.delta_ug)
    return out
