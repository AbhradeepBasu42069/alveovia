"""
The exposure walk: where behaviour, atmosphere and physiology finally meet.

For every step of the day the walker asks four questions in order:

    Where are they?        -> position along the routine's timeline
    What is in the air?    -> regional field, downscaled to that exact point,
                              then filtered by the micro-environment they are in
    How hard are they      -> minute ventilation, tidal volume and breathing
    breathing?                route from the activity's MET
    Where does it land?    -> ICRP/multi-path deposition per airway generation

and then hands the answer to the twin's state engine as a piecewise-constant
deposition episode.

The output is deliberately not just a number. Every step carries its own
attribution - how much of this microgram came from the arterial road, how much
from the nocturnal inversion, how much from the user's own kitchen - because
"your exposure was 61" is useless and "38 % of today's dose came from 41
minutes of cycling on Ring Road" is actionable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Sequence

import numpy as np

from ..concentrations import enrich_concentrations
from ..data.openmeteo import EnvironmentField
from ..data.osm import RoadNetwork, haversine_m
from ..fusion.hyperlocal import HyperlocalResult, downscale
from ..physiology.constants import (
    ACTIVITIES,
    GAS_POLLUTANTS,
    MICRO_ENVIRONMENTS,
    PARTICLE_POLLUTANTS,
    POLLUTANTS,
    REGION_GENERATIONS,
    SOURCE_LABELS,
    LungRegion,
)
from ..physiology.deposition import DepositionResult, compute_deposition
from ..physiology.ventilation import Subject, VentilationState, ventilation_for_activity
from ..twin.engine import DepositionInput, LungTwinEngine
from ..model_options import OPTIONS, correct_regional
from .routine import Routine, TimelineSlot, expand_routine

__all__ = ["ExposureStep", "ExposureResult", "ExposureWalker"]

#: Along-path spacing of exposure samples for moving slots, metres. Without it
#: a short trip is integrated at its origin alone and two different roads
#: between the same end points cannot receive different doses.
SPATIAL_STEP_M: float = 500.0
MAX_SPATIAL_STEPS: int = 48


@dataclass
class ExposureStep:
    """One integration step of the exposure walk."""

    start: datetime
    end: datetime
    minutes: float
    latitude: float
    longitude: float
    activity: str
    activity_label: str
    micro_environment: str
    label: str
    moving: bool

    #: Concentration actually breathed, after downscaling and infiltration.
    breathed: dict[str, float]
    #: Outdoor concentration at the same point and time, for comparison.
    ambient: dict[str, float]

    met: float
    minute_ventilation_l_min: float
    tidal_volume_l: float
    breathing_frequency: float
    oral_fraction: float

    air_volume_m3: float
    inhaled_ug: dict[str, float]
    deposited_ug: dict[str, float]
    regional_deposition_ug: dict[str, float]
    per_generation_ug: list[float]

    deposition_fraction: float
    source_mix: dict[str, float]
    oxidative_potential: float
    redox_dose: float
    hyperlocal: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["start"] = self.start.isoformat()
        d["end"] = self.end.isoformat()
        return d


@dataclass
class ExposureResult:
    """A full simulated period."""

    steps: list[ExposureStep]
    subject: Subject
    total_inhaled_ug: dict[str, float] = field(default_factory=dict)
    total_deposited_ug: dict[str, float] = field(default_factory=dict)
    regional_deposited_ug: dict[str, float] = field(default_factory=dict)
    per_generation_ug: list[float] = field(default_factory=list)
    total_air_m3: float = 0.0
    time_weighted_pm25: float = 0.0
    dose_weighted_pm25: float = 0.0
    activity_breakdown: list[dict] = field(default_factory=list)
    micro_environment_breakdown: list[dict] = field(default_factory=list)
    source_breakdown: list[dict] = field(default_factory=list)
    hourly_profile: list[dict] = field(default_factory=list)
    peak_step: dict | None = None

    def as_dict(self, include_steps: bool = True) -> dict:
        return {
            "total_inhaled_ug": self.total_inhaled_ug,
            "total_deposited_ug": self.total_deposited_ug,
            "regional_deposited_ug": self.regional_deposited_ug,
            "per_generation_ug": self.per_generation_ug,
            "total_air_m3": self.total_air_m3,
            "time_weighted_pm25": self.time_weighted_pm25,
            "dose_weighted_pm25": self.dose_weighted_pm25,
            "activity_breakdown": self.activity_breakdown,
            "micro_environment_breakdown": self.micro_environment_breakdown,
            "source_breakdown": self.source_breakdown,
            "hourly_profile": self.hourly_profile,
            "peak_step": self.peak_step,
            "steps": [s.as_dict() for s in self.steps] if include_steps else [],
        }


class ExposureWalker:
    """
    Integrates a routine against an environmental field for a subject.

    The walker is deliberately stateless with respect to the twin: it produces
    :class:`~pneuma.twin.engine.DepositionInput` episodes, and the caller
    decides whether to feed them into a fresh twin or an existing one carrying
    a lifetime of history.
    """

    def __init__(
        self,
        subject: Subject,
        field: EnvironmentField,
        network: RoadNetwork,
        sample_points: Sequence[tuple[float, float]],
        step_minutes: int = 10,
    ) -> None:
        self.subject = subject
        self.field = field
        self.network = network
        self.sample_points = list(sample_points)
        self.step_minutes = step_minutes
        self._ventilation_cache: dict[tuple[str, float], VentilationState] = {}
        self._deposition_cache: dict[tuple, DepositionResult] = {}

    # ------------------------------------------------------------------

    def _nearest_sample(self, point: tuple[float, float]) -> int:
        if not self.sample_points:
            return 0
        best, best_d = 0, math.inf
        for i, p in enumerate(self.sample_points):
            d = haversine_m(point, p)
            if d < best_d:
                best, best_d = i, d
        return best

    def _ventilation(self, activity: str) -> VentilationState:
        key = (activity, self.subject.weight_kg)
        if key not in self._ventilation_cache:
            self._ventilation_cache[key] = ventilation_for_activity(
                activity, self.subject
            )
        return self._ventilation_cache[key]

    def _deposition(
        self, pollutant: str, activity: str, dominant_source: str, humidity: float
    ) -> DepositionResult:
        """
        Deposition fractions depend only on the breathing state, the subject and
        the aerosol's size/hygroscopicity - never on concentration. Caching on
        those keys turns hundreds of calls per simulated day into a handful.
        """
        humidity_bucket = round(humidity, 1)
        key = (pollutant, activity, dominant_source, humidity_bucket)
        cached = self._deposition_cache.get(key)
        if cached is not None:
            return cached
        meta = POLLUTANTS[pollutant]
        result = compute_deposition(
            mass_median_diameter_um=meta.median_diameter_um or 1.0,
            gsd=meta.gsd or 2.0,
            ventilation=self._ventilation(activity),
            subject=self.subject,
            dominant_source=dominant_source,
            relative_humidity_ambient=humidity_bucket,
        )
        self._deposition_cache[key] = result
        return result

    # ------------------------------------------------------------------

    def walk(
        self,
        timeline: Sequence[TimelineSlot],
        engine: LungTwinEngine | None = None,
    ) -> ExposureResult:
        """Integrate the timeline, optionally advancing a twin as we go."""
        steps: list[ExposureStep] = []

        for slot in with_bus_access(timeline):
            steps.extend(self._walk_slot(slot))

        result = self._aggregate(steps)

        if engine is not None:
            for step in steps:
                days = step.minutes / (60.0 * 24.0)
                engine.note_inhaled(step.inhaled_ug.get("pm2_5", 0.0))
                engine.advance(
                    DepositionInput(
                        duration_days=days,
                        regional_ug_per_day={
                            k: v / max(days, 1e-9)
                            for k, v in step.regional_deposition_ug.items()
                        },
                        gas_concentrations={
                            g: step.breathed.get(g, 0.0) for g in GAS_POLLUTANTS
                        },
                        source_mix=step.source_mix,
                        label=step.label,
                    )
                )
                engine.add_generation_deposit(np.asarray(step.per_generation_ug))
                engine.decay_generation_map(days)

        return result

    def _walk_slot(self, slot: TimelineSlot) -> list[ExposureStep]:
        total_minutes = slot.duration_minutes
        if total_minutes <= 0:
            return []
        n_steps = max(1, int(math.ceil(total_minutes / self.step_minutes)))
        path_points = None
        if slot.moving and len(slot.path) >= 2:
            length_m = sum(
                haversine_m(slot.path[i], slot.path[i + 1]) for i in range(len(slot.path) - 1)
            )
            n_steps = max(n_steps, min(MAX_SPATIAL_STEPS, int(math.ceil(length_m / SPATIAL_STEP_M))))
            # Midpoint of each equal-length sub-interval of the path.
            path_points = slot.sample_points(2 * n_steps + 1)[1::2]
        elif slot.moving:
            path_points = slot.sample_points(n_steps)
        step_minutes = total_minutes / n_steps

        activity = ACTIVITIES[slot.activity]
        micro = MICRO_ENVIRONMENTS.get(slot.micro_environment, MICRO_ENVIRONMENTS["outdoor"])
        ventilation = self._ventilation(slot.activity)

        out: list[ExposureStep] = []
        for i in range(n_steps):
            start = slot.start + timedelta(minutes=step_minutes * i)
            end = start + timedelta(minutes=step_minutes)
            midpoint = start + timedelta(minutes=step_minutes / 2.0)
            point = path_points[i] if path_points else slot.path[0]

            sample_index = self._nearest_sample(point)
            regional = self.field.sample(sample_index, midpoint)
            if not regional:
                continue
            # Monitor-fitted correction of the regional CAMS field (if enabled).
            regional = correct_regional(regional, point)

            local = downscale(regional, point, self.network, midpoint)
            enriched = enrich_concentrations(local.concentrations, self.network, point)
            local = replace(local, concentrations=enriched)
            out.append(
                self._build_step(
                    slot, activity.key, micro.key, start, end, step_minutes,
                    point, regional, local, ventilation,
                )
            )
        return out

    def _build_step(
        self,
        slot: TimelineSlot,
        activity_key: str,
        micro_key: str,
        start: datetime,
        end: datetime,
        minutes: float,
        point: tuple[float, float],
        regional: dict[str, float],
        local: HyperlocalResult,
        ventilation: VentilationState,
    ) -> ExposureStep:
        activity = ACTIVITIES[activity_key]
        micro = MICRO_ENVIRONMENTS[micro_key]

        # ---- what is actually breathed ---------------------------------
        # Outdoor field -> micro-environment filtering -> proximity to source.
        # The proximity factor represents standing in the traffic lane rather
        # than at the receptor point the dispersion model resolved: a cyclist
        # is inside the plume, not beside it.
        breathed: dict[str, float] = {}
        ambient: dict[str, float] = {}
        for pollutant in POLLUTANTS:
            outdoor = float(local.concentrations.get(pollutant, 0.0))
            ambient[pollutant] = outdoor
            factor = min(1.0, micro.factors.get(pollutant, 1.0) * OPTIONS.m("infiltration")) \
                if micro_key != "outdoor" else 1.0
            indoor_source = micro.indoor_source.get(pollutant, 0.0) * OPTIONS.m("indoor_source")
            value = outdoor * factor + indoor_source
            proximity = 1.0 + (activity.proximity_factor - 1.0) * OPTIONS.m("proximity")
            if activity.outdoor and micro_key == "outdoor":
                value *= proximity
            elif micro_key in ("car_fresh", "bus", "car_recirc"):
                # In-cabin occupants sit in the plume of the vehicle ahead.
                value *= 1.0 + 0.35 * (proximity - 1.0)
            if pollutant in PARTICLE_POLLUTANTS:
                # Respiratory protection (total inward leakage), if worn.
                value *= OPTIONS.mask_penetration
            breathed[pollutant] = max(0.0, value)

        source_mix = self._infer_source_mix(local, breathed, regional, micro_key)
        dominant_source = max(source_mix, key=source_mix.get) if source_mix else "traffic"
        humidity = float(regional.get("relative_humidity_2m", 55.0)) / 100.0

        # ---- ventilation and dose --------------------------------------
        air_m3 = ventilation.minute_ventilation_l_min * minutes / 1000.0

        inhaled: dict[str, float] = {}
        deposited: dict[str, float] = {}
        regional_dep: dict[str, float] = {
            LungRegion.EXTRATHORACIC.value: 0.0,
            LungRegion.BRONCHIAL.value: 0.0,
            LungRegion.BRONCHIOLAR.value: 0.0,
            LungRegion.ALVEOLAR.value: 0.0,
        }
        per_generation = np.zeros(24)
        deposition_fraction = 0.0

        for pollutant in PARTICLE_POLLUTANTS:
            conc = breathed.get(pollutant, 0.0)
            if conc <= 0:
                inhaled[pollutant] = 0.0
                deposited[pollutant] = 0.0
                continue
            # PM10 mass includes PM2.5; only the coarse difference is new mass.
            if pollutant == "pm10":
                conc = max(0.0, conc - breathed.get("pm2_5", 0.0))
            dep = self._deposition(pollutant, activity_key, dominant_source, humidity)
            mass_in = conc * air_m3
            inhaled[pollutant] = mass_in
            deposited[pollutant] = mass_in * dep.total
            for region, frac in dep.regional.items():
                regional_dep[region] = regional_dep.get(region, 0.0) + mass_in * frac
            per_generation += mass_in * dep.per_generation
            if pollutant == "pm2_5":
                deposition_fraction = dep.total

        for gas in GAS_POLLUTANTS:
            inhaled[gas] = breathed.get(gas, 0.0) * air_m3
            # Reactive gases are absorbed with high efficiency; the fraction
            # reflects solubility, which controls how far down the tract they
            # penetrate before being scrubbed.
            uptake = {"no2": 0.75, "o3": 0.85, "so2": 0.95, "co": 0.30}[gas]
            deposited[gas] = inhaled[gas] * uptake

        from ..physiology.constants import (
            DEFAULT_OXIDATIVE_POTENTIAL,
            OXIDATIVE_POTENTIAL_DTT,
            REDOX_REGION_WEIGHT,
        )

        op = (
            sum(
                OXIDATIVE_POTENTIAL_DTT.get(s, DEFAULT_OXIDATIVE_POTENTIAL) * w
                for s, w in source_mix.items()
            )
            / max(sum(source_mix.values()), 1e-9)
            if source_mix
            else DEFAULT_OXIDATIVE_POTENTIAL
        )
        redox = op * sum(
            REDOX_REGION_WEIGHT.get(r, 0.5) * m for r, m in regional_dep.items()
        )

        return ExposureStep(
            start=start,
            end=end,
            minutes=minutes,
            latitude=point[0],
            longitude=point[1],
            activity=activity_key,
            activity_label=activity.label,
            micro_environment=micro_key,
            label=slot.label,
            moving=slot.moving,
            breathed=breathed,
            ambient=ambient,
            met=ventilation.met,
            minute_ventilation_l_min=ventilation.minute_ventilation_l_min,
            tidal_volume_l=ventilation.tidal_volume_l,
            breathing_frequency=ventilation.breathing_frequency,
            oral_fraction=ventilation.oral_fraction,
            air_volume_m3=air_m3,
            inhaled_ug=inhaled,
            deposited_ug=deposited,
            regional_deposition_ug=regional_dep,
            per_generation_ug=[float(x) for x in per_generation],
            deposition_fraction=deposition_fraction,
            source_mix=source_mix,
            oxidative_potential=op,
            redox_dose=redox,
            hyperlocal=local.as_dict(),
        )

    # ------------------------------------------------------------------

    @staticmethod
    def _infer_source_mix(
        local: HyperlocalResult,
        breathed: dict[str, float],
        regional: dict[str, float],
        micro_key: str,
    ) -> dict[str, float]:
        """
        A fast physical prior on the source mix for this step.

        This is the deterministic fallback used before the learned
        fingerprinting model has an opinion, and it is also the feature the
        learned model is trained to improve on. It reads the same evidence a
        receptor modeller would: the fine/coarse split, the NO2 and SO2
        levels, the ozone concentration as a proxy for photochemical age, and
        the fraction of the local signal that the dispersion model attributed
        to nearby roads.
        """
        pm25 = max(breathed.get("pm2_5", 0.0), 1e-6)
        pm10 = max(breathed.get("pm10", pm25), pm25)
        fine_fraction = min(1.0, pm25 / pm10)
        no2 = breathed.get("no2", 0.0)
        so2 = breathed.get("so2", 0.0)
        o3 = breathed.get("o3", 0.0)

        traffic_share = 0.0
        total_local = sum(max(v, 0.0) for v in local.concentrations.values()) or 1.0
        traffic_pm = local.traffic_increment.get("pm2_5", 0.0) + local.canyon_increment.get("pm2_5", 0.0)
        if pm25 > 0:
            traffic_share = min(1.0, max(0.0, traffic_pm / pm25))

        scores = {
            "traffic": 0.6 * traffic_share + 0.5 * min(1.0, no2 / 60.0) + 0.3 * fine_fraction,
            "biomass_burning": 0.9 * max(0.0, fine_fraction - 0.72)
            + 0.4 * max(0.0, 1.0 - no2 / 40.0) * min(1.0, pm25 / 60.0),
            "industrial": 1.1 * min(1.0, so2 / 25.0)
            + 0.3 * local.industrial_increment.get("pm2_5", 0.0) / max(pm25, 1.0),
            "road_dust": 1.2 * max(0.0, 0.55 - fine_fraction) + 0.3 * traffic_share,
            "construction_dust": 1.0 * max(0.0, 0.45 - fine_fraction),
            "secondary_photochemical": 0.7 * min(1.0, o3 / 110.0) * fine_fraction
            + 0.3 * max(0.0, 1.0 - traffic_share),
        }

        if micro_key == "metro_underground":
            # Underground rail aerosol is its own thing: iron-rich abrasion
            # dust, coarse-mode dominated, unrelated to street traffic.
            scores = {k: v * 0.3 for k, v in scores.items()}
            scores["road_dust"] += 1.4
            scores["industrial"] += 0.5
        elif micro_key == "kitchen_cooking":
            scores = {k: v * 0.45 for k, v in scores.items()}
            scores["biomass_burning"] += 1.6

        total = sum(max(v, 0.0) for v in scores.values())
        if total <= 0:
            return {"traffic": 1.0}
        return {k: max(v, 0.0) / total for k, v in scores.items()}

    # ------------------------------------------------------------------

    def _aggregate(self, steps: Sequence[ExposureStep]) -> ExposureResult:
        result = ExposureResult(steps=list(steps), subject=self.subject)
        if not steps:
            return result

        totals_in: dict[str, float] = {}
        totals_dep: dict[str, float] = {}
        regional: dict[str, float] = {}
        per_gen = np.zeros(24)
        total_air = 0.0
        total_minutes = 0.0
        conc_time = 0.0
        conc_dose = 0.0
        dose_total = 0.0

        by_activity: dict[str, dict] = {}
        by_micro: dict[str, dict] = {}
        by_source: dict[str, float] = {}
        by_hour: dict[int, dict] = {}

        for s in steps:
            for k, v in s.inhaled_ug.items():
                totals_in[k] = totals_in.get(k, 0.0) + v
            for k, v in s.deposited_ug.items():
                totals_dep[k] = totals_dep.get(k, 0.0) + v
            for k, v in s.regional_deposition_ug.items():
                regional[k] = regional.get(k, 0.0) + v
            per_gen += np.asarray(s.per_generation_ug)
            total_air += s.air_volume_m3
            total_minutes += s.minutes
            conc_time += s.breathed.get("pm2_5", 0.0) * s.minutes

            pm_dep = s.deposited_ug.get("pm2_5", 0.0)
            dose_total += pm_dep
            conc_dose += s.breathed.get("pm2_5", 0.0) * pm_dep

            a = by_activity.setdefault(
                s.activity,
                {"activity": s.activity, "label": s.activity_label,
                 "minutes": 0.0, "deposited_ug": 0.0, "inhaled_ug": 0.0,
                 "air_m3": 0.0, "mean_pm25": 0.0, "_conc": 0.0},
            )
            a["minutes"] += s.minutes
            a["deposited_ug"] += pm_dep
            a["inhaled_ug"] += s.inhaled_ug.get("pm2_5", 0.0)
            a["air_m3"] += s.air_volume_m3
            a["_conc"] += s.breathed.get("pm2_5", 0.0) * s.minutes

            m = by_micro.setdefault(
                s.micro_environment,
                {"micro_environment": s.micro_environment,
                 "label": MICRO_ENVIRONMENTS[s.micro_environment].label,
                 "minutes": 0.0, "deposited_ug": 0.0, "mean_pm25": 0.0, "_conc": 0.0},
            )
            m["minutes"] += s.minutes
            m["deposited_ug"] += pm_dep
            m["_conc"] += s.breathed.get("pm2_5", 0.0) * s.minutes

            for src, w in s.source_mix.items():
                by_source[src] = by_source.get(src, 0.0) + w * pm_dep

            hour = s.start.hour
            h = by_hour.setdefault(
                hour,
                {"hour": hour, "deposited_ug": 0.0, "pm25": 0.0, "minutes": 0.0,
                 "ventilation": 0.0, "met": 0.0},
            )
            h["deposited_ug"] += pm_dep
            h["pm25"] += s.breathed.get("pm2_5", 0.0) * s.minutes
            h["ventilation"] += s.minute_ventilation_l_min * s.minutes
            h["met"] += s.met * s.minutes
            h["minutes"] += s.minutes

        for a in by_activity.values():
            a["mean_pm25"] = a.pop("_conc") / max(a["minutes"], 1e-9)
        for m in by_micro.values():
            m["mean_pm25"] = m.pop("_conc") / max(m["minutes"], 1e-9)
        for h in by_hour.values():
            mins = max(h["minutes"], 1e-9)
            h["pm25"] /= mins
            h["ventilation"] /= mins
            h["met"] /= mins

        peak = max(steps, key=lambda s: s.deposited_ug.get("pm2_5", 0.0))

        result.total_inhaled_ug = totals_in
        result.total_deposited_ug = totals_dep
        result.regional_deposited_ug = regional
        result.per_generation_ug = [float(x) for x in per_gen]
        result.total_air_m3 = total_air
        result.time_weighted_pm25 = conc_time / max(total_minutes, 1e-9)
        result.dose_weighted_pm25 = conc_dose / max(dose_total, 1e-9)
        result.activity_breakdown = sorted(
            by_activity.values(), key=lambda x: -x["deposited_ug"]
        )
        result.micro_environment_breakdown = sorted(
            by_micro.values(), key=lambda x: -x["deposited_ug"]
        )
        result.source_breakdown = sorted(
            (
                {
                    "source": k,
                    "label": SOURCE_LABELS.get(k, k),
                    "deposited_ug": v,
                    "share": v / max(dose_total, 1e-9),
                }
                for k, v in by_source.items()
            ),
            key=lambda x: -x["deposited_ug"],
        )
        result.hourly_profile = sorted(by_hour.values(), key=lambda x: x["hour"])
        result.peak_step = peak.as_dict()
        return result


def with_bus_access(timeline: Sequence[TimelineSlot]) -> list[TimelineSlot]:
    """Add the walk to the stop, the wait and the walk from the stop to a bus ride.

    Bus passengers cannot choose the road their bus takes and spend part of
    the trip at the kerb. The ride keeps its start time; the access walk and
    wait precede it and the egress walk follows it, all at kerbside points
    (origin and destination of the ride).
    """
    out: list[TimelineSlot] = []
    for slot in timeline:
        if not (slot.moving and slot.activity == "bus" and len(slot.path) >= 2):
            out.append(slot)
            continue
        walk, wait, egress = OPTIONS.bus_access_walk_min, OPTIONS.bus_wait_min, OPTIONS.bus_egress_walk_min
        t = slot.start - timedelta(minutes=walk + wait)
        if walk > 0:
            out.append(replace(slot, start=t, end=t + timedelta(minutes=walk), activity="walk",
                               micro_environment="outdoor", path=[slot.path[0]], moving=False,
                               label=f"{slot.label} (walk to stop)"))
        if wait > 0:
            t2 = t + timedelta(minutes=walk)
            out.append(replace(slot, start=t2, end=t2 + timedelta(minutes=wait), activity="standing",
                               micro_environment="outdoor", path=[slot.path[0]], moving=False,
                               label=f"{slot.label} (wait at stop)"))
        out.append(slot)
        if egress > 0:
            out.append(replace(slot, start=slot.end, end=slot.end + timedelta(minutes=egress), activity="walk",
                               micro_environment="outdoor", path=[slot.path[-1]], moving=False,
                               label=f"{slot.label} (walk from stop)"))
    return out


def simulate_day(
    subject: Subject,
    routine: Routine,
    day: date,
    field: EnvironmentField,
    network: RoadNetwork,
    sample_points: Sequence[tuple[float, float]],
    engine: LungTwinEngine | None = None,
    route_geometries: dict[int, list[tuple[float, float]]] | None = None,
    route_durations: dict[int, float] | None = None,
    step_minutes: int = 10,
    fill_gaps: bool = True,
) -> tuple[ExposureResult, list[TimelineSlot]]:
    """Convenience wrapper: expand a routine for a day and walk it."""
    timeline = expand_routine(
        routine, day, route_geometries, route_durations, fill_gaps=fill_gaps
    )
    walker = ExposureWalker(subject, field, network, sample_points, step_minutes)
    return walker.walk(timeline, engine), timeline
