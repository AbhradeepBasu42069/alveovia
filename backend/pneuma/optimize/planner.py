"""
Behavioural optimisation: the smallest change that buys the most clean air.

Framing this as "minimise dose" alone produces useless advice - the optimum of
that objective is to never leave the house. The real problem is bi-objective:

    minimise   deposited alveolar dose
    minimise   disruption to the day the person actually wants to live

so the planner returns a **Pareto front** rather than a single answer, and the
interface lets the user pick their own trade-off. A plan that saves 40 % of the
dose for a 10-minute earlier alarm is a different proposition from one that
saves 55 % by giving up cycling, and only the user can rank them.

Candidates are evaluated by *re-running the physics*, not by applying a
heuristic discount. Each candidate day is a genuine second simulation against
the same forecast field, so the numbers quoted are the model's real answer for
that alternative day.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Callable, Sequence

import numpy as np

from ..data.openmeteo import EnvironmentField
from ..data.osm import RoadNetwork
from ..physiology.constants import ACTIVITIES, MICRO_ENVIRONMENTS
from ..physiology.ventilation import Subject
from ..simulation.exposure import ExposureResult, ExposureWalker
from ..simulation.routine import Commute, Routine, expand_routine

__all__ = ["PlanCandidate", "OptimisationResult", "DayPlanner"]


#: Departure-time offsets explored, in minutes. Asymmetric on purpose: leaving
#: earlier usually means colder, more stable air with a lower mixing layer,
#: while leaving later usually means the inversion has broken but traffic has
#: peaked, so the objective is genuinely non-monotonic in this variable.
TIME_OFFSETS: tuple[int, ...] = (-60, -40, -20, 0, 20, 40, 60, 90)

#: Mode substitutions considered, keyed by the current mode.
MODE_ALTERNATIVES: dict[str, tuple[str, ...]] = {
    "cycle": ("cycle", "cycle_leisure", "metro", "bus", "drive"),
    "cycle_fast": ("cycle_fast", "cycle", "metro", "drive"),
    "cycle_leisure": ("cycle_leisure", "metro", "bus", "drive"),
    "walk": ("walk", "walk_slow", "bus", "metro"),
    "walk_brisk": ("walk_brisk", "walk", "bus", "metro"),
    "drive": ("drive", "metro", "bus", "cycle"),
    "bus": ("bus", "metro", "drive", "cycle"),
    "metro": ("metro", "train", "bus", "drive"),
}

#: Perceived cost of switching mode, in "inconvenience units". Calibrated so
#: that one unit is roughly equivalent to ten minutes of schedule shift.
MODE_SWITCH_COST: dict[tuple[str, str], float] = {
    ("cycle", "drive"): 3.5,
    ("cycle", "metro"): 2.5,
    ("cycle", "bus"): 2.8,
    ("cycle", "cycle_leisure"): 0.8,
    ("drive", "metro"): 3.0,
    ("drive", "cycle"): 3.2,
    ("drive", "bus"): 3.4,
    ("metro", "bus"): 1.6,
    ("metro", "drive"): 2.4,
    ("walk", "bus"): 1.4,
    ("walk_brisk", "walk"): 0.4,
}


@dataclass
class PlanChange:
    kind: str
    description: str
    detail: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class PlanCandidate:
    """One evaluated alternative day."""

    key: str
    changes: list[PlanChange]
    deposited_ug: float
    alveolar_ug: float
    redox_dose: float
    disruption: float
    time_shift_minutes: int
    outdoor_minutes: float
    exercise_minutes: float
    dose_reduction_ug: float = 0.0
    dose_reduction_percent: float = 0.0
    on_pareto_front: bool = False
    summary: str = ""

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["changes"] = [c.as_dict() for c in self.changes]
        return d


@dataclass
class OptimisationResult:
    baseline: PlanCandidate
    candidates: list[PlanCandidate] = field(default_factory=list)
    pareto_front: list[PlanCandidate] = field(default_factory=list)
    best_effort_free: PlanCandidate | None = None
    best_overall: PlanCandidate | None = None
    n_evaluated: int = 0

    def as_dict(self) -> dict:
        return {
            "baseline": self.baseline.as_dict(),
            "candidates": [c.as_dict() for c in self.candidates],
            "pareto_front": [c.as_dict() for c in self.pareto_front],
            "best_effort_free": self.best_effort_free.as_dict() if self.best_effort_free else None,
            "best_overall": self.best_overall.as_dict() if self.best_overall else None,
            "n_evaluated": self.n_evaluated,
        }


class DayPlanner:
    """Searches the space of realistic day variants against the physics engine."""

    def __init__(
        self,
        subject: Subject,
        field: EnvironmentField,
        network: RoadNetwork,
        sample_points: Sequence[tuple[float, float]],
        route_geometries: dict[int, list[tuple[float, float]]] | None = None,
        route_durations: dict[int, float] | None = None,
        step_minutes: int = 15,
    ) -> None:
        self.subject = subject
        self.field = field
        self.network = network
        self.sample_points = list(sample_points)
        self.route_geometries = route_geometries or {}
        self.route_durations = route_durations or {}
        self.step_minutes = step_minutes
        # One walker, reused: its deposition and ventilation caches are what
        # make evaluating fifty candidate days affordable.
        self._walker = ExposureWalker(
            subject, field, network, self.sample_points, step_minutes
        )

    # ------------------------------------------------------------------

    def _evaluate(self, routine: Routine, day: date) -> ExposureResult:
        timeline = expand_routine(
            routine, day, self.route_geometries, self.route_durations
        )
        return self._walker.walk(timeline, engine=None)

    @staticmethod
    def _summarise(result: ExposureResult) -> tuple[float, float, float, float, float]:
        deposited = result.total_deposited_ug.get("pm2_5", 0.0)
        alveolar = result.regional_deposited_ug.get("alveolar", 0.0)
        redox = sum(s.redox_dose for s in result.steps)
        outdoor = sum(
            s.minutes for s in result.steps if s.micro_environment == "outdoor"
        )
        exercise = sum(s.minutes for s in result.steps if s.met >= 4.0)
        return deposited, alveolar, redox, outdoor, exercise

    # ------------------------------------------------------------------

    def optimise(
        self,
        routine: Routine,
        day: date,
        max_candidates: int = 90,
        allow_mode_change: bool = True,
        allow_time_shift: bool = True,
        allow_micro_change: bool = True,
        protect_exercise: bool = True,
    ) -> OptimisationResult:
        """
        Enumerate and score realistic variants of the day.

        ``protect_exercise`` keeps candidates that eliminate physical activity
        out of the running. Substituting a bike commute for a car ride reduces
        inhaled dose and increases all-cause mortality risk; an optimiser that
        does not know this will confidently give harmful advice.
        """
        baseline_result = self._evaluate(routine, day)
        b_dep, b_alv, b_redox, b_out, b_ex = self._summarise(baseline_result)
        baseline = PlanCandidate(
            key="baseline",
            changes=[],
            deposited_ug=b_dep,
            alveolar_ug=b_alv,
            redox_dose=b_redox,
            disruption=0.0,
            time_shift_minutes=0,
            outdoor_minutes=b_out,
            exercise_minutes=b_ex,
            summary="Your day as planned.",
        )

        commutes = [
            (i, c) for i, c in enumerate(routine.commutes) if c.applies_on(day)
        ]

        time_options = TIME_OFFSETS if allow_time_shift else (0,)
        micro_options = (False, True) if allow_micro_change else (False,)

        mode_options: list[tuple[str, ...]] = []
        for _, c in commutes:
            if allow_mode_change:
                mode_options.append(MODE_ALTERNATIVES.get(c.mode, (c.mode,)))
            else:
                mode_options.append((c.mode,))

        candidates: list[PlanCandidate] = []
        seen: set[str] = set()
        evaluated = 0

        combos = itertools.product(time_options, micro_options, *mode_options)
        for combo in combos:
            if evaluated >= max_candidates:
                break
            offset, micro_swap = combo[0], combo[1]
            modes = combo[2:]

            if offset == 0 and not micro_swap and all(
                modes[i] == commutes[i][1].mode for i in range(len(commutes))
            ):
                continue

            key = f"t{offset}_m{int(micro_swap)}_" + "_".join(modes)
            if key in seen:
                continue
            seen.add(key)

            variant, changes, disruption = self._build_variant(
                routine, commutes, offset, modes, micro_swap
            )
            if variant is None:
                continue

            result = self._evaluate(variant, day)
            dep, alv, redox, out, ex = self._summarise(result)
            evaluated += 1

            if protect_exercise and ex < b_ex * 0.5 and b_ex > 15:
                # Do not recommend giving up exercise: the cardiovascular
                # benefit of active travel outweighs the inhalation penalty at
                # essentially all real-world urban concentrations.
                continue

            candidate = PlanCandidate(
                key=key,
                changes=changes,
                deposited_ug=dep,
                alveolar_ug=alv,
                redox_dose=redox,
                disruption=disruption,
                time_shift_minutes=offset,
                outdoor_minutes=out,
                exercise_minutes=ex,
                dose_reduction_ug=b_dep - dep,
                dose_reduction_percent=100.0 * (b_dep - dep) / max(b_dep, 1e-9),
            )
            candidate.summary = self._describe(candidate)
            candidates.append(candidate)

        candidates.sort(key=lambda c: -c.dose_reduction_ug)
        front = self._pareto_front(candidates)
        for c in front:
            c.on_pareto_front = True

        effort_free = next(
            (c for c in front if c.disruption <= 1.2 and c.dose_reduction_ug > 0), None
        )
        best_overall = front[0] if front else None
        if front:
            best_overall = max(front, key=lambda c: c.dose_reduction_ug)

        return OptimisationResult(
            baseline=baseline,
            candidates=candidates[:30],
            pareto_front=front,
            best_effort_free=effort_free,
            best_overall=best_overall,
            n_evaluated=evaluated,
        )

    # ------------------------------------------------------------------

    def _build_variant(
        self,
        routine: Routine,
        commutes: list[tuple[int, Commute]],
        offset_minutes: int,
        modes: Sequence[str],
        micro_swap: bool,
    ) -> tuple[Routine | None, list[PlanChange], float]:
        variant = copy.deepcopy(routine)
        changes: list[PlanChange] = []
        disruption = 0.0

        if offset_minutes:
            disruption += abs(offset_minutes) / 10.0
            for index, _ in commutes:
                c = variant.commutes[index]
                base = datetime.combine(date.today(), c.start)
                shifted = base + timedelta(minutes=offset_minutes)
                if shifted.date() != base.date():
                    return None, [], 0.0
                c.start = shifted.time()
            # Anchors that follow a shifted commute move with it.
            for anchor in variant.anchors:
                if anchor.activity in ("office", "gym", "sport"):
                    base = datetime.combine(date.today(), anchor.start)
                    shifted = base + timedelta(minutes=offset_minutes)
                    if shifted.date() == base.date():
                        anchor.start = shifted.time()
            direction = "later" if offset_minutes > 0 else "earlier"
            changes.append(
                PlanChange(
                    kind="timing",
                    description=f"Shift the commute {abs(offset_minutes)} minutes {direction}",
                    detail=(
                        "Later departures usually miss the overnight inversion but hit "
                        "peak traffic; the model weighs both against the actual forecast."
                    ),
                )
            )

        for slot, (index, original) in enumerate(commutes):
            new_mode = modes[slot]
            if new_mode == original.mode:
                continue
            variant.commutes[index].mode = new_mode
            cost = MODE_SWITCH_COST.get((original.mode, new_mode), 2.5)
            disruption += cost
            changes.append(
                PlanChange(
                    kind="mode",
                    description=(
                        f"Travel by {ACTIVITIES[new_mode].label.lower()} instead of "
                        f"{ACTIVITIES[original.mode].label.lower()}"
                    ),
                    detail=(
                        f"Changes both the concentration you sit in and how hard you "
                        f"breathe: {ACTIVITIES[original.mode].met:.1f} MET to "
                        f"{ACTIVITIES[new_mode].met:.1f} MET."
                    ),
                )
            )

        if micro_swap:
            swapped = False
            for place in variant.places.values():
                if place.micro_environment == "home":
                    place.micro_environment = "home_filtered"
                    swapped = True
            for index, commute in enumerate(variant.commutes):
                if commute.mode == "drive":
                    swapped = True
            if not swapped:
                return None, changes, disruption
            disruption += 0.8
            changes.append(
                PlanChange(
                    kind="micro-environment",
                    description="Filter the air where you spend the most time",
                    detail=(
                        "HEPA filtration at home and recirculation in the car. Cheap, "
                        "one-off changes that apply every single day."
                    ),
                )
            )

        return variant, changes, disruption

    # ------------------------------------------------------------------

    @staticmethod
    def _pareto_front(candidates: Sequence[PlanCandidate]) -> list[PlanCandidate]:
        """
        Non-dominated set over (dose reduction maximised, disruption minimised).
        """
        front: list[PlanCandidate] = []
        for c in candidates:
            if c.dose_reduction_ug <= 0:
                continue
            dominated = any(
                other.dose_reduction_ug >= c.dose_reduction_ug
                and other.disruption <= c.disruption
                and (
                    other.dose_reduction_ug > c.dose_reduction_ug
                    or other.disruption < c.disruption
                )
                for other in candidates
                if other is not c
            )
            if not dominated:
                front.append(c)
        front.sort(key=lambda c: c.disruption)
        return front

    @staticmethod
    def _describe(candidate: PlanCandidate) -> str:
        if candidate.dose_reduction_percent >= 1.0:
            verb = "cuts"
            magnitude = candidate.dose_reduction_percent
        elif candidate.dose_reduction_percent <= -1.0:
            verb = "raises"
            magnitude = -candidate.dose_reduction_percent
        else:
            return "Essentially no change to your deposited dose."
        effort = (
            "no real effort"
            if candidate.disruption < 1.0
            else "a small adjustment"
            if candidate.disruption < 3.0
            else "a significant change to your day"
        )
        return (
            f"{verb.capitalize()} deposited PM2.5 by {magnitude:.0f} % "
            f"({abs(candidate.dose_reduction_ug):.0f} ug) for {effort}."
        )
