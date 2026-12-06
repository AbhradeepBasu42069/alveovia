"""
Human behaviour modelling: the daily routine as a spatio-temporal object.

The proposal's insight is that you do not need a wearable to know where someone
is - you need to know what their week looks like. People are enormously
routine-driven, and a structured routine plus a routing engine reconstructs a
mobility trace that is good enough for exposure modelling and costs nothing in
hardware, battery or privacy.

This module defines that routine and expands it into a minute-resolved timeline
of (place, activity, micro-environment) triples that the exposure walker can
integrate over.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Literal, Sequence

from ..physiology.constants import ACTIVITIES, MICRO_ENVIRONMENTS

__all__ = [
    "Place",
    "Anchor",
    "Commute",
    "Routine",
    "TimelineSlot",
    "expand_routine",
    "DEMO_ROUTINES",
]

DayType = Literal["weekday", "weekend", "any"]


@dataclass
class Place:
    """A named location the person spends time at."""

    key: str
    label: str
    latitude: float
    longitude: float
    micro_environment: str = "home"

    @property
    def coords(self) -> tuple[float, float]:
        return (self.latitude, self.longitude)


@dataclass
class Anchor:
    """A stationary block of time at a place."""

    place_key: str
    start: time
    end: time
    activity: str = "office"
    day_type: DayType = "any"
    #: Optional micro-environment override (e.g. "kitchen_cooking" for an hour
    #: inside an otherwise "home" block).
    micro_environment: str | None = None
    label: str = ""

    def applies_on(self, day: date) -> bool:
        if self.day_type == "any":
            return True
        weekend = day.weekday() >= 5
        return (self.day_type == "weekend") == weekend


@dataclass
class Commute:
    """A movement between two places by a given mode."""

    origin_key: str
    destination_key: str
    start: time
    mode: str = "drive"
    #: Explicit duration in minutes. When None the router's estimate is used.
    duration_minutes: float | None = None
    day_type: DayType = "weekday"
    label: str = ""
    #: Index into the alternative routes returned by the router. Lets the
    #: optimiser propose "take the other road" and re-evaluate.
    route_choice: int = 0
    #: Explicit cabin micro-environment. Several vehicles share one activity
    #: (an open auto-rickshaw and a closed AC car are both "drive"), so the
    #: activity alone cannot tell fresh-air intake from recirculation.
    micro_environment_override: str | None = None

    @property
    def travel_mode(self) -> str:
        return {
            "walk": "walking", "walk_brisk": "walking", "walk_slow": "walking",
            "jog": "walking", "run": "walking",
            "cycle": "cycling", "cycle_fast": "cycling", "cycle_leisure": "cycling",
            "drive": "driving", "bus": "driving", "metro": "driving",
            "train": "driving", "motorbike": "driving",
        }.get(self.mode, "driving")

    @property
    def micro_environment(self) -> str:
        if self.micro_environment_override:
            return self.micro_environment_override
        return {
            "walk": "outdoor", "walk_brisk": "outdoor", "walk_slow": "outdoor",
            "jog": "outdoor", "run": "outdoor",
            "cycle": "outdoor", "cycle_fast": "outdoor", "cycle_leisure": "outdoor",
            "motorbike": "outdoor",
            "drive": "car_fresh", "bus": "bus",
            "metro": "metro_underground", "train": "metro_surface",
        }.get(self.mode, "outdoor")

    def applies_on(self, day: date) -> bool:
        if self.day_type == "any":
            return True
        weekend = day.weekday() >= 5
        return (self.day_type == "weekend") == weekend


@dataclass
class Routine:
    """A complete weekly behavioural profile."""

    places: dict[str, Place]
    anchors: list[Anchor] = field(default_factory=list)
    commutes: list[Commute] = field(default_factory=list)
    name: str = "My routine"
    timezone_offset_minutes: int = 0

    def home(self) -> Place:
        return self.places.get("home") or next(iter(self.places.values()))


@dataclass
class TimelineSlot:
    """One resolved interval of the day."""

    start: datetime
    end: datetime
    activity: str
    micro_environment: str
    #: Either a single point (stationary) or a polyline (in transit).
    path: list[tuple[float, float]]
    label: str
    moving: bool = False
    place_key: str = ""
    commute_index: int | None = None

    @property
    def duration_minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0

    def sample_points(self, n: int) -> list[tuple[float, float]]:
        from ..data.osm import resample_polyline

        if len(self.path) <= 1:
            return [self.path[0]] * max(1, n) if self.path else []
        return resample_polyline(self.path, n)


def _combine(day: date, t: time, tz_offset_minutes: int) -> datetime:
    naive = datetime.combine(day, t)
    return (naive - timedelta(minutes=tz_offset_minutes)).replace(tzinfo=timezone.utc)


def expand_routine(
    routine: Routine,
    day: date,
    route_geometries: dict[int, list[tuple[float, float]]] | None = None,
    route_durations: dict[int, float] | None = None,
    fill_gaps: bool = True,
) -> list[TimelineSlot]:
    """
    Expand a routine into a gap-free, non-overlapping timeline for one day.

    Commutes are inserted first because they are the events with the highest
    exposure intensity and the least flexibility; anchors then fill the space
    around them; anything left over is assigned to the home place with a
    sleep or rest activity depending on the hour.
    """
    tz = routine.timezone_offset_minutes
    route_geometries = route_geometries or {}
    route_durations = route_durations or {}
    day_start = _combine(day, time(0, 0), tz)
    day_end = day_start + timedelta(days=1)

    slots: list[TimelineSlot] = []

    # ---- commutes --------------------------------------------------------
    for i, commute in enumerate(routine.commutes):
        if not commute.applies_on(day):
            continue
        origin = routine.places.get(commute.origin_key)
        destination = routine.places.get(commute.destination_key)
        if origin is None or destination is None:
            continue

        duration = commute.duration_minutes
        if duration is None:
            duration = route_durations.get(i)
        if duration is None:
            # Fall back to a straight-line estimate at a mode-typical speed.
            from ..data.osm import haversine_m

            speed_kmh = {
                "walk": 4.8, "walk_brisk": 5.6, "walk_slow": 3.2,
                "jog": 8.0, "run": 11.0,
                "cycle": 17.0, "cycle_fast": 21.0, "cycle_leisure": 13.0,
                "drive": 24.0, "bus": 16.0, "metro": 32.0, "train": 45.0,
                "motorbike": 28.0,
            }.get(commute.mode, 22.0)
            dist_km = haversine_m(origin.coords, destination.coords) / 1000.0
            duration = max(4.0, dist_km / speed_kmh * 60.0)

        start = _combine(day, commute.start, tz)
        end = start + timedelta(minutes=duration)
        path = route_geometries.get(i) or [origin.coords, destination.coords]

        slots.append(
            TimelineSlot(
                start=start,
                end=end,
                activity=commute.mode,
                micro_environment=commute.micro_environment,
                path=path,
                label=commute.label
                or f"{origin.label} to {destination.label} by {ACTIVITIES[commute.mode].label.lower()}",
                moving=True,
                commute_index=i,
            )
        )

    # ---- anchors ---------------------------------------------------------
    for anchor in routine.anchors:
        if not anchor.applies_on(day):
            continue
        place = routine.places.get(anchor.place_key)
        if place is None:
            continue
        start = _combine(day, anchor.start, tz)
        end = _combine(day, anchor.end, tz)
        if end <= start:
            end += timedelta(days=1)
        slots.append(
            TimelineSlot(
                start=start,
                end=end,
                activity=anchor.activity,
                micro_environment=anchor.micro_environment or place.micro_environment,
                path=[place.coords],
                label=anchor.label or f"{ACTIVITIES[anchor.activity].label} at {place.label}",
                place_key=anchor.place_key,
            )
        )

    # ---- resolve overlaps: commutes win, then later anchors --------------
    slots.sort(key=lambda s: (not s.moving, s.start))
    resolved: list[TimelineSlot] = []
    for slot in slots:
        pieces = [(slot.start, slot.end)]
        for placed in resolved:
            next_pieces: list[tuple[datetime, datetime]] = []
            for a, b in pieces:
                if b <= placed.start or a >= placed.end:
                    next_pieces.append((a, b))
                    continue
                if a < placed.start:
                    next_pieces.append((a, placed.start))
                if b > placed.end:
                    next_pieces.append((placed.end, b))
            pieces = next_pieces
        for a, b in pieces:
            if (b - a).total_seconds() < 60:
                continue
            resolved.append(
                TimelineSlot(
                    start=a, end=b, activity=slot.activity,
                    micro_environment=slot.micro_environment, path=slot.path,
                    label=slot.label, moving=slot.moving,
                    place_key=slot.place_key, commute_index=slot.commute_index,
                )
            )

    resolved.sort(key=lambda s: s.start)

    if not fill_gaps:
        return [s for s in resolved if s.end > s.start]

    # ---- fill gaps with time at home -------------------------------------
    home = routine.home()
    filled: list[TimelineSlot] = []
    cursor = day_start
    for slot in resolved:
        if slot.start > cursor:
            filled.extend(_home_filler(cursor, slot.start, home, tz))
        filled.append(slot)
        cursor = max(cursor, slot.end)
    if cursor < day_end:
        filled.extend(_home_filler(cursor, day_end, home, tz))

    return [s for s in filled if s.end > s.start]


def _home_filler(
    start: datetime, end: datetime, home: Place, tz_offset_minutes: int
) -> list[TimelineSlot]:
    """
    Fill an unscheduled gap with sleeping or resting at home.

    Splitting at the sleep boundaries matters: a person asleep at 1.0 MET for
    eight hours in a bedroom with the window open still accumulates a
    substantial share of their daily dose, and the model would understate it
    badly if that block were assigned an awake ventilation rate.
    """
    out: list[TimelineSlot] = []
    cursor = start
    while cursor < end:
        local_hour = ((cursor + timedelta(minutes=tz_offset_minutes)).hour)
        asleep = local_hour >= 23 or local_hour < 7
        # Advance to the next boundary at 07:00 or 23:00 local.
        boundary_hour = 7 if asleep else 23
        local = cursor + timedelta(minutes=tz_offset_minutes)
        next_local = local.replace(minute=0, second=0, microsecond=0)
        while next_local <= local or next_local.hour != boundary_hour:
            next_local += timedelta(hours=1)
        boundary = min(next_local - timedelta(minutes=tz_offset_minutes), end)
        if boundary <= cursor:
            boundary = end
        out.append(
            TimelineSlot(
                start=cursor,
                end=boundary,
                activity="sleep" if asleep else "sitting",
                micro_environment=home.micro_environment,
                path=[home.coords],
                label=("Sleeping" if asleep else "At home") + f" - {home.label}",
                place_key=home.key,
            )
        )
        cursor = boundary
    return out


# ---------------------------------------------------------------------------
# Demo routines
# ---------------------------------------------------------------------------
# Four archetypes that between them cover the interesting corners of the
# exposure space: the cyclist who breathes hard in traffic, the metro commuter
# who spends 50 minutes in a rail-dust aerosol, the driver who is protected by
# a cabin filter but sits in the plume, and the person who never leaves home
# and whose dominant source is their own kitchen.

def _demo_delhi_cyclist() -> Routine:
    return Routine(
        name="Delhi - cycle commuter",
        timezone_offset_minutes=330,
        places={
            "home": Place("home", "Vasant Kunj", 28.5200, 77.1580, "home"),
            "work": Place("work", "Connaught Place office", 28.6315, 77.2167, "office"),
            "gym": Place("gym", "Hauz Khas gym", 28.5494, 77.2001, "gym"),
        },
        commutes=[
            Commute("home", "work", time(8, 15), "cycle", None, "weekday",
                    "Morning cycle commute"),
            Commute("work", "gym", time(18, 30), "cycle", None, "weekday",
                    "Evening ride to the gym"),
            Commute("gym", "home", time(20, 15), "cycle", None, "weekday",
                    "Ride home"),
        ],
        anchors=[
            Anchor("work", time(9, 0), time(18, 30), "office", "weekday"),
            Anchor("gym", time(19, 0), time(20, 15), "gym", "weekday"),
            Anchor("home", time(20, 45), time(21, 30), "cooking", "any",
                   micro_environment="kitchen_cooking", label="Cooking dinner"),
        ],
    )


def _demo_delhi_metro() -> Routine:
    return Routine(
        name="Delhi - metro commuter",
        timezone_offset_minutes=330,
        places={
            "home": Place("home", "Dwarka", 28.5921, 77.0460, "home"),
            "work": Place("work", "Nehru Place office", 28.5494, 77.2510, "office"),
        },
        commutes=[
            Commute("home", "work", time(8, 30), "metro", 55.0, "weekday",
                    "Metro to work"),
            Commute("work", "home", time(18, 45), "metro", 58.0, "weekday",
                    "Metro home"),
        ],
        anchors=[
            Anchor("work", time(9, 30), time(18, 45), "office", "weekday"),
            Anchor("home", time(20, 0), time(20, 45), "cooking", "any",
                   micro_environment="kitchen_cooking", label="Cooking dinner"),
        ],
    )


def _demo_london_driver() -> Routine:
    return Routine(
        name="London - car commuter",
        timezone_offset_minutes=60,
        places={
            "home": Place("home", "Wimbledon", 51.4214, -0.2064, "home"),
            "work": Place("work", "City of London", 51.5155, -0.0922, "office"),
        },
        commutes=[
            Commute("home", "work", time(7, 45), "drive", None, "weekday",
                    "Drive to work"),
            Commute("work", "home", time(18, 0), "drive", None, "weekday",
                    "Drive home"),
        ],
        anchors=[
            Anchor("work", time(9, 0), time(18, 0), "office", "weekday"),
        ],
    )


def _demo_homebound() -> Routine:
    return Routine(
        name="Mostly at home",
        timezone_offset_minutes=330,
        places={
            "home": Place("home", "Home", 28.5400, 77.2200, "home"),
            "park": Place("park", "Neighbourhood park", 28.5440, 77.2170, "outdoor"),
        },
        commutes=[
            Commute("home", "park", time(6, 30), "walk_brisk", 12.0, "any",
                    "Morning walk to the park"),
            Commute("park", "home", time(7, 30), "walk", 15.0, "any",
                    "Walk back"),
        ],
        anchors=[
            Anchor("park", time(6, 45), time(7, 30), "walk_brisk", "any",
                   label="Morning walk"),
            Anchor("home", time(8, 0), time(9, 0), "cooking", "any",
                   micro_environment="kitchen_cooking", label="Cooking breakfast"),
            Anchor("home", time(9, 30), time(18, 0), "sitting", "any",
                   label="Working from home"),
            Anchor("home", time(19, 0), time(20, 0), "cooking", "any",
                   micro_environment="kitchen_cooking", label="Cooking dinner"),
        ],
    )


DEMO_ROUTINES: dict[str, Routine] = {
    "delhi_cyclist": _demo_delhi_cyclist(),
    "delhi_metro": _demo_delhi_metro(),
    "london_driver": _demo_london_driver(),
    "homebound": _demo_homebound(),
}
