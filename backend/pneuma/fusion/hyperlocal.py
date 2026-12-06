"""
Hyperlocal downscaling: from an 11 km grid cell to the kerb you are standing on.

The regional field from CAMS is genuinely good at what it does - synoptic
transport, secondary aerosol chemistry, dust intrusions - and genuinely unable
to tell you that the pavement outside your office has three times the NO2 of the
park two streets away. That gradient is where personal exposure actually lives:
near-road increments decay over 100-500 m, which is an order of magnitude below
the resolution of any global model.

ALVEOVIA closes that gap with an explicit, physics-based line-source dispersion
calculation rather than a fudge factor:

    1. classify atmospheric stability (Pasquill-Gifford) from wind speed and
       either solar radiation or cloud cover, both of which Open-Meteo provides;
    2. for every OSM road within 600 m, compute the crosswind-integrated
       Gaussian line-source increment using Briggs urban dispersion curves,
       with the correct wind-angle geometry and an upwind back-mixing term;
    3. cap the plume at the boundary-layer height, so a 200 m inversion lid
       produces the concentration pile-up that a Gaussian plume alone would miss;
    4. apply street-canyon recirculation from OSM building heights;
    5. apply vegetation scavenging and an industrial-proximity term;
    6. subtract the fraction of the traffic signal already present in the
       regional background, so the increment is not double counted.

Every term is separately reported, which is what makes the explainability layer
downstream honest: the app can say "of your 78 ug/m3, 31 is regional, 39 is the
arterial road 40 m upwind of you, and 8 is the inversion".

References
----------
Briggs G.A. (1973), "Diffusion estimation for small emissions", ATDL-106.
Benson P.E. (1992), CALINE4 line-source dispersion model, Caltrans.
Karner A.A. et al. (2010), Environ. Sci. Technol. 44:5334-5344 - near-road
    concentration decay synthesis across 41 studies.
Vardoulakis S. et al. (2003), Atmos. Environ. 37:155-182 - street canyons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Sequence

import numpy as np

from ..data.osm import RoadNetwork, RoadSegment, haversine_m
from ..model_options import OPTIONS, traffic_factor

__all__ = [
    "StabilityClass",
    "HyperlocalResult",
    "classify_stability",
    "downscale",
]


# ---------------------------------------------------------------------------
# Emission strengths
# ---------------------------------------------------------------------------
# Line-source emission rate per unit road length, in ug/(m*s), for a road of
# emission weight 1.0 (a busy motorway). Calibrated against published fleet
# emission factors: a motorway carrying ~3000 veh/h at 0.3 g NOx/veh-km gives
# ~900 g/h/km, which is 250 ug/m/s. Independently, this reproduces the 20-30
# ug/m3 kerbside NO2 increments reported by Karner et al. at 3 m/s wind.

REFERENCE_EMISSION_UG_M_S: dict[str, float] = {
    "no2": 260.0,
    "pm2_5": 35.0,
    "pm10": 88.0,   # brake, tyre and resuspended road dust dominate the coarse mode
    "co": 1250.0,
    "so2": 6.0,     # negligible since fuel desulphurisation
}

#: Fraction of a road's PM emission that is non-exhaust (brake, tyre, road
#: surface wear, resuspension). This fraction is *not* reduced by vehicle
#: electrification and is coarse-mode dominated.
NON_EXHAUST_FRACTION: dict[str, float] = {"pm2_5": 0.55, "pm10": 0.85}

#: Ozone is titrated by fresh NO near roads: O3 + NO -> NO2 + O2.
#: Molar-equivalent depletion, damped because the reaction is not instantaneous.
O3_TITRATION_COEFFICIENT: float = 0.55

#: Fraction of the regional background that is already traffic-derived and
#: therefore must not be added twice.
BACKGROUND_TRAFFIC_SHARE: dict[str, float] = {
    "no2": 0.55, "pm2_5": 0.22, "pm10": 0.25, "co": 0.60, "so2": 0.10,
}

#: Upwind receptors still see some of the plume through turbulent back-mixing.
UPWIND_BACKMIX_FRACTION: float = 0.18

MIN_EFFECTIVE_WIND: float = 0.55  # m/s, avoids the U -> 0 singularity


class StabilityClass:
    A = "A"  # extremely unstable
    B = "B"
    C = "C"
    D = "D"  # neutral
    E = "E"
    F = "F"  # extremely stable

    LABELS = {
        "A": "Extremely unstable - vigorous vertical mixing",
        "B": "Moderately unstable",
        "C": "Slightly unstable",
        "D": "Neutral - overcast or windy",
        "E": "Slightly stable",
        "F": "Stable - nocturnal inversion, poor dispersion",
    }


def classify_stability(
    wind_speed_m_s: float,
    shortwave_radiation_w_m2: float,
    cloud_cover_pct: float,
    is_daytime: bool,
) -> str:
    """
    Pasquill-Gifford stability class from routinely available meteorology.

    Insolation is graded from shortwave radiation during the day; at night the
    classification switches to cloud cover, which controls radiative cooling
    and therefore the strength of the surface inversion. The F class - a clear,
    calm night - is the meteorological condition responsible for almost every
    severe urban pollution episode, because a 150 m inversion lid concentrates
    a whole city's emissions into a tenth of the usual volume.
    """
    u = max(wind_speed_m_s, 0.0)

    if is_daytime:
        if shortwave_radiation_w_m2 >= 700:
            insolation = 3  # strong
        elif shortwave_radiation_w_m2 >= 350:
            insolation = 2  # moderate
        elif shortwave_radiation_w_m2 >= 100:
            insolation = 1  # slight
        else:
            insolation = 0  # effectively overcast

        if insolation == 0:
            return StabilityClass.D
        if u < 2:
            return {3: "A", 2: "A", 1: "B"}[insolation]
        if u < 3:
            return {3: "A", 2: "B", 1: "C"}[insolation]
        if u < 5:
            return {3: "B", 2: "B", 1: "C"}[insolation]
        if u < 6:
            return {3: "C", 2: "C", 1: "D"}[insolation]
        return {3: "C", 2: "D", 1: "D"}[insolation]

    # Night: cloud cover controls radiative cooling.
    overcast = cloud_cover_pct >= 50.0
    if u < 2:
        return StabilityClass.E if overcast else StabilityClass.F
    if u < 3:
        return StabilityClass.E if overcast else StabilityClass.F
    if u < 5:
        return StabilityClass.D if overcast else StabilityClass.E
    return StabilityClass.D


def sigma_z_urban(distance_m: float, stability: str) -> float:
    """Briggs urban vertical dispersion coefficient, metres."""
    x = max(distance_m, 1.0)
    if stability in ("A", "B"):
        return 0.24 * x * (1.0 + 0.001 * x) ** -0.5
    if stability == "C":
        return 0.20 * x
    if stability == "D":
        return 0.14 * x * (1.0 + 0.0003 * x) ** -0.5
    return 0.08 * x * (1.0 + 0.0015 * x) ** -0.5


def sigma_y_urban(distance_m: float, stability: str) -> float:
    """Briggs urban lateral dispersion coefficient, metres."""
    x = max(distance_m, 1.0)
    if stability in ("A", "B"):
        return 0.32 * x * (1.0 + 0.0004 * x) ** -0.5
    if stability == "C":
        return 0.22 * x * (1.0 + 0.0004 * x) ** -0.5
    if stability == "D":
        return 0.16 * x * (1.0 + 0.0004 * x) ** -0.5
    return 0.11 * x * (1.0 + 0.0004 * x) ** -0.5


@dataclass
class RoadContribution:
    name: str
    highway: str
    distance_m: float
    bearing_deg: float
    wind_angle_deg: float
    downwind: bool
    increments: dict[str, float] = field(default_factory=dict)


@dataclass
class HyperlocalResult:
    """Downscaled concentrations plus a full attribution of how we got there."""

    concentrations: dict[str, float]
    regional_background: dict[str, float]
    traffic_increment: dict[str, float]
    canyon_increment: dict[str, float]
    industrial_increment: dict[str, float]
    vegetation_removal: dict[str, float]
    stability_class: str
    stability_label: str
    mixing_height_m: float
    ventilation_coefficient: float
    effective_wind_m_s: float
    canyon_aspect_ratio: float
    green_fraction: float
    nearest_road_m: float
    nearest_road_name: str
    top_roads: list[RoadContribution] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "concentrations": self.concentrations,
            "attribution": {
                "regional_background": self.regional_background,
                "traffic": self.traffic_increment,
                "street_canyon": self.canyon_increment,
                "industrial": self.industrial_increment,
                "vegetation_removal": self.vegetation_removal,
            },
            "meteorology": {
                "stability_class": self.stability_class,
                "stability_label": self.stability_label,
                "mixing_height_m": self.mixing_height_m,
                "ventilation_coefficient": self.ventilation_coefficient,
                "effective_wind_m_s": self.effective_wind_m_s,
            },
            "urban_form": {
                "canyon_aspect_ratio": self.canyon_aspect_ratio,
                "green_fraction": self.green_fraction,
                "nearest_road_m": self.nearest_road_m,
                "nearest_road_name": self.nearest_road_name,
            },
            "top_roads": [
                {
                    "name": r.name or r.highway,
                    "highway": r.highway,
                    "distance_m": round(r.distance_m, 1),
                    "downwind": r.downwind,
                    "wind_angle_deg": round(r.wind_angle_deg, 1),
                    "increments": {k: round(v, 2) for k, v in r.increments.items()},
                }
                for r in self.top_roads
            ],
        }


def _wind_angle_to_road(bearing_deg: float, wind_from_deg: float) -> float:
    """
    Angle between the road axis and the wind vector, 0-90 degrees.

    A wind blowing along a road disperses its plume weakly across the street;
    a wind blowing across it carries the plume straight at a receptor on the
    leeward side. Getting this geometry right is most of the difference between
    a real dispersion model and a distance-decay curve.
    """
    wind_to = (wind_from_deg + 180.0) % 360.0
    diff = abs((wind_to - bearing_deg + 180.0) % 360.0 - 180.0)
    return min(diff, 180.0 - diff)


def _is_downwind(
    receptor: tuple[float, float],
    segment: RoadSegment,
    wind_from_deg: float,
) -> bool:
    """True if the receptor lies downwind of the nearest point on the road."""
    # Nearest vertex is a sufficient approximation for the sign test.
    nearest = min(segment.geometry, key=lambda g: haversine_m(receptor, g))
    dlat = receptor[0] - nearest[0]
    dlon = (receptor[1] - nearest[1]) * math.cos(math.radians(receptor[0]))
    if abs(dlat) < 1e-9 and abs(dlon) < 1e-9:
        return True
    receptor_bearing = (math.degrees(math.atan2(dlon, dlat)) + 360.0) % 360.0
    wind_to = (wind_from_deg + 180.0) % 360.0
    diff = abs((receptor_bearing - wind_to + 180.0) % 360.0 - 180.0)
    return diff < 90.0


def downscale(
    regional: dict[str, float],
    point: tuple[float, float],
    network: RoadNetwork,
    when: datetime,
    max_road_distance_m: float = 600.0,
) -> HyperlocalResult:
    """
    Downscale a regional concentration field to a specific point.

    ``regional`` must contain pollutant keys (pm2_5, pm10, no2, o3, co, so2)
    and meteorology keys (wind_speed_10m, wind_direction_10m,
    boundary_layer_height, shortwave_radiation, cloud_cover).
    """
    wind_speed = float(regional.get("wind_speed_10m", 2.5) or 2.5)
    wind_from = float(regional.get("wind_direction_10m", 270.0) or 270.0)
    blh = float(regional.get("boundary_layer_height", 700.0) or 700.0)
    blh = max(60.0, min(blh, 4000.0))
    radiation = float(regional.get("shortwave_radiation", 0.0) or 0.0)
    cloud = float(regional.get("cloud_cover", 50.0) or 50.0)
    is_day = radiation > 20.0

    stability = classify_stability(wind_speed, radiation, cloud, is_day)
    effective_wind = max(wind_speed, MIN_EFFECTIVE_WIND * OPTIONS.m("u_min"))
    # Time-of-day traffic activity (Biswal et al. 2023) and the global
    # emission-strength multiplier used by the sensitivity analysis.
    emission_scale = traffic_factor(when) * OPTIONS.m("q")
    ventilation_coefficient = effective_wind * blh

    pollutants = ("pm2_5", "pm10", "no2", "co", "so2")
    traffic_inc = {p: 0.0 for p in pollutants}
    contributions: list[RoadContribution] = []

    nearby = network.nearest_roads(point, max_road_distance_m, limit=OPTIONS.max_roads or None)
    nearest_distance = nearby[0][1] if nearby else float("inf")
    nearest_name = (nearby[0][0].name or nearby[0][0].highway) if nearby else ""

    for segment, distance, bearing in nearby:
        weight = segment.emission_weight
        if weight <= 0:
            continue

        angle = _wind_angle_to_road(bearing, wind_from)
        # Crosswind component of the wind relative to the road axis. A wind
        # parallel to the road (angle -> 0) gives almost no crosswind
        # transport, so CALINE-family models floor this term rather than
        # letting the concentration diverge.
        sin_angle = max(math.sin(math.radians(angle)), 0.28 * OPTIONS.m("sin_floor"))
        u_eff = max(effective_wind * sin_angle, MIN_EFFECTIVE_WIND * OPTIONS.m("u_min"))

        x = max(distance, 4.0)
        sz = sigma_z_urban(x, stability)

        # Crosswind-integrated ground-level line source, with reflection at the
        # ground already folded into the factor of 2.
        if sz >= 0.8 * blh:
            # Plume fills the mixed layer: switch to the box-model limit.
            dispersion = 1.0 / (blh * u_eff)
        else:
            dispersion = 2.0 / (math.sqrt(2.0 * math.pi) * sz * u_eff)

        downwind = _is_downwind(point, segment, wind_from)
        geometry_factor = 1.0 if downwind else UPWIND_BACKMIX_FRACTION * OPTIONS.m("backmix")

        # Tunnels vent their load at the portal rather than along the length.
        contribution = RoadContribution(
            name=segment.name,
            highway=segment.highway,
            distance_m=distance,
            bearing_deg=bearing,
            wind_angle_deg=angle,
            downwind=downwind,
        )

        for pollutant in pollutants:
            q = REFERENCE_EMISSION_UG_M_S[pollutant] * weight * emission_scale
            inc = q * dispersion * geometry_factor
            # Wet deposition scavenges particles during rain.
            if pollutant in ("pm2_5", "pm10"):
                rain = float(regional.get("precipitation", 0.0) or 0.0)
                if rain > 0.1:
                    inc *= math.exp(-0.35 * OPTIONS.m("rain") * min(rain, 8.0))
            traffic_inc[pollutant] += inc
            contribution.increments[pollutant] = inc

        contributions.append(contribution)

    # ---- street canyon recirculation -----------------------------------
    # In a canyon of aspect ratio H/W the leeward wall sees a recirculating
    # vortex that traps emissions; concentrations there routinely run 2-4x the
    # background. We approximate W from the density of the mapped road network.
    canyon_ratio = 0.0
    if nearby and math.isfinite(nearest_distance):
        street_width = max(12.0, min(60.0, 2.0 * max(nearest_distance, 6.0)))
        canyon_ratio = network.mean_building_height_m / street_width
    canyon_gain = min(1.6, 0.85 * OPTIONS.m("canyon") * max(0.0, canyon_ratio - 0.35)) if canyon_ratio else 0.0
    # A canyon only traps when the wind is weak enough for the vortex to form.
    if effective_wind > 6.0:
        canyon_gain *= 0.35
    canyon_inc = {p: traffic_inc[p] * canyon_gain for p in pollutants}

    # ---- industrial proximity -------------------------------------------
    industrial_score = network.industrial_proximity(point)
    industrial_inc = {
        "pm2_5": 9.0 * industrial_score,
        "pm10": 16.0 * industrial_score,
        "no2": 7.0 * industrial_score,
        "so2": 14.0 * industrial_score,
        "co": 60.0 * industrial_score,
    }

    # ---- vegetation removal ---------------------------------------------
    # Dry deposition onto leaf surfaces removes coarse particles efficiently
    # and fine particles modestly; gases are largely unaffected at this scale.
    green = network.green_fraction(point)
    removal_efficiency = {"pm2_5": 0.06, "pm10": 0.14, "no2": 0.04, "co": 0.0, "so2": 0.03}

    # ---- assemble ---------------------------------------------------------
    out: dict[str, float] = {}
    background: dict[str, float] = {}
    veg_removal: dict[str, float] = {}

    for pollutant in pollutants:
        base = float(regional.get(pollutant, 0.0) or 0.0)
        # Remove the share of the background that is already traffic, so the
        # explicit line-source term replaces rather than duplicates it.
        share = BACKGROUND_TRAFFIC_SHARE.get(pollutant, 0.2)
        # Only discount by as much traffic signal as we actually resolved.
        resolved = min(traffic_inc[pollutant], base * share)
        adjusted_background = base - resolved * 0.65 * OPTIONS.m("bg_discount")
        background[pollutant] = adjusted_background

        total = (
            adjusted_background
            + traffic_inc[pollutant]
            + canyon_inc[pollutant]
            + industrial_inc.get(pollutant, 0.0)
        )
        removed = total * removal_efficiency.get(pollutant, 0.0) * green
        veg_removal[pollutant] = -removed
        out[pollutant] = max(0.0, total - removed)

    # ---- ozone titration --------------------------------------------------
    o3_background = float(regional.get("o3", 0.0) or 0.0)
    no2_increment = out["no2"] - background["no2"]
    o3_depletion = O3_TITRATION_COEFFICIENT * max(0.0, no2_increment)
    out["o3"] = max(0.0, o3_background - o3_depletion)
    background["o3"] = o3_background
    traffic_inc["o3"] = -o3_depletion
    canyon_inc["o3"] = 0.0
    veg_removal["o3"] = 0.0

    contributions.sort(
        key=lambda c: c.increments.get("pm2_5", 0.0) + c.increments.get("no2", 0.0),
        reverse=True,
    )

    return HyperlocalResult(
        concentrations=out,
        regional_background=background,
        traffic_increment=traffic_inc,
        canyon_increment=canyon_inc,
        industrial_increment=industrial_inc,
        vegetation_removal=veg_removal,
        stability_class=stability,
        stability_label=StabilityClass.LABELS[stability],
        mixing_height_m=blh,
        ventilation_coefficient=ventilation_coefficient,
        effective_wind_m_s=effective_wind,
        canyon_aspect_ratio=canyon_ratio,
        green_fraction=green,
        nearest_road_m=(
            nearest_distance if math.isfinite(nearest_distance) else -1.0
        ),
        nearest_road_name=nearest_name,
        top_roads=contributions[:5],
    )
