"""
Ventilation model: turning "what the user is doing" into "how much air, in what
size breaths, through which orifice".

This is the hinge of the whole system. Exposure concentration is only half the
story - the other half is how hard you are breathing while you are in it. An
office worker at 1.5 MET moves ~8 L/min; the same person cycling to work at
6.8 MET moves ~46 L/min. Same air, nearly six times the dose rate, and through
the mouth rather than the nose so the coarse fraction is no longer filtered
out on the way in.

References
----------
US EPA Exposure Factors Handbook (2011), Ch. 6 - inhalation rate methodology.
Hey E.N. et al. (1966), Respir. Physiol. 1:193-205 - the V_T / V_E relation.
Niinimaa V. et al. (1980), Respir. Physiol. 42:61-71 - oronasal switching.
Bennett W.D. et al. (2003) - nasal vs oral deposition differences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import (
    ACTIVITIES,
    MAX_ORAL_FRACTION,
    MET_OXYGEN_COST,
    ORONASAL_SATURATION_VE,
    ORONASAL_SWITCH_VE,
    PHENOTYPES,
    TIDAL_VOLUME_SCALE,
    TIDAL_VOLUME_VC_FRACTION,
    VENT_EQUIVALENT_BREAKPOINT,
    VENT_EQUIVALENT_CEILING_MET,
    VENT_EQUIVALENT_MAX,
    VENT_EQUIVALENT_REST,
    ActivityProfile,
    predicted_vital_capacity_litres,
)

__all__ = ["Subject", "VentilationState", "ventilation_for_activity"]


@dataclass(frozen=True)
class Subject:
    """Anthropometric and clinical description of the person being twinned."""

    age_years: float = 30.0
    sex: str = "male"
    height_m: float = 1.72
    weight_kg: float = 70.0
    phenotype: str = "healthy"
    #: Self-reported fitness, 0 (sedentary) to 1 (highly trained). Modulates
    #: the ventilatory equivalent: fitter people move more air per unit of
    #: oxygen at low intensity but hyperventilate less at high intensity.
    fitness: float = 0.5
    #: Habitual nose-breather (False for a habitual mouth-breather, who loses
    #: the nasal filtration benefit even at rest).
    nasal_breather: bool = True

    @property
    def bmi(self) -> float:
        return self.weight_kg / (self.height_m**2)

    @property
    def vital_capacity_l(self) -> float:
        vc = predicted_vital_capacity_litres(self.height_m, self.age_years, self.sex)
        return max(1.5, vc * PHENOTYPES[self.phenotype].airway_calibre_modifier ** 0.5)

    @property
    def body_surface_area_m2(self) -> float:
        """Du Bois formula."""
        return 0.007184 * (self.height_m * 100.0) ** 0.725 * self.weight_kg**0.425


@dataclass(frozen=True)
class VentilationState:
    """Instantaneous breathing state at a given activity level."""

    met: float
    #: Minute ventilation, L/min.
    minute_ventilation_l_min: float
    #: Tidal volume, L.
    tidal_volume_l: float
    #: Breathing frequency, breaths/min.
    breathing_frequency: float
    #: Fraction of tidal flow inhaled through the mouth (0 = pure nasal).
    oral_fraction: float
    #: Oxygen consumption, L/min.
    oxygen_uptake_l_min: float
    #: Mean inspiratory flow at the trachea, m^3/s. Drives impaction.
    tracheal_flow_m3_s: float

    @property
    def minute_ventilation_m3_h(self) -> float:
        return self.minute_ventilation_l_min * 60.0 / 1000.0

    @property
    def inhaled_air_volume_m3(self) -> float:
        """Air volume per minute in m^3 - the multiplier on concentration."""
        return self.minute_ventilation_l_min / 1000.0


def _ventilatory_equivalent(met: float, fitness: float) -> float:
    """
    Litres of air ventilated per litre of oxygen consumed.

    Flat at rest and light work, then rising through the ventilatory threshold
    as respiratory compensation for lactic acidosis kicks in. Trained subjects
    have a later, shallower rise.
    """
    threshold = VENT_EQUIVALENT_BREAKPOINT + 2.0 * fitness
    ceiling = VENT_EQUIVALENT_CEILING_MET + 4.0 * fitness
    if met <= threshold:
        return VENT_EQUIVALENT_REST
    span = max(ceiling - threshold, 1e-6)
    frac = min(1.0, (met - threshold) / span)
    peak = VENT_EQUIVALENT_MAX - 2.0 * fitness
    return VENT_EQUIVALENT_REST + frac * (peak - VENT_EQUIVALENT_REST)


def _tidal_volume(minute_ventilation: float, vital_capacity: float) -> float:
    """
    Tidal volume as a saturating function of minute ventilation.

    V_T = V_T,max * (1 - exp(-V_E / k))

    Reproduces the classic Hey relation: ~0.5 L at 7 L/min, ~1.6 L at 30 L/min,
    ~2.2 L at 60 L/min, asymptoting near 55 % of vital capacity. Getting V_T
    right matters because residence time in the alveolar region - and hence
    sedimentation and diffusion - scales with breath period, not with V_E.
    """
    vt_max = TIDAL_VOLUME_VC_FRACTION * vital_capacity
    return float(vt_max * (1.0 - np.exp(-minute_ventilation / TIDAL_VOLUME_SCALE)))


def _oral_fraction(minute_ventilation: float, subject: Subject) -> float:
    """
    Fraction of inspired flow taken through the mouth.

    Below ~35 L/min healthy adults breathe nasally; above that they recruit the
    oral route progressively. This is a big deal for dose: the nose removes the
    majority of particles above ~3 um, the mouth removes almost none. Switching
    to oronasal breathing during a hard cycle commute simultaneously raises the
    air volume *and* the fraction of that air's coarse load that reaches the
    bronchi.
    """
    if not subject.nasal_breather:
        base = 0.70
    else:
        base = 0.0

    if minute_ventilation <= ORONASAL_SWITCH_VE:
        oral = base
    else:
        span = ORONASAL_SATURATION_VE - ORONASAL_SWITCH_VE
        frac = min(1.0, (minute_ventilation - ORONASAL_SWITCH_VE) / span)
        oral = base + (MAX_ORAL_FRACTION - base) * frac

    # Rhinitis and nasal congestion push people onto the oral route earlier.
    if subject.phenotype == "allergic_rhinitis":
        oral = min(1.0, oral + 0.30)
    return float(np.clip(oral, 0.0, 1.0))


def ventilation_for_activity(
    activity: str | ActivityProfile,
    subject: Subject,
    intensity_scale: float = 1.0,
) -> VentilationState:
    """
    Compute the full breathing state for a subject performing an activity.

    ``intensity_scale`` lets the caller nudge the tabulated MET value (for
    example to represent walking uphill, or a deliberately gentle jog).
    """
    profile = ACTIVITIES[activity] if isinstance(activity, str) else activity
    met = max(0.9, profile.met * intensity_scale)

    # Age reduces peak achievable METs; we do not scale the MET of the activity
    # itself (walking at 4.8 km/h costs what it costs) but the ventilatory
    # equivalent rises because the same absolute workload is a larger fraction
    # of an older person's capacity.
    age_penalty = max(0.0, (subject.age_years - 30.0) / 100.0)
    effective_fitness = float(np.clip(subject.fitness - age_penalty, 0.0, 1.0))

    vo2 = met * MET_OXYGEN_COST * subject.weight_kg / 1000.0  # L O2/min
    vq = _ventilatory_equivalent(met, effective_fitness)
    from ..model_options import OPTIONS

    ve = vo2 * vq * OPTIONS.m("ve")

    # Pregnancy raises resting minute ventilation by 30-50 % from early
    # gestation; children ventilate far more per unit body mass.
    if subject.phenotype == "pregnant":
        ve *= 1.40
    elif subject.phenotype == "child":
        ve *= 1.25
    elif subject.phenotype == "copd":
        # Inefficient ventilation: higher dead-space fraction means more total
        # air moved for the same gas exchange.
        ve *= 1.15

    vt = _tidal_volume(ve, subject.vital_capacity_l)
    freq = ve / max(vt, 1e-6)

    # Physiological ceiling on respiratory rate; if we hit it, the extra
    # ventilation has to come from tidal volume instead.
    max_freq = 60.0 if subject.phenotype == "child" else 50.0
    if freq > max_freq:
        freq = max_freq
        vt = ve / freq

    oral = _oral_fraction(ve, subject)

    # Mean inspiratory flow. Inspiration occupies ~40-45 % of the breath cycle
    # at rest and approaches 50 % during exertion, so mean inspiratory flow is
    # roughly 2.2x the average flow implied by V_E.
    inspiratory_duty = 0.42 + 0.06 * min(1.0, ve / 80.0)
    flow_l_min = ve / inspiratory_duty
    flow_m3_s = flow_l_min / 1000.0 / 60.0

    return VentilationState(
        met=met,
        minute_ventilation_l_min=float(ve),
        tidal_volume_l=float(vt),
        breathing_frequency=float(freq),
        oral_fraction=oral,
        oxygen_uptake_l_min=float(vo2),
        tracheal_flow_m3_s=float(flow_m3_s),
    )
