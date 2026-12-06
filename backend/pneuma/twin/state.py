"""
State representation of the digital lung twin.

The proposal frames the lung as "a battery tracking charge". That metaphor is
the right instinct but the wrong physics: a battery has one state variable and
one time constant, whereas the human respiratory tract clears deposited
material through at least nine parallel pathways whose half-times span from ten
minutes (swallowed nasal mucus) to nineteen years (sequestered alveolar
interstitium). A single exponential "recovery" term cannot represent that, and
gets both the acute and the chronic answer wrong.

ALVEOVIA therefore carries a proper state vector:

    9 particle-transport compartments  (ICRP-66 topology, mass in ug)
    4 terminal sinks                   (mass-balance audit)
    2 biological response states       (inflammatory signal and inflammation)
    1 antioxidant reserve state        (redox depletion)
    4 gas exposure accumulators        (NO2, O3, CO, SO2 - no mass retention,
                                        but they carry their own risk)

Everything the user sees - the colour of the 3D lung, the burden index, the
pulmonary age, the risk forecast - is a projection of this vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from numpy.typing import NDArray

from ..physiology.constants import (
    AI3_TO_LYMPH_RATE_PER_DAY,
    ICRP66_COMPARTMENTS,
    INSOLUBLE_ABSORPTION_RATE_PER_DAY,
    SINK_BLOOD,
    SINK_ENVIRONMENT,
    SINK_GI,
    SINK_LYMPH,
    SLOW_ABSORPTION_RATE_PER_DAY,
    SOLUBLE_MASS_FRACTION,
    LungRegion,
)

__all__ = [
    "COMPARTMENT_KEYS",
    "SINK_KEYS",
    "GAS_KEYS",
    "TwinState",
    "StateIndex",
    "analytic_alveolar_burden_ug",
    "cbi_reference_burden_ug",
    "daily_inhalation_m3",
    "lifetime_alveolar_compartments_ug",
    "seed_lifetime_burden",
]

COMPARTMENT_KEYS: tuple[str, ...] = tuple(c.key for c in ICRP66_COMPARTMENTS)
SINK_KEYS: tuple[str, ...] = (SINK_GI, SINK_BLOOD, SINK_LYMPH, SINK_ENVIRONMENT)
GAS_KEYS: tuple[str, ...] = ("no2", "o3", "co", "so2")

#: Biological response states.
RESPONSE_KEYS: tuple[str, ...] = ("signal", "inflammation", "antioxidant")


_NC = len(COMPARTMENT_KEYS)
_NS = len(SINK_KEYS)
_NG = len(GAS_KEYS)
_NR = len(RESPONSE_KEYS)


class StateIndex:
    """Slice bookkeeping for the flat state vector."""

    n_compartments = _NC
    n_sinks = _NS
    n_gases = _NG
    n_response = _NR

    compartments = slice(0, _NC)
    sinks = slice(_NC, _NC + _NS)
    gases = slice(_NC + _NS, _NC + _NS + _NG)
    response = slice(_NC + _NS + _NG, _NC + _NS + _NG + _NR)
    size = _NC + _NS + _NG + _NR

    by_key = {k: i for i, k in enumerate(COMPARTMENT_KEYS)}
    sink_by_key = {k: _NC + i for i, k in enumerate(SINK_KEYS)}
    gas_by_key = {k: _NC + _NS + i for i, k in enumerate(GAS_KEYS)}
    response_by_key = {k: _NC + _NS + _NG + i for i, k in enumerate(RESPONSE_KEYS)}


#: Antioxidant reserve is expressed as a fraction of the healthy baseline.
ANTIOXIDANT_BASELINE: float = 1.0


@dataclass
class TwinState:
    """A snapshot of the twin at one instant."""

    timestamp: datetime
    vector: NDArray[np.float64] = field(
        default_factory=lambda: _initial_vector()
    )

    # ---- accessors -----------------------------------------------------

    @property
    def compartments(self) -> dict[str, float]:
        return {
            k: float(self.vector[StateIndex.by_key[k]]) for k in COMPARTMENT_KEYS
        }

    @property
    def sinks(self) -> dict[str, float]:
        return {k: float(self.vector[StateIndex.sink_by_key[k]]) for k in SINK_KEYS}

    @property
    def gases(self) -> dict[str, float]:
        return {k: float(self.vector[StateIndex.gas_by_key[k]]) for k in GAS_KEYS}

    @property
    def signal(self) -> float:
        return float(self.vector[StateIndex.response_by_key["signal"]])

    @property
    def inflammation(self) -> float:
        return float(self.vector[StateIndex.response_by_key["inflammation"]])

    @property
    def antioxidant(self) -> float:
        return float(self.vector[StateIndex.response_by_key["antioxidant"]])

    # ---- derived quantities -------------------------------------------

    @property
    def alveolar_burden_ug(self) -> float:
        """Retained mass in the gas-exchange region - the chronic reservoir."""
        return sum(
            float(self.vector[StateIndex.by_key[k]]) for k in ("AI1", "AI2", "AI3")
        )

    @property
    def bronchial_burden_ug(self) -> float:
        return sum(
            float(self.vector[StateIndex.by_key[k]]) for k in ("BB1", "BB2")
        )

    @property
    def bronchiolar_burden_ug(self) -> float:
        return sum(
            float(self.vector[StateIndex.by_key[k]]) for k in ("bb1", "bb2")
        )

    @property
    def extrathoracic_burden_ug(self) -> float:
        return sum(
            float(self.vector[StateIndex.by_key[k]]) for k in ("ET1", "ET2")
        )

    @property
    def thoracic_burden_ug(self) -> float:
        return (
            self.alveolar_burden_ug
            + self.bronchial_burden_ug
            + self.bronchiolar_burden_ug
        )

    @property
    def total_retained_ug(self) -> float:
        return self.extrathoracic_burden_ug + self.thoracic_burden_ug

    @property
    def cumulative_cleared_ug(self) -> float:
        return sum(self.sinks.values())

    def regional_burden(self) -> dict[str, float]:
        return {
            LungRegion.EXTRATHORACIC.value: self.extrathoracic_burden_ug,
            LungRegion.BRONCHIAL.value: self.bronchial_burden_ug,
            LungRegion.BRONCHIOLAR.value: self.bronchiolar_burden_ug,
            LungRegion.ALVEOLAR.value: self.alveolar_burden_ug,
        }

    def copy(self) -> "TwinState":
        return TwinState(timestamp=self.timestamp, vector=self.vector.copy())

    def as_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "compartments": self.compartments,
            "sinks": self.sinks,
            "gases": self.gases,
            "signal": self.signal,
            "inflammation": self.inflammation,
            "antioxidant": self.antioxidant,
            "regional_burden_ug": self.regional_burden(),
            "total_retained_ug": self.total_retained_ug,
            "cumulative_cleared_ug": self.cumulative_cleared_ug,
        }


def _initial_vector() -> NDArray[np.float64]:
    v = np.zeros(StateIndex.size)
    v[StateIndex.response_by_key["antioxidant"]] = ANTIOXIDANT_BASELINE
    return v


#: Long-term inhalation rate by age, m^3/day (U.S. EPA Exposure Factors
#: Handbook 2011, Table 6-1, recommended means; the first year is the
#: duration-weighted mean of the four infant bands). Rows: (upper age, rate).
EFH_INHALATION_M3_PER_DAY: tuple[tuple[float, float], ...] = (
    (1.0, 4.6), (2.0, 8.0), (3.0, 8.9), (6.0, 10.1), (11.0, 12.0), (16.0, 15.2),
    (21.0, 16.3), (31.0, 15.7), (41.0, 16.0), (51.0, 16.0), (61.0, 15.7),
    (71.0, 14.2), (81.0, 12.9), (200.0, 12.2),
)

#: Fraction of inhaled ambient PM2.5 mass retained in the alveolar-interstitial
#: region for lifetime seeding (ICRP-66 reference value near 0.6 um).
ALVEOLAR_DEPOSITION_FRACTION: float = 0.13
#: Share of the inhaled PM2.5 mass reaching the conducting airways (TB seeding).
TB_DEPOSITION_FRACTION: float = 0.05

#: Chronic Burden Index benchmark: a healthy 40-year-old who has breathed the
#: Indian annual PM2.5 standard (NAAQS, 40 ug/m3) since birth scores CBI = 50.
CBI_REFERENCE_AGE_YEARS: float = 40.0
CBI_REFERENCE_PM25: float = 40.0


def daily_inhalation_m3(age_years: float) -> float:
    """Population long-term inhalation rate for an age (EPA EFH 2011)."""
    for upper, rate in EFH_INHALATION_M3_PER_DAY:
        if age_years < upper:
            return rate
    return EFH_INHALATION_M3_PER_DAY[-1][1]


def _alveolar_rate(comp, clearance_modifier: float) -> float:
    """Total first-order loss rate of an AI compartment, as used by the engine."""
    k = comp.rate_per_day * (0.5 + 0.5 * clearance_modifier)
    k += INSOLUBLE_ABSORPTION_RATE_PER_DAY
    if comp.key == "AI3":
        k += AI3_TO_LYMPH_RATE_PER_DAY
    return k


def lifetime_alveolar_compartments_ug(
    age_years: float,
    lifetime_mean_pm25: float,
    clearance_modifier: float = 1.0,
) -> dict[str, float]:
    """
    Alveolar compartment masses after a lifetime at a constant mean PM2.5.

    Exposure starts at birth. The inhalation rate follows the age bands of
    EPA EFH Table 6-1, so the deposition source is piecewise constant and
    each compartment is integrated exactly band by band:

        x(t1) = x(t0) exp(-k dt) + (I_band f / k) (1 - exp(-k dt)).

    The loss rate k is the one the twin engine applies (macrophage transport
    scaled by 0.5 + 0.5 c, slow absorption of the insoluble remnant, lymph
    drain from AI3), and only the insoluble 55 % of new deposit enters the
    reservoir, exactly as in the engine's source term.
    """
    age = max(0.0, float(age_years))
    masses = {c.key: 0.0 for c in ICRP66_COMPARTMENTS if c.region is LungRegion.ALVEOLAR}
    lower = 0.0
    for upper, rate in EFH_INHALATION_M3_PER_DAY:
        if lower >= age:
            break
        span_days = (min(upper, age) - lower) * 365.25
        daily_ai = lifetime_mean_pm25 * rate * ALVEOLAR_DEPOSITION_FRACTION * (1.0 - SOLUBLE_MASS_FRACTION)
        for comp in ICRP66_COMPARTMENTS:
            if comp.region is not LungRegion.ALVEOLAR:
                continue
            k = _alveolar_rate(comp, clearance_modifier)
            decay = float(np.exp(-k * span_days))
            inflow = daily_ai * comp.deposit_fraction
            masses[comp.key] = masses[comp.key] * decay + (inflow / k) * (1.0 - decay)
        lower = upper
    return masses


def analytic_alveolar_burden_ug(
    age_years: float,
    lifetime_mean_pm25: float,
    clearance_modifier: float = 1.0,
) -> float:
    """Total lifetime alveolar burden (ug) for a constant mean PM2.5."""
    return float(sum(lifetime_alveolar_compartments_ug(age_years, lifetime_mean_pm25, clearance_modifier).values()))


def cbi_reference_burden_ug() -> float:
    """Alveolar burden of the CBI benchmark subject (CBI = 50)."""
    return analytic_alveolar_burden_ug(CBI_REFERENCE_AGE_YEARS, CBI_REFERENCE_PM25, 1.0)


def seed_lifetime_burden(
    state: TwinState,
    age_years: float,
    lifetime_mean_pm25: float,
    clearance_modifier: float = 1.0,
) -> TwinState:
    """
    Initialise the chronic compartments from a person's exposure history.

    A twin that starts empty ignores decades of urban exposure: a 45-year-old
    Delhi resident already carries a large sequestered alveolar burden, a
    10-year-old in a cleaner city a small one. The alveolar compartments are
    set from :func:`lifetime_alveolar_compartments_ug` (exposure from birth,
    age-specific breathing, the phenotype's own clearance). Bronchial and
    bronchiolar compartments equilibrate within weeks and are seeded at the
    steady state of the current breathing rate.
    """
    for key, mass in lifetime_alveolar_compartments_ug(age_years, lifetime_mean_pm25, clearance_modifier).items():
        state.vector[StateIndex.by_key[key]] = mass

    daily_tb_ug = lifetime_mean_pm25 * daily_inhalation_m3(age_years) * TB_DEPOSITION_FRACTION
    for comp in ICRP66_COMPARTMENTS:
        if comp.region in (LungRegion.BRONCHIAL, LungRegion.BRONCHIOLAR):
            inflow = daily_tb_ug * comp.deposit_fraction * 0.5
            rate = comp.rate_per_day * clearance_modifier + SOLUBLE_MASS_FRACTION * SLOW_ABSORPTION_RATE_PER_DAY
            state.vector[StateIndex.by_key[comp.key]] = inflow / rate

    return state
