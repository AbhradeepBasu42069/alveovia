"""
The Digital Lung Twin state engine.

Integrates the ICRP-66 particle transport network coupled to a biological
response cascade, and projects the resulting state onto the metrics the user
actually sees.

Governing system
----------------
For the nine particle compartments, with x in micrograms:

    dx_i/dt = S_i(t) - (k_i + a_i) * x_i + sum_j k_j * delta(dest_j = i) * x_j

    S_i(t)  deposition source term, ug/day, from the dosimetry model
    k_i     ICRP-66 particle transport rate, /day
    a_i     dissolution/absorption rate into blood, /day

For the biological response, with a deliberately two-stage cascade so that the
model reproduces the 0-2 day lag structure that epidemiology consistently finds
between a pollution episode and asthma presentations:

    dS/dt = k_gen * R_redox(t) - k_sig * S
    dI/dt = k_inf * S          - k_res * I
    dA/dt = (A_max - A) / tau_A - k_ox * R_redox(t)

R_redox is the redox-weighted deposition rate: deposited mass multiplied by the
source-resolved oxidative potential and by a region weight. This is the piece
that lets the twin distinguish a microgram of diesel soot from a microgram of
construction dust, which pure mass-based indices cannot do.

Numerics
--------
The rate constants span six orders of magnitude (100/day down to 1e-4/day), so
the system is stiff. We integrate the linear particle block with an exact
matrix exponential over each piecewise-constant source interval, which is
unconditionally stable and lets the twin step in hours or in months without
changing anything. The nonlinear response block is stepped with RK4 on a
sub-divided grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from ..physiology.constants import (
    AI3_TO_LYMPH_RATE_PER_DAY,
    DEFAULT_OXIDATIVE_POTENTIAL,
    FEV1_DECLINE_ML_PER_YEAR,
    FEV1_DECLINE_ML_PER_YEAR_PER_10UG,
    ICRP66_COMPARTMENTS,
    OXIDATIVE_POTENTIAL_DTT,
    PHENOTYPES,
    REDOX_REGION_WEIGHT,
    SINK_BLOOD,
    SINK_ENVIRONMENT,
    SINK_GI,
    SINK_LYMPH,
    INSOLUBLE_ABSORPTION_RATE_PER_DAY,
    SLOW_ABSORPTION_RATE_PER_DAY,
    SOLUBLE_MASS_FRACTION,
    LungRegion,
)
from ..physiology.ventilation import Subject
from .state import (
    ANTIOXIDANT_BASELINE,
    COMPARTMENT_KEYS,
    GAS_KEYS,
    StateIndex,
    TwinState,
)

__all__ = ["DepositionInput", "TwinMetrics", "LungTwinEngine", "_matrix_exp"]


def _matrix_exp(A: NDArray[np.float64]) -> NDArray[np.float64]:
    """Small-matrix exponential via eigendecomposition (no scipy)."""
    w, V = np.linalg.eig(A)
    return (V @ np.diag(np.exp(w)) @ np.linalg.inv(V)).real


# ---------------------------------------------------------------------------
# Response-cascade rate constants
# ---------------------------------------------------------------------------
# Calibrated so that a single 24-hour episode produces an inflammation peak
# 18-30 hours after exposure onset and a return to baseline over 3-5 days,
# matching the distributed-lag structures reported for PM2.5 and asthma
# emergency presentations (Zheng et al. 2015; Orellano et al. 2017).

K_SIGNAL_GENERATION: float = 1.0      # per unit redox dose rate
K_SIGNAL_DECAY: float = 2.2           # /day  (t_1/2 ~ 7.6 h)
K_INFLAMMATION_GAIN: float = 1.6      # /day
K_INFLAMMATION_RESOLUTION: float = 0.55  # /day (t_1/2 ~ 30 h)
ANTIOXIDANT_RECOVERY_TAU: float = 1.8  # days to restore reserve
K_OXIDATIVE_DEPLETION: float = 0.22

#: Redox dose rate (nmol DTT/min/day) that corresponds to a "reference insult".
#: Chosen so that a day at the WHO 24-hour guideline of 15 ug/m3 at rest yields
#: an inflammation index near 0.1 on the 0-1 scale.
REDOX_REFERENCE_RATE: float = 1.30

#: Gas exposure accumulators decay with a one-day memory - unlike particles,
#: gases are not retained, but their physiological effect persists briefly.
GAS_DECAY_PER_DAY: float = 1.6

#: Age at which FEV1 plateaus; the adult decline slope applies after it.
FEV1_PLATEAU_AGE_YEARS: float = 25.0


#: Acute FEV1 decrement per unit inflammation (mL / a.u.), observation operator of the EnKF.
ACUTE_FEV1_DECREMENT_ML_PER_AU: float = 3.0


@dataclass
class DepositionInput:
    """
    A piecewise-constant deposition episode handed to the engine.

    ``regional_ug_per_day`` gives the deposition *rate* into each ICRP region
    while this episode is active.
    """

    duration_days: float
    regional_ug_per_day: dict[str, float]
    #: Time-weighted ambient concentrations during the episode, ug/m3.
    gas_concentrations: dict[str, float] = field(default_factory=dict)
    #: Mixture of emission sources during the episode; values sum to 1.
    source_mix: dict[str, float] = field(default_factory=dict)
    #: Optional label used in the timeline the front end renders.
    label: str = ""

    def oxidative_potential(self) -> float:
        """Mass-weighted OP-DTT of the deposited aerosol, nmol/min/ug."""
        if not self.source_mix:
            return DEFAULT_OXIDATIVE_POTENTIAL
        total = sum(self.source_mix.values())
        if total <= 0:
            return DEFAULT_OXIDATIVE_POTENTIAL
        return sum(
            OXIDATIVE_POTENTIAL_DTT.get(src, DEFAULT_OXIDATIVE_POTENTIAL) * w
            for src, w in self.source_mix.items()
        ) / total

    def redox_dose_rate(self) -> float:
        """Region-weighted, redox-weighted deposition rate."""
        op = self.oxidative_potential()
        return op * sum(
            REDOX_REGION_WEIGHT.get(region, 0.5) * rate
            for region, rate in self.regional_ug_per_day.items()
        )


@dataclass
class TwinMetrics:
    """Everything the interface needs to render, derived from the state."""

    timestamp: datetime

    # --- the headline indices ---
    lung_burden_index: float          # 0-100 acute physiological load
    chronic_burden_index: float       # 0-100 lifetime retained load
    respiratory_risk_index: float     # 0-100 combined, susceptibility-adjusted

    # --- interpretable physical quantities ---
    alveolar_burden_ug: float
    tracheobronchial_burden_ug: float
    total_retained_ug: float
    deposited_today_ug: float
    inhaled_today_ug: float

    # --- biology ---
    inflammation: float               # 0-1
    antioxidant_reserve: float        # 0-1, 1 = fully replete
    oxidative_stress: float           # 0-1, = 1 - reserve

    # --- clinical translation ---
    pulmonary_age_delta_years: float
    fev1_predicted_ml: float
    fev1_estimated_ml: float
    excess_risk: dict[str, float]     # relative-risk uplifts today

    # --- diagnostics ---
    regional_burden_ug: dict[str, float]
    per_generation_burden_ug: list[float]
    clearance_half_life_days: float
    state: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["timestamp"] = self.timestamp.isoformat()
        return d


class LungTwinEngine:
    """
    Stateful integrator for one subject's digital lung twin.

    Usage::

        engine = LungTwinEngine(subject)
        engine.advance(DepositionInput(...))
        metrics = engine.metrics()
    """

    def __init__(
        self,
        subject: Subject,
        initial_state: TwinState | None = None,
        start_time: datetime | None = None,
    ) -> None:
        self.subject = subject
        self.phenotype = PHENOTYPES[subject.phenotype]
        now = start_time or datetime.utcnow()
        self.state = initial_state or TwinState(timestamp=now)
        self._history: list[tuple[datetime, NDArray[np.float64]]] = [
            (self.state.timestamp, self.state.vector.copy())
        ]
        self._deposited_window: list[tuple[datetime, float]] = []
        self._inhaled_window: list[tuple[datetime, float]] = []
        self._per_generation = np.zeros(24)
        self._A, self._sink_rows = self._build_transport_matrix()

    # ------------------------------------------------------------------
    # Matrix assembly
    # ------------------------------------------------------------------

    def _build_transport_matrix(self) -> tuple[NDArray[np.float64], dict[str, int]]:
        """
        Assemble the linear operator for the particle block, including sinks.

        Clearance rates are modulated by the subject's phenotype: cigarette
        smoke and COPD both impair ciliary function, which the model represents
        as a multiplicative reduction of the mucociliary rate constants. This is
        why the twin of a smoker retains a given deposit roughly twice as long
        as the twin of a healthy adult breathing identical air.
        """
        n_c = StateIndex.n_compartments
        n_s = StateIndex.n_sinks
        n = n_c + n_s
        a = np.zeros((n, n))
        sink_rows = {k: n_c + i for i, k in enumerate(
            (SINK_GI, SINK_BLOOD, SINK_LYMPH, SINK_ENVIRONMENT)
        )}

        clearance_mod = self.phenotype.clearance_modifier

        for comp in ICRP66_COMPARTMENTS:
            i = StateIndex.by_key[comp.key]

            # Mechanical transport is cilia-dependent for BB/bb/ET2 and
            # macrophage-dependent for AI; both are impaired by the same
            # phenotypes but to different degrees.
            if comp.region is LungRegion.ALVEOLAR:
                rate = comp.rate_per_day * (0.5 + 0.5 * clearance_mod)
            else:
                rate = comp.rate_per_day * clearance_mod

            # Dissolution into blood runs in parallel with mechanical transport
            # and is not impaired by ciliary dysfunction.
            #
            # Fresh alveolar deposit: the soluble (Type F) fraction is removed
            # at deposition time in `_source_vector`. The sequestered AI1–AI3
            # reservoir is the insoluble remnant and must not be drained at
            # 45/day — that half-time (~22 min) emptied the lifetime seed
            # during a single commute and forced Chronic Burden Index to 0
            # for every phenotype, including rhinitis and asthma.
            if comp.region is LungRegion.ALVEOLAR:
                absorption = INSOLUBLE_ABSORPTION_RATE_PER_DAY
            else:
                absorption = SOLUBLE_MASS_FRACTION * SLOW_ABSORPTION_RATE_PER_DAY
            # ET2 material is swallowed before it can dissolve appreciably.
            if comp.key in ("ET1", "ET2"):
                absorption = 0.0

            a[i, i] -= rate + absorption

            dest = comp.destination
            if dest in StateIndex.by_key:
                a[StateIndex.by_key[dest], i] += rate
            else:
                a[sink_rows[dest], i] += rate

            if absorption > 0:
                a[sink_rows[SINK_BLOOD], i] += absorption

            if comp.key == "AI3":
                lymph = AI3_TO_LYMPH_RATE_PER_DAY
                a[i, i] -= lymph
                a[sink_rows[SINK_LYMPH], i] += lymph

        return a, sink_rows

    # ------------------------------------------------------------------
    # Integration
    # ------------------------------------------------------------------

    def _source_vector(self, deposition: DepositionInput) -> NDArray[np.float64]:
        """Map regional deposition rates onto the compartment source vector."""
        n = StateIndex.n_compartments + StateIndex.n_sinks
        s = np.zeros(n)
        blood_row = self._sink_rows[SINK_BLOOD]
        for comp in ICRP66_COMPARTMENTS:
            region_rate = deposition.regional_ug_per_day.get(comp.region.value, 0.0)
            assigned = region_rate * comp.deposit_fraction
            if comp.region is LungRegion.ALVEOLAR:
                soluble = assigned * SOLUBLE_MASS_FRACTION
                s[blood_row] += soluble
                s[StateIndex.by_key[comp.key]] += assigned - soluble
            else:
                s[StateIndex.by_key[comp.key]] += assigned
        return s

    def advance(self, deposition: DepositionInput) -> None:
        """
        Step the twin forward by ``deposition.duration_days``.

        The particle block is advanced with the exact solution of the linear
        inhomogeneous system

            x(t + h) = e^{A h} x(t) + A^{-1} (e^{A h} - I) s

        computed via the augmented-matrix trick so that the singular-A case is
        handled without an explicit inverse. This is exact for a
        piecewise-constant source and never goes unstable no matter how stiff
        the rate spread or how long the step.
        """
        h = float(deposition.duration_days)
        if h <= 0:
            return

        n_c = StateIndex.n_compartments
        n_s = StateIndex.n_sinks
        n = n_c + n_s

        x = np.concatenate(
            [self.state.vector[StateIndex.compartments],
             self.state.vector[StateIndex.sinks]]
        )
        s = self._source_vector(deposition)

        # Augmented system: d/dt [x; 1] = [[A, s], [0, 0]] [x; 1]
        aug = np.zeros((n + 1, n + 1))
        aug[:n, :n] = self._A
        aug[:n, n] = s
        phi = _matrix_exp(aug * h)
        x_new = phi[:n, :n] @ x + phi[:n, n]
        x_new = np.maximum(x_new, 0.0)

        self.state.vector[StateIndex.compartments] = x_new[:n_c]
        self.state.vector[StateIndex.sinks] = x_new[n_c:]

        # ---- biological response block (RK4) ---------------------------
        redox = deposition.redox_dose_rate() / REDOX_REFERENCE_RATE
        redox *= self.phenotype.sensitivity
        self._step_response(h, redox)

        # ---- gas accumulators ------------------------------------------
        for gas in GAS_KEYS:
            idx = StateIndex.gas_by_key[gas]
            conc = deposition.gas_concentrations.get(gas, 0.0)
            decay = math.exp(-GAS_DECAY_PER_DAY * h)
            equilibrium = conc
            self.state.vector[idx] = (
                self.state.vector[idx] * decay + equilibrium * (1.0 - decay)
            )

        # ---- bookkeeping -----------------------------------------------
        deposited = sum(deposition.regional_ug_per_day.values()) * h
        self.state.timestamp = self.state.timestamp + timedelta(days=h)
        self._deposited_window.append((self.state.timestamp, deposited))
        self._history.append((self.state.timestamp, self.state.vector.copy()))
        self._trim_windows()

    def _step_response(self, h: float, redox_normalised: float) -> None:
        """RK4 on the three-state biological response cascade."""
        idx_s = StateIndex.response_by_key["signal"]
        idx_i = StateIndex.response_by_key["inflammation"]
        idx_a = StateIndex.response_by_key["antioxidant"]

        y = np.array([
            self.state.vector[idx_s],
            self.state.vector[idx_i],
            self.state.vector[idx_a],
        ])

        def f(v: NDArray[np.float64]) -> NDArray[np.float64]:
            sig, inf, anti = v
            # A depleted antioxidant reserve amplifies the inflammatory
            # response to further insult - the feedback that makes consecutive
            # bad-air days disproportionately worse than isolated ones.
            amplification = 1.0 + 1.6 * (1.0 - np.clip(anti, 0.0, 1.0))
            d_sig = K_SIGNAL_GENERATION * redox_normalised * amplification - K_SIGNAL_DECAY * sig
            d_inf = K_INFLAMMATION_GAIN * sig - K_INFLAMMATION_RESOLUTION * inf
            d_anti = (
                (ANTIOXIDANT_BASELINE - anti) / ANTIOXIDANT_RECOVERY_TAU
                - K_OXIDATIVE_DEPLETION * redox_normalised
            )
            return np.array([d_sig, d_inf, d_anti])

        # Sub-step so RK4 stays accurate for the fastest constant (2.2/day).
        n_sub = max(1, int(np.ceil(h * 24.0)))
        dt = h / n_sub
        for _ in range(n_sub):
            k1 = f(y)
            k2 = f(y + 0.5 * dt * k1)
            k3 = f(y + 0.5 * dt * k2)
            k4 = f(y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            y[0] = max(0.0, y[0])
            y[1] = max(0.0, y[1])
            y[2] = float(np.clip(y[2], 0.05, ANTIOXIDANT_BASELINE))

        self.state.vector[idx_s] = y[0]
        self.state.vector[idx_i] = y[1]
        self.state.vector[idx_a] = y[2]

    def add_generation_deposit(self, per_generation_ug: NDArray[np.float64]) -> None:
        """Accumulate the per-airway-generation map used by the 3D renderer."""
        self._per_generation = self._per_generation + np.asarray(per_generation_ug)

    def decay_generation_map(self, days: float) -> None:
        """
        Age the per-generation map with region-appropriate clearance.

        The 3D lung must not show the trachea glowing red for a week: bronchial
        deposits clear in hours. Applying the correct regional half-life here is
        what makes the visualisation honest.
        """
        rates = np.empty(24)
        rates[:9] = 10.0 * self.phenotype.clearance_modifier
        rates[9:17] = 2.0 * self.phenotype.clearance_modifier
        rates[17:] = 0.02 * (0.5 + 0.5 * self.phenotype.clearance_modifier)
        self._per_generation = self._per_generation * np.exp(-rates * days)

    def note_inhaled(self, micrograms: float) -> None:
        self._inhaled_window.append((self.state.timestamp, micrograms))

    def _trim_windows(self) -> None:
        cutoff = self.state.timestamp - timedelta(days=1)
        self._deposited_window = [
            (t, v) for t, v in self._deposited_window if t > cutoff
        ]
        self._inhaled_window = [(t, v) for t, v in self._inhaled_window if t > cutoff]
        if len(self._history) > 20000:
            self._history = self._history[-20000:]

    # ------------------------------------------------------------------
    # Projection onto user-facing metrics
    # ------------------------------------------------------------------

    def _reference_alveolar_burden(self) -> float:
        """
        Fixed CBI benchmark: the alveolar burden of a healthy 40-year-old who
        has breathed the Indian annual PM2.5 standard (40 ug/m3) since birth.

        The benchmark is deliberately *not* matched to the subject's age or
        city. A reference built with the subject's own age and exposure
        assumption cancels exactly against the seeded burden and turns the
        index into a constant.
        """
        from .state import cbi_reference_burden_ug

        return max(cbi_reference_burden_ug(), 1.0)

    def _clearance_half_life(self) -> float:
        """
        Effective half-life of the current total thoracic burden.

        Computed from the instantaneous mass-weighted clearance rate, so it
        moves as the burden shifts between fast bronchial and slow alveolar
        compartments. A useful, honest number to show the user: "at your
        current clearance rate, half of what is in your lungs now will be gone
        in N days."
        """
        total = 0.0
        weighted_rate = 0.0
        clearance_mod = self.phenotype.clearance_modifier
        for comp in ICRP66_COMPARTMENTS:
            if comp.region is LungRegion.EXTRATHORACIC:
                continue
            mass = float(self.state.vector[StateIndex.by_key[comp.key]])
            if comp.region is LungRegion.ALVEOLAR:
                rate = comp.rate_per_day * (0.5 + 0.5 * clearance_mod)
            else:
                rate = comp.rate_per_day * clearance_mod
            total += mass
            weighted_rate += mass * rate
        if total <= 1e-9 or weighted_rate <= 1e-12:
            return float("inf")
        return float(math.log(2.0) / (weighted_rate / total))

    def _excess_risk(self) -> dict[str, float]:
        """
        Today's relative-risk uplift for the endpoints the user cares about.

        Rather than applying published concentration-response functions to the
        *ambient* concentration (which is what every air-quality app does), we
        apply them to a concentration-equivalent derived from the subject's own
        deposited dose. Two people in the same city on the same day get
        different numbers, which is the entire point of the project.
        """
        from ..physiology.constants import SHORT_TERM_RR_PER_10UG

        # Convert the 24-hour deposited dose back to the ambient PM2.5
        # concentration that would have produced it in the reference adult, so
        # the published coefficients remain applicable.
        deposited_24h = self.deposited_last_24h()
        reference_daily_volume_m3 = 14.0
        reference_deposition_fraction = 0.30
        equivalent_conc = deposited_24h / (
            reference_daily_volume_m3 * reference_deposition_fraction
        )

        sensitivity = self.phenotype.sensitivity
        # Depleted antioxidant reserve raises the response to the same dose.
        redox_amp = 1.0 + 0.8 * (1.0 - self.state.antioxidant)

        out: dict[str, float] = {}
        for endpoint, rr in SHORT_TERM_RR_PER_10UG["pm2_5"].items():
            beta = math.log(rr) / 10.0
            excess = math.exp(beta * equivalent_conc * sensitivity * redox_amp) - 1.0
            out[endpoint] = float(excess)
        out["equivalent_ambient_pm25"] = float(equivalent_conc)
        return out

    def _pulmonary_age_delta(self) -> float:
        """
        Excess lung ageing, in years.

        The chronic alveolar burden is expressed as the lifetime mean PM2.5
        that would have produced it, and that concentration is converted to an
        excess FEV1 decrement using the cohort-derived slope. Dividing by the
        normal age-related decline gives an intuitive answer: "your lungs are
        functioning like someone N years older."
        """
        from .state import analytic_alveolar_burden_ug

        burden = self.state.alveolar_burden_ug
        # Invert the seeding relation (linear in concentration) with the same
        # age profile and clearance to get the equivalent lifetime mean.
        unit_burden = analytic_alveolar_burden_ug(
            self.subject.age_years, 1.0, self.phenotype.clearance_modifier
        )
        if unit_burden <= 0:
            return 0.0
        equivalent_lifetime_pm25 = burden / unit_burden

        # Excess above the WHO guideline drives excess decline. FEV1 grows
        # until the mid-twenties; the cohort decline slope applies only to the
        # years after that plateau.
        years = max(0.0, self.subject.age_years - FEV1_PLATEAU_AGE_YEARS)
        excess_conc = max(0.0, equivalent_lifetime_pm25 - 5.0)
        excess_decline_ml_per_year = (
            FEV1_DECLINE_ML_PER_YEAR_PER_10UG * excess_conc / 10.0
        )
        excess_total_ml = excess_decline_ml_per_year * years
        phenotype_factor = self.phenotype.sensitivity ** 0.5
        return float(
            excess_total_ml * phenotype_factor / FEV1_DECLINE_ML_PER_YEAR
        )

    def deposited_last_24h(self) -> float:
        return float(sum(v for _, v in self._deposited_window))

    def inhaled_last_24h(self) -> float:
        return float(sum(v for _, v in self._inhaled_window))

    def metrics(self) -> TwinMetrics:
        """Project the current state onto the interface metrics."""
        from ..physiology.constants import predicted_fev1_litres

        inflammation = self.state.inflammation
        antioxidant = self.state.antioxidant
        oxidative_stress = 1.0 - antioxidant

        # --- acute Lung Burden Index -----------------------------------
        # A saturating combination of the acute inflammatory state, the redox
        # deficit, and the freshly deposited mass still sitting in the
        # conducting airways. Bounded 0-100 by a soft link so that extreme days
        # do not produce meaningless four-digit numbers.
        acute_mass_term = self.state.bronchial_burden_ug + self.state.bronchiolar_burden_ug
        acute_mass_norm = acute_mass_term / 60.0
        raw_acute = 0.55 * inflammation + 0.25 * oxidative_stress + 0.20 * acute_mass_norm
        lbi = 100.0 * (1.0 - math.exp(-1.35 * max(raw_acute, 0.0)))

        # --- chronic burden index --------------------------------------
        # Retained alveolar load against a fixed benchmark (healthy
        # 40-year-old at the Indian annual standard since birth -> CBI 50).
        # Age, local long-term PM2.5 and impaired clearance enter through the
        # seeded and simulated burden itself; inflammatory sensitivity is a
        # risk modifier and belongs to RRI, not to a mass index.
        reference = self._reference_alveolar_burden()
        alveolar = float(self.state.alveolar_burden_ug)
        chronic = 100.0 * (1.0 - 2.0 ** (-max(alveolar, 0.0) / reference))

        # --- combined respiratory risk ---------------------------------
        # Weighted towards the acute term - that is the actionable part - but
        # the chronic reservoir sets the floor a person cannot get below today.
        combined = 0.62 * lbi + 0.38 * chronic
        combined *= 0.75 + 0.25 * self.phenotype.sensitivity
        rri = float(np.clip(combined, 0.0, 100.0))

        fev1_pred_ml = (
            predicted_fev1_litres(
                self.subject.height_m, self.subject.age_years, self.subject.sex
            )
            * 1000.0
        )
        age_delta = self._pulmonary_age_delta()
        # Acute inflammation causes a transient, reversible functional decrement
        # on top of the chronic structural one. The sensitivity already scales
        # the inflammation through the redox drive, so it is not applied twice;
        # 15 mL per a.u. gives a median acute decrement of about 55 mL for a
        # healthy two-wheeler commuter in a Delhi winter (revision, R2).
        acute_decrement_ml = ACUTE_FEV1_DECREMENT_ML_PER_AU * inflammation
        fev1_est_ml = max(
            300.0,
            fev1_pred_ml - age_delta * FEV1_DECLINE_ML_PER_YEAR - acute_decrement_ml,
        )

        return TwinMetrics(
            timestamp=self.state.timestamp,
            lung_burden_index=float(np.clip(lbi, 0.0, 100.0)),
            chronic_burden_index=float(np.clip(chronic, 0.0, 100.0)),
            respiratory_risk_index=rri,
            alveolar_burden_ug=self.state.alveolar_burden_ug,
            tracheobronchial_burden_ug=(
                self.state.bronchial_burden_ug + self.state.bronchiolar_burden_ug
            ),
            total_retained_ug=self.state.total_retained_ug,
            deposited_today_ug=self.deposited_last_24h(),
            inhaled_today_ug=self.inhaled_last_24h(),
            inflammation=float(np.clip(inflammation, 0.0, 5.0)),
            antioxidant_reserve=float(antioxidant),
            oxidative_stress=float(np.clip(oxidative_stress, 0.0, 1.0)),
            pulmonary_age_delta_years=age_delta,
            fev1_predicted_ml=fev1_pred_ml,
            fev1_estimated_ml=fev1_est_ml,
            excess_risk=self._excess_risk(),
            regional_burden_ug=self.state.regional_burden(),
            per_generation_burden_ug=[float(x) for x in self._per_generation],
            clearance_half_life_days=self._clearance_half_life(),
            state=self.state.as_dict(),
        )

    # ------------------------------------------------------------------
    # History access
    # ------------------------------------------------------------------

    def history_series(self) -> list[dict]:
        """Compact time series of the key state variables, for charting."""
        out = []
        for t, v in self._history:
            alveolar = sum(v[StateIndex.by_key[k]] for k in ("AI1", "AI2", "AI3"))
            tb = sum(v[StateIndex.by_key[k]] for k in ("BB1", "BB2", "bb1", "bb2"))
            out.append(
                {
                    "t": t.isoformat(),
                    "alveolar_ug": float(alveolar),
                    "tracheobronchial_ug": float(tb),
                    "inflammation": float(v[StateIndex.response_by_key["inflammation"]]),
                    "antioxidant": float(v[StateIndex.response_by_key["antioxidant"]]),
                }
            )
        return out
