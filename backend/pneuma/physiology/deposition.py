"""
Where does an inhaled particle actually land?

ALVEOVIA answers this with a hybrid model that mirrors the architecture of
ICRP Publication 66 itself:

    extrathoracic region  ->  empirical efficiency curves (ICRP-66 fits),
                              re-scaled for the true inspiratory flow and for
                              nasal / oral route partitioning
    thoracic region       ->  a mechanistic multi-path calculation over the
                              24 Weibel generations, resolving impaction,
                              sedimentation and Brownian diffusion separately
                              on inspiration, breath pause and expiration

The mechanistic half is what makes the digital twin more than a dashboard: it
returns a *per-generation* deposition vector, so the 3D lung can be coloured by
where the mass actually went rather than by a single scalar. It also responds
correctly to things a lookup table cannot capture - tidal volume, breathing
frequency, airway narrowing from asthma, and the switch to mouth breathing
during exertion.

Mechanism correlations
----------------------
impaction      Yeh H.C. & Schum G.M. (1980), Bull. Math. Biol. 42:461-480
sedimentation  Wang C.S. (1975) / Yeh & Schum (1980) inclined-tube formulation
diffusion      Gormley P.G. & Kennedy M. (1949), laminar-flow tube solution
ET region      ICRP Publication 66 (1994) curve fits as tabulated in
               Hinds W.C., "Aerosol Technology" 2nd ed. (1999), eqs. 11.9-11.12
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .aerosol import (
    kinetic_growth_trajectory,
    cunningham_slip,
    diffusion_coefficient,
    hygroscopic_growth_factor,
    lognormal_size_bins,
    relaxation_time,
    settling_velocity,
)
from .constants import (
    AIRWAY_RH,
    AMBIENT_PM_DENSITY,
    DEFAULT_KAPPA,
    KAPPA_BY_SOURCE,
    kappa_for_source,
    LAST_CONDUCTING_GENERATION,
    N_GENERATIONS,
    PHENOTYPES,
    REGION_GENERATIONS,
    WEIBEL_BRANCH_ANGLE_RAD,
    WEIBEL_COUNT,
    WEIBEL_DIAMETER_M,
    WEIBEL_GRAVITY_ANGLE_RAD,
    WEIBEL_LENGTH_M,
    WEIBEL_TOTAL_AREA_M2,
    WEIBEL_VOLUME_M3,
    LungRegion,
)
from .ventilation import Subject, VentilationState

__all__ = [
    "DepositionResult",
    "icrp66_regional_fractions",
    "compute_deposition",
    "deposition_spectrum",
]

#: ICRP-66 reference inspiratory flow for the tabulated curve fits, cm^3/s.
#: Light-exercise reference worker: 1.5 m^3/h (25 L/min) minute ventilation
#: with equal inspiratory and expiratory times, i.e. a mean inspiratory flow
#: of 2 x 25 L/min = 833 cm^3/s. (The submitted version used 250 cm^3/s, the
#: resting value, which inflated head capture at light exercise.)
ICRP_REFERENCE_FLOW_CM3_S: float = 833.0

#: Extrathoracic (nose/mouth-pharynx-larynx) airway volume, m^3. Sets the
#: residence time over which inhaled particles can grow before the larynx.
EXTRATHORACIC_VOLUME_M3: float = 50e-6

#: Growth model: "kinetic" integrates diffusional growth along the airway
#: humidity profile; "equilibrium" reproduces the submitted model (instant
#: growth to the 99.5 % RH equilibrium size before the head).
GROWTH_MODEL: str = "kinetic"

#: Effective size shift applied when converting the nasal ET efficiency curve
#: to the oral route. Mouth-throat geometry requires roughly a four-fold larger
#: impaction parameter (d_ae^2 * Q) to achieve the same collection efficiency,
#: i.e. a factor 2 in equivalent diameter.
ORAL_ROUTE_DIAMETER_SHIFT: float = 1.95


# ---------------------------------------------------------------------------
# ICRP-66 empirical regional curve fits (validation baseline + ET submodel)
# ---------------------------------------------------------------------------

def icrp66_regional_fractions(
    diameter_um: NDArray[np.float64] | float,
) -> dict[str, NDArray[np.float64]]:
    """
    ICRP-66 deposition fractions for the reference nose-breathing adult.

    All fractions are expressed relative to the *ambient* aerosol, i.e. the
    inhalable fraction is already folded into the head term.

    These closed-form fits are used for two purposes: as the extrathoracic
    submodel (after flow rescaling), and as an independent check that the
    mechanistic thoracic model is not drifting away from the international
    reference at reference conditions.
    """
    d = np.atleast_1d(np.asarray(diameter_um, dtype=np.float64))
    d = np.clip(d, 1e-4, 1e3)
    ln_d = np.log(d)

    inhalable = 1.0 - 0.5 * (1.0 - 1.0 / (1.0 + 0.00076 * d**2.8))

    head = inhalable * (
        1.0 / (1.0 + np.exp(6.84 + 1.183 * ln_d))
        + 1.0 / (1.0 + np.exp(0.924 - 1.885 * ln_d))
    )

    tracheobronchial = (0.00352 / d) * (
        np.exp(-0.234 * (ln_d + 3.40) ** 2)
        + 63.9 * np.exp(-0.819 * (ln_d - 1.61) ** 2)
    )

    alveolar = (0.0155 / d) * (
        np.exp(-0.416 * (ln_d + 2.84) ** 2)
        + 19.11 * np.exp(-0.482 * (ln_d - 1.362) ** 2)
    )

    head = np.clip(head, 0.0, 1.0)
    tracheobronchial = np.clip(tracheobronchial, 0.0, 1.0)
    alveolar = np.clip(alveolar, 0.0, 1.0)
    total = np.clip(head + tracheobronchial + alveolar, 0.0, 1.0)

    return {
        "inhalable": inhalable,
        "head": head,
        "tracheobronchial": tracheobronchial,
        "alveolar": alveolar,
        "total": total,
    }


def _extrathoracic_efficiency(
    d_ae_um: NDArray[np.float64],
    flow_cm3_s: float,
    oral_fraction: float,
) -> NDArray[np.float64]:
    """
    Fraction of *inhaled* particles captured before the trachea.

    The aerodynamic branch of the ICRP head fit is a logistic in ln(d) driven
    by inertial impaction, so it depends on d and Q only through the impaction
    parameter d^2 * Q. We therefore evaluate the published curve at an
    equivalent diameter

        d_eq = d * sqrt(Q / Q_ref)

    which extrapolates the fit to any breathing intensity in a way that is
    exact for an impaction-limited process. The thermodynamic (ultrafine)
    branch is left at reference conditions - diffusive nasal capture is only
    weakly flow-dependent.

    Mouth breathing is represented by shifting the aerodynamic branch to larger
    equivalent sizes: the mouth-throat is a far less efficient impactor than
    the nasal turbinates, which is exactly why hard exertion delivers coarse
    particles that resting nasal breathing would have filtered out.
    """
    d = np.clip(d_ae_um, 1e-4, 1e3)
    flow_ratio = max(flow_cm3_s, 1.0) / ICRP_REFERENCE_FLOW_CM3_S

    def aerodynamic_branch(shift: float) -> NDArray[np.float64]:
        d_eq = d * np.sqrt(flow_ratio) / shift
        return 1.0 / (1.0 + np.exp(0.924 - 1.885 * np.log(np.clip(d_eq, 1e-4, 1e3))))

    thermodynamic = 1.0 / (1.0 + np.exp(6.84 + 1.183 * np.log(d)))

    nasal = thermodynamic + aerodynamic_branch(1.0)
    # The oral route also loses most of the ultrafine capture that the nasal
    # mucosa provides, hence the 0.35 factor on the thermodynamic branch.
    oral = 0.35 * thermodynamic + aerodynamic_branch(ORAL_ROUTE_DIAMETER_SHIFT)

    f = float(np.clip(oral_fraction, 0.0, 1.0))
    return np.clip((1.0 - f) * nasal + f * oral, 0.0, 1.0)


def _inhalable_fraction(d_ae_um: NDArray[np.float64], wind_speed_m_s: float = 1.0) -> NDArray[np.float64]:
    """
    Fraction of ambient aerosol that enters the nose or mouth at all.

    ACGIH/ISO 7708 inhalable convention with a mild wind-speed dependence;
    above ~30 um most airborne mass simply never gets inhaled.
    """
    d = np.clip(d_ae_um, 1e-4, 1e3)
    base = 0.5 * (1.0 + np.exp(-0.06 * d))
    if wind_speed_m_s > 4.0:
        base = base + 1e-5 * d**2.75 * np.exp(0.055 * d)
    return np.clip(base, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Mechanistic single-passage efficiencies
# ---------------------------------------------------------------------------

def _impaction_efficiency(
    stokes: NDArray[np.float64], branch_angle_rad: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Yeh & Schum (1980) inertial impaction efficiency at a bifurcation.

    eta = 1 - (2/pi) * acos(theta * Stk) + (1/pi) * sin(2 * acos(theta * Stk))
    """
    x = np.clip(branch_angle_rad * stokes, 0.0, 1.0)
    acos_x = np.arccos(x)
    eta = 1.0 - (2.0 / np.pi) * acos_x + (1.0 / np.pi) * np.sin(2.0 * acos_x)
    return np.clip(np.where(branch_angle_rad * stokes >= 1.0, 1.0, eta), 0.0, 1.0)


def _sedimentation_efficiency(
    v_settle: NDArray[np.float64],
    length: NDArray[np.float64],
    diameter: NDArray[np.float64],
    velocity: NDArray[np.float64],
    gravity_angle_rad: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Gravitational settling in an inclined tube under laminar flow.

    eta = 1 - exp( -4 * g * Cc * rho * dp^2 * L * cos(phi) / (9 * pi * mu * d * U) )

    which, written in terms of the terminal settling velocity, is
    eta = 1 - exp( -8 * v_ts * L * cos(phi) / (pi * d * U) ) * (1/2)  ... the
    Yeh-Schum grouping is used verbatim below to stay faithful to the source.
    """
    u = np.clip(velocity, 1e-12, None)
    arg = (
        8.0 * v_settle * length * np.cos(gravity_angle_rad)
        / (2.0 * np.pi * np.clip(diameter, 1e-9, None) * u)
    )
    return np.clip(1.0 - np.exp(-np.clip(arg, 0.0, 60.0)), 0.0, 1.0)


def _diffusion_efficiency(
    diff_coeff: NDArray[np.float64],
    length: NDArray[np.float64],
    flow_per_airway: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Gormley-Kennedy diffusional deposition in a laminar-flow circular tube.

    mu = pi * D * L / Q
    """
    mu = np.pi * diff_coeff * length / np.clip(flow_per_airway, 1e-18, None)
    small = 1.0 - 2.56 * mu ** (2.0 / 3.0) + 1.2 * mu + 0.177 * mu ** (4.0 / 3.0)
    large = (
        0.819 * np.exp(-3.657 * mu)
        + 0.0975 * np.exp(-22.3 * mu)
        + 0.0325 * np.exp(-57.0 * mu)
    )
    penetration = np.where(mu < 0.02, small, large)
    return np.clip(1.0 - np.clip(penetration, 0.0, 1.0), 0.0, 1.0)


def _static_sedimentation(
    v_settle: NDArray[np.float64],
    diameter: NDArray[np.float64],
    residence_s: NDArray[np.float64],
    gravity_angle_rad: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Settling onto the wall of a stationary bolus during the breath pause."""
    arg = (
        4.0 * v_settle * residence_s * np.cos(gravity_angle_rad)
        / (np.pi * np.clip(diameter, 1e-9, None))
    )
    return np.clip(1.0 - np.exp(-np.clip(arg, 0.0, 60.0)), 0.0, 1.0)


def _static_diffusion(
    diff_coeff: NDArray[np.float64],
    diameter: NDArray[np.float64],
    residence_s: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Diffusive loss from a stationary bolus, first radial eigenmode of the
    cylindrical diffusion equation (lambda_1 = 2.405).
    """
    radius = np.clip(diameter, 1e-9, None) / 2.0
    arg = 5.783 * diff_coeff * residence_s / radius**2
    return np.clip(1.0 - np.exp(-np.clip(arg, 0.0, 60.0)), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class DepositionResult:
    """Outcome of a deposition calculation for one aerosol at one breathing state."""

    #: Fraction of *ambient* airborne mass deposited, per Weibel generation.
    per_generation: NDArray[np.float64]
    #: Fraction deposited in the extrathoracic (head) region.
    extrathoracic: float
    #: Regional totals keyed by :class:`LungRegion`.
    regional: dict[str, float]
    #: Total thoracic deposition fraction (bronchial + bronchiolar + alveolar).
    thoracic: float
    #: Total deposition fraction including the head.
    total: float
    #: Fraction inhaled at all (ISO 7708 inhalable convention).
    inhalable: float
    #: Mass-weighted effective wet diameter actually seen by the airways (um).
    effective_diameter_um: float
    #: Hygroscopic growth factor applied at the mass median.
    growth_factor: float
    #: The ICRP-66 reference values at the same size, for comparison.
    icrp_reference: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "per_generation": [float(x) for x in self.per_generation],
            "extrathoracic": self.extrathoracic,
            "regional": self.regional,
            "thoracic": self.thoracic,
            "total": self.total,
            "inhalable": self.inhalable,
            "effective_diameter_um": self.effective_diameter_um,
            "growth_factor": self.growth_factor,
            "icrp_reference": self.icrp_reference,
        }


# ---------------------------------------------------------------------------
# The multi-path engine
# ---------------------------------------------------------------------------

def _thoracic_deposition(
    d_wet_m: NDArray[np.float64],
    ventilation: VentilationState,
    airway_scale: float,
    n_parcels: int,
    density: NDArray[np.float64],
    d_insp_m: NDArray[np.float64] | None = None,
    density_insp: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """
    Per-generation thoracic deposition fractions for a whole size distribution.

    ``d_wet_m``/``density`` give the particle size and density used for the
    end-inspiratory pause and expiration. When ``d_insp_m`` (shape
    ``(n_sizes, 24)``) is supplied it gives the size on arrival in each
    generation during inspiration, which is how kinetic growth enters.

    The tidal volume is discretised into ``n_parcels`` fluid boluses. Bolus 0
    is inhaled first and therefore penetrates deepest; each bolus is tracked
    down the trumpet, held during the end-inspiratory pause, and tracked back
    out, with deposition accumulated per generation for the three mechanisms.

    Fully vectorised over (size bin x parcel): the only Python-level loop is
    over the 24 generations, which is inherently sequential because penetration
    is cumulative. A full day of ten-minute steps costs single-digit
    milliseconds, which is what makes the interactive "what-if" sliders on the
    front end possible.

    Returns an array of shape ``(n_sizes, 24)`` giving, for each size bin, the
    fraction of the *tracheal* mass flux deposited in each generation.
    """
    d_wet_m = np.atleast_1d(np.asarray(d_wet_m, dtype=np.float64))
    density = np.broadcast_to(np.atleast_1d(density), d_wet_m.shape)
    n_sizes = d_wet_m.size

    diam = WEIBEL_DIAMETER_M * airway_scale
    length = WEIBEL_LENGTH_M * airway_scale
    area = WEIBEL_COUNT * np.pi * (diam / 2.0) ** 2
    cum_volume = np.cumsum(area * length)

    tidal_m3 = ventilation.tidal_volume_l / 1000.0
    period_s = 60.0 / max(ventilation.breathing_frequency, 1e-3)
    # Inspiration : pause : expiration duty cycle. The pause shortens as
    # breathing quickens, which is one reason alveolar deposition *efficiency*
    # falls during heavy exertion even as the absolute dose rises sharply.
    t_insp = 0.42 * period_s
    t_pause = 0.06 * period_s if period_s > 1.5 else 0.02 * period_s
    t_exp = max(period_s - t_insp - t_pause, 1e-3)

    q_insp = tidal_m3 / max(t_insp, 1e-6)
    q_exp = tidal_m3 / t_exp

    tau = relaxation_time(d_wet_m, 1.0) * density  # tau scales linearly in rho
    v_ts = tau * 9.80665
    d_diff = diffusion_coefficient(d_wet_m)
    if d_insp_m is not None:
        rho_i = density_insp if density_insp is not None else np.broadcast_to(density[:, None], d_insp_m.shape)
        tau_i = relaxation_time(d_insp_m.ravel(), 1.0).reshape(d_insp_m.shape) * rho_i
        vts_i = tau_i * 9.80665
        ddiff_i = diffusion_coefficient(d_insp_m.ravel()).reshape(d_insp_m.shape)
    else:
        tau_i = np.repeat(tau[:, None], N_GENERATIONS, axis=1)
        vts_i = tau_i * 9.80665
        ddiff_i = np.repeat(d_diff[:, None], N_GENERATIONS, axis=1)

    # Resting depth of each parcel, as cumulative volume from the trachea:
    # parcel 0 is pushed to the tidal front, the last parcel stays proximal.
    parcel_volume = tidal_m3 / n_parcels
    depth_volume = np.clip(
        tidal_m3 - (np.arange(n_parcels) + 0.5) * parcel_volume, 1e-12, None
    )
    reach = np.clip(
        np.searchsorted(cum_volume, depth_volume), 0, N_GENERATIONS - 1
    )

    deposited = np.zeros((n_sizes, N_GENERATIONS))
    surviving = np.full((n_sizes, n_parcels), 1.0 / n_parcels)

    # ---- inspiratory transit ------------------------------------------
    for g in range(N_GENERATIONS):
        active = reach >= g
        if not active.any():
            break
        u = q_insp / max(area[g], 1e-12)
        q_airway = q_insp / max(WEIBEL_COUNT[g], 1.0)
        stk = tau_i[:, g] * u / (diam[g] / 2.0)

        e_imp = _impaction_efficiency(stk, np.full(n_sizes, WEIBEL_BRANCH_ANGLE_RAD[g]))
        e_sed = _sedimentation_efficiency(
            vts_i[:, g], np.full(n_sizes, length[g]), np.full(n_sizes, diam[g]),
            np.full(n_sizes, u), np.full(n_sizes, WEIBEL_GRAVITY_ANGLE_RAD[g]),
        )
        e_dif = _diffusion_efficiency(
            ddiff_i[:, g], np.full(n_sizes, length[g]), np.full(n_sizes, q_airway)
        )
        # Mechanisms act on the same population; combine as independent removal
        # probabilities rather than by naive addition, which would exceed 1.
        eta = (1.0 - (1.0 - e_imp) * (1.0 - e_sed) * (1.0 - e_dif))[:, None]

        captured = surviving[:, active] * eta
        deposited[:, g] += captured.sum(axis=1)
        surviving[:, active] -= captured

    # ---- end-inspiratory pause at depth --------------------------------
    if t_pause > 0:
        for g in np.unique(reach):
            parcels = reach == g
            e_sed = _static_sedimentation(
                v_ts, np.full(n_sizes, diam[g]), np.full(n_sizes, t_pause),
                np.full(n_sizes, WEIBEL_GRAVITY_ANGLE_RAD[g]),
            )
            e_dif = _static_diffusion(
                d_diff, np.full(n_sizes, diam[g]), np.full(n_sizes, t_pause)
            )
            eta = (1.0 - (1.0 - e_sed) * (1.0 - e_dif))[:, None]
            captured = surviving[:, parcels] * eta
            deposited[:, g] += captured.sum(axis=1)
            surviving[:, parcels] -= captured

    # ---- expiratory transit ---------------------------------------------
    # No bifurcation impaction on expiration: flow converges rather than
    # splitting, so the inertial term is negligible.
    for g in range(N_GENERATIONS - 1, -1, -1):
        active = reach >= g
        if not active.any():
            continue
        u = q_exp / max(area[g], 1e-12)
        q_airway = q_exp / max(WEIBEL_COUNT[g], 1.0)
        e_sed = _sedimentation_efficiency(
            v_ts, np.full(n_sizes, length[g]), np.full(n_sizes, diam[g]),
            np.full(n_sizes, u), np.full(n_sizes, WEIBEL_GRAVITY_ANGLE_RAD[g]),
        )
        e_dif = _diffusion_efficiency(
            d_diff, np.full(n_sizes, length[g]), np.full(n_sizes, q_airway)
        )
        eta = (1.0 - (1.0 - e_sed) * (1.0 - e_dif))[:, None]
        captured = surviving[:, active] * eta
        deposited[:, g] += captured.sum(axis=1)
        surviving[:, active] -= captured

    return deposited


def compute_deposition(
    mass_median_diameter_um: float,
    gsd: float,
    ventilation: VentilationState,
    subject: Subject,
    dominant_source: str | None = None,
    relative_humidity_ambient: float = 0.55,
    n_size_bins: int = 16,
    n_parcels: int = 12,
    particle_density: float = AMBIENT_PM_DENSITY,
) -> DepositionResult:
    """
    Full deposition calculation for a lognormal ambient aerosol.

    Steps
    -----
    1. Discretise the ambient mass size distribution into bins.
    2. Grow every bin hygroscopically to airway humidity, using a kappa chosen
       from the dominant emission source when one is known.
    3. Apply the inhalable-fraction convention.
    4. Remove the extrathoracic captured fraction (route-weighted).
    5. Run the mechanistic multi-path model on what penetrates the larynx.
    6. Mass-weight over bins.
    """
    d_ambient_um, mass_frac = lognormal_size_bins(
        mass_median_diameter_um, gsd, n_bins=n_size_bins
    )

    kappa = kappa_for_source(dominant_source)
    rh_amb = min(max(relative_humidity_ambient, 0.0), 0.95)

    phenotype = PHENOTYPES[subject.phenotype]
    airway_scale = phenotype.airway_calibre_modifier
    # Scale the reference Weibel geometry to the individual's lung size.
    size_scale = (subject.vital_capacity_l / 4.8) ** (1.0 / 3.0)
    airway_scale *= float(np.clip(size_scale, 0.6, 1.3))

    def wet_density(gf):
        return np.clip(particle_density / gf**3 + 997.0 * (1.0 - 1.0 / gf**3), 997.0, particle_density)

    d_insp_m = density_insp = None
    if GROWTH_MODEL == "equilibrium":
        # Submitted model: instant growth from ambient RH to 99.5 % RH.
        gf_airway = hygroscopic_growth_factor(d_ambient_um * 1e-6, kappa, AIRWAY_RH)
        gf_ambient = hygroscopic_growth_factor(d_ambient_um * 1e-6, kappa, rh_amb)
        growth = np.clip(gf_airway / np.clip(gf_ambient, 1e-6, None), 1.0, 4.0)
        growth_et = growth_late = growth
    else:
        # Kinetic growth along the inspired-air humidity history: RH rises
        # linearly from ambient to 99.5 % over the extrathoracic transit and
        # stays saturated in the lung. Head capture uses the mean size during
        # the head transit; each thoracic generation uses the size on arrival.
        q_insp = max(ventilation.tracheal_flow_m3_s, 1e-6)
        t_et = EXTRATHORACIC_VOLUME_M3 / q_insp
        period_s = 60.0 / max(ventilation.breathing_frequency, 1e-3)
        t_insp = 0.42 * period_s
        diam = WEIBEL_DIAMETER_M * airway_scale
        length = WEIBEL_LENGTH_M * airway_scale
        cum_vol = np.cumsum(WEIBEL_COUNT * np.pi * (diam / 2.0) ** 2 * length)
        tidal_m3 = ventilation.tidal_volume_l / 1000.0
        q_tidal = tidal_m3 / max(t_insp, 1e-6)
        t_gen = t_et + np.clip(cum_vol, 0.0, tidal_m3) / max(q_tidal, 1e-9)
        t_late = t_et + t_insp + 0.5 * (period_s - t_insp)
        grid = np.unique(np.concatenate([np.linspace(0.0, t_et, 11), np.geomspace(max(t_et, 1e-3), t_late, 22)]))

        def rh_of_t(tt, a=rh_amb, te=t_et):
            return a + (AIRWAY_RH - a) * min(tt / max(te, 1e-9), 1.0)

        traj = kinetic_growth_trajectory(d_ambient_um * 1e-6, kappa, rh_amb, grid, rh_of_t)
        traj = traj / traj[0]  # growth relative to the ambient (as-measured) size
        in_et = grid <= t_et + 1e-12
        growth_et = traj[in_et].mean(axis=0)
        growth_gen = np.stack([np.array([np.interp(tg, grid, traj[:, b]) for tg in t_gen])
                               for b in range(traj.shape[1])])
        growth_late = np.array([np.interp(t_late, grid, traj[:, b]) for b in range(traj.shape[1])])
        growth = growth_late
        d_insp_m = d_ambient_um[:, None] * growth_gen * 1e-6
        density_insp = wet_density(growth_gen)

    d_wet_um = d_ambient_um * growth_late
    d_wet_m = d_wet_um * 1e-6
    # Water uptake dilutes the particle: density moves towards that of water.
    wet_density_late = wet_density(growth_late)

    inhalable = _inhalable_fraction(d_ambient_um)
    flow_cm3_s = ventilation.tracheal_flow_m3_s * 1e6
    et_eff = _extrathoracic_efficiency(d_ambient_um * growth_et, flow_cm3_s, ventilation.oral_fraction)

    entering = mass_frac * inhalable
    captured_et = entering * et_eff
    penetrating = entering - captured_et

    gen_frac = _thoracic_deposition(
        d_wet_m, ventilation, airway_scale, n_parcels, wet_density_late,
        d_insp_m=d_insp_m, density_insp=density_insp,
    )
    per_gen = (penetrating[:, None] * gen_frac).sum(axis=0)
    et_total = float(captured_et.sum())
    inhalable_total = float(entering.sum())
    eff_diam_num = float((mass_frac * d_wet_um).sum())

    regional: dict[str, float] = {}
    for region, gens in REGION_GENERATIONS.items():
        regional[region.value] = float(per_gen[list(gens)].sum())
    regional[LungRegion.EXTRATHORACIC.value] = float(et_total)

    thoracic = float(per_gen.sum())
    icrp = icrp66_regional_fractions(mass_median_diameter_um)

    return DepositionResult(
        per_generation=per_gen,
        extrathoracic=float(et_total),
        regional=regional,
        thoracic=thoracic,
        total=float(et_total + thoracic),
        inhalable=float(inhalable_total),
        effective_diameter_um=float(eff_diam_num / max(mass_frac.sum(), 1e-9)),
        growth_factor=float(np.average(growth, weights=mass_frac)),
        icrp_reference={
            "head": float(icrp["head"][0]),
            "tracheobronchial": float(icrp["tracheobronchial"][0]),
            "alveolar": float(icrp["alveolar"][0]),
            "total": float(icrp["total"][0]),
        },
    )


def deposition_spectrum(
    ventilation: VentilationState,
    subject: Subject,
    diameters_um: NDArray[np.float64] | None = None,
) -> dict[str, list[float]]:
    """
    Deposition fraction versus particle size at a fixed breathing state.

    Produces the classic U-shaped total-deposition curve with its minimum near
    0.3 um - the "penetration window" where particles are too big to diffuse
    and too small to impact, and which is therefore the size range that
    reaches the alveoli most efficiently per unit inhaled. Exposed through the
    API so the front end can plot the user's *personal* deposition curve
    against the ICRP reference and show how it shifts when they start
    exercising.
    """
    if diameters_um is None:
        diameters_um = np.logspace(-2.3, 1.3, 48)
    diameters_um = np.asarray(diameters_um, dtype=np.float64)

    phenotype = PHENOTYPES[subject.phenotype]
    airway_scale = phenotype.airway_calibre_modifier * float(
        np.clip((subject.vital_capacity_l / 4.8) ** (1.0 / 3.0), 0.6, 1.3)
    )
    flow_cm3_s = ventilation.tracheal_flow_m3_s * 1e6

    inh = _inhalable_fraction(diameters_um)
    et = _extrathoracic_efficiency(diameters_um, flow_cm3_s, ventilation.oral_fraction)
    pen = inh * (1.0 - et)

    gen = _thoracic_deposition(
        diameters_um * 1e-6, ventilation, airway_scale, 10,
        np.full(diameters_um.shape, AMBIENT_PM_DENSITY),
    )
    bronchial = gen[:, list(REGION_GENERATIONS[LungRegion.BRONCHIAL])].sum(axis=1)
    bronchiolar = gen[:, list(REGION_GENERATIONS[LungRegion.BRONCHIOLAR])].sum(axis=1)
    alveolar = gen[:, list(REGION_GENERATIONS[LungRegion.ALVEOLAR])].sum(axis=1)

    head = inh * et
    tb = pen * (bronchial + bronchiolar)
    alv = pen * alveolar
    total = head + tb + alv

    icrp = icrp66_regional_fractions(diameters_um)
    return {
        "diameters_um": [float(x) for x in diameters_um],
        "head": [float(x) for x in head],
        "tracheobronchial": [float(x) for x in tb],
        "alveolar": [float(x) for x in alv],
        "total": [float(x) for x in total],
        "icrp_head": [float(x) for x in icrp["head"]],
        "icrp_tracheobronchial": [float(x) for x in icrp["tracheobronchial"]],
        "icrp_alveolar": [float(x) for x in icrp["alveolar"]],
        "icrp_total": [float(x) for x in icrp["total"]],
    }
