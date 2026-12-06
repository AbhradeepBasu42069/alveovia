"""
Aerosol mechanics: the physics that decides where an inhaled particle lands.

Everything downstream in ALVEOVIA - the per-generation deposition map that drives
the 3D lung, the burden ODE, the health translation - rests on these four
quantities:

    * Cunningham slip correction  C_c(d)
    * Brownian diffusion coefficient  D(d)
    * gravitational settling velocity  v_ts(d)
    * Stokes number  Stk(d, U, D_airway)

and on one correction almost every consumer-facing exposure model omits:
hygroscopic growth of the particle as it equilibrates with 99.5 % RH airway
air at 37 degC. Because impaction and sedimentation scale with d^2, a growth
factor of 1.6 more than doubles the deposition efficiency of the accumulation
mode. Ignoring it biases deposited dose low by tens of percent.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constants import (
    AIR_DYNAMIC_VISCOSITY,
    AIR_TEMPERATURE_K,
    AIRWAY_RH,
    AMBIENT_PM_DENSITY,
    BOLTZMANN,
    DEFAULT_KAPPA,
    GRAVITY,
    MAX_GROWTH_FACTOR,
    MEAN_FREE_PATH,
    UNIT_DENSITY,
)

__all__ = [
    "cunningham_slip",
    "diffusion_coefficient",
    "settling_velocity",
    "stokes_number",
    "relaxation_time",
    "aerodynamic_to_physical_diameter",
    "physical_to_aerodynamic_diameter",
    "hygroscopic_growth_factor",
    "lognormal_size_bins",
]


def _as_array(x: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64)


# ---------------------------------------------------------------------------
# Slip, diffusion, settling
# ---------------------------------------------------------------------------

def cunningham_slip(diameter_m: ArrayLike, mean_free_path: float = MEAN_FREE_PATH) -> NDArray[np.float64]:
    """
    Cunningham slip correction factor.

    Continuum drag (Stokes' law) over-predicts resistance once the particle
    approaches the mean free path of the gas. The correction is essentially 1
    for coarse particles and grows without bound in the ultrafine range - at
    10 nm it is ~22, which is precisely why ultrafines diffuse so violently and
    deposit so efficiently in the deep lung.

    C_c = 1 + Kn * (1.257 + 0.4 * exp(-1.1 / Kn)),  Kn = 2 * lambda / d
    """
    d = np.clip(_as_array(diameter_m), 1e-10, None)
    kn = 2.0 * mean_free_path / d
    return 1.0 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))


def diffusion_coefficient(diameter_m: ArrayLike, temperature_k: float = AIR_TEMPERATURE_K) -> NDArray[np.float64]:
    """
    Stokes-Einstein Brownian diffusion coefficient, m^2/s.

    D = k_B * T * C_c / (3 * pi * mu * d)
    """
    d = np.clip(_as_array(diameter_m), 1e-10, None)
    cc = cunningham_slip(d)
    return BOLTZMANN * temperature_k * cc / (3.0 * np.pi * AIR_DYNAMIC_VISCOSITY * d)


def relaxation_time(
    diameter_m: ArrayLike, density: float = AMBIENT_PM_DENSITY
) -> NDArray[np.float64]:
    """Particle relaxation time tau = rho * d^2 * C_c / (18 * mu), seconds."""
    d = np.clip(_as_array(diameter_m), 1e-10, None)
    return density * d**2 * cunningham_slip(d) / (18.0 * AIR_DYNAMIC_VISCOSITY)


def settling_velocity(
    diameter_m: ArrayLike, density: float = AMBIENT_PM_DENSITY
) -> NDArray[np.float64]:
    """Terminal gravitational settling velocity, m/s."""
    return relaxation_time(diameter_m, density) * GRAVITY


def stokes_number(
    diameter_m: ArrayLike,
    velocity_m_s: ArrayLike,
    airway_diameter_m: ArrayLike,
    density: float = AMBIENT_PM_DENSITY,
) -> NDArray[np.float64]:
    """
    Stokes number governing inertial impaction at an airway bifurcation.

    Stk = tau * U / (D_airway / 2)

    Using the airway *radius* as the characteristic length is the convention of
    the Yeh & Schum impaction correlation used in :mod:`pneuma.physiology.deposition`.
    """
    tau = relaxation_time(diameter_m, density)
    u = _as_array(velocity_m_s)
    d_aw = np.clip(_as_array(airway_diameter_m), 1e-6, None)
    return tau * u / (d_aw / 2.0)


# ---------------------------------------------------------------------------
# Aerodynamic <-> physical diameter
# ---------------------------------------------------------------------------

def aerodynamic_to_physical_diameter(
    d_ae_m: ArrayLike,
    density: float = AMBIENT_PM_DENSITY,
    shape_factor: float = 1.0,
) -> NDArray[np.float64]:
    """
    Convert aerodynamic diameter (what monitors report) to geometric diameter.

    d_ae^2 * rho_0 * C_c(d_ae) = d_p^2 * (rho_p / chi) * C_c(d_p)

    Solved by fixed-point iteration because C_c depends on the unknown.
    """
    d_ae = _as_array(d_ae_m)
    d_p = d_ae * np.sqrt(UNIT_DENSITY * shape_factor / density)
    for _ in range(40):
        new = d_ae * np.sqrt(
            UNIT_DENSITY * shape_factor * cunningham_slip(d_ae)
            / (density * cunningham_slip(d_p))
        )
        if np.allclose(new, d_p, rtol=1e-10):
            d_p = new
            break
        d_p = new
    return d_p


def physical_to_aerodynamic_diameter(
    d_p_m: ArrayLike,
    density: float = AMBIENT_PM_DENSITY,
    shape_factor: float = 1.0,
) -> NDArray[np.float64]:
    """Inverse of :func:`aerodynamic_to_physical_diameter`."""
    d_p = _as_array(d_p_m)
    d_ae = d_p * np.sqrt(density / (UNIT_DENSITY * shape_factor))
    for _ in range(40):
        new = d_p * np.sqrt(
            density * cunningham_slip(d_p)
            / (UNIT_DENSITY * shape_factor * cunningham_slip(d_ae))
        )
        if np.allclose(new, d_ae, rtol=1e-10):
            d_ae = new
            break
        d_ae = new
    return d_ae


# ---------------------------------------------------------------------------
# Hygroscopic growth
# ---------------------------------------------------------------------------

def hygroscopic_growth_factor(
    dry_diameter_m: ArrayLike,
    kappa: float = DEFAULT_KAPPA,
    relative_humidity: float = AIRWAY_RH,
    temperature_k: float = AIR_TEMPERATURE_K,
    surface_tension: float = 0.0728,
) -> NDArray[np.float64]:
    """
    kappa-Koehler hygroscopic growth factor GF = d_wet / d_dry.

    Solves the Koehler equation

        S = (GF^3 - 1) / (GF^3 - (1 - kappa)) * exp(A / (GF * d_dry))

    for GF at a prescribed saturation ratio S, where the Kelvin term is

        A = 4 * sigma * M_w / (R * T * rho_w).

    Petters & Kreidenweis (2007), ACP 7:1961-1971.

    Deliquesced urban aerosol entering saturated airway air typically reaches
    GF ~ 1.4-2.0 for kappa in the 0.2-0.5 range, which is why the *effective*
    deposition diameter of "PM2.5" inside the lung is not 2.5 um and not even
    its ambient mass-median value.
    """
    d_dry = np.clip(_as_array(dry_diameter_m), 1e-10, None)
    s = float(np.clip(relative_humidity, 0.0, 0.99999))

    molar_mass_water = 0.018015  # kg/mol
    gas_constant = 8.314462  # J/(mol*K)
    density_water = 997.0  # kg/m^3
    kelvin_a = (
        4.0 * surface_tension * molar_mass_water
        / (gas_constant * temperature_k * density_water)
    )

    if kappa <= 0.0:
        return np.ones_like(d_dry)

    # Bisection on GF; the Koehler saturation is monotone in GF above the
    # critical diameter for the sub-saturated regime we care about.
    lo = np.ones_like(d_dry)
    hi = np.full_like(d_dry, MAX_GROWTH_FACTOR)

    def saturation(gf: NDArray[np.float64]) -> NDArray[np.float64]:
        g3 = gf**3
        raoult = (g3 - 1.0) / np.maximum(g3 - (1.0 - kappa), 1e-12)
        kelvin = np.exp(kelvin_a / np.maximum(gf * d_dry, 1e-12))
        return raoult * kelvin

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        too_small = saturation(mid) < s
        lo = np.where(too_small, mid, lo)
        hi = np.where(too_small, hi, mid)

    return np.clip(0.5 * (lo + hi), 1.0, MAX_GROWTH_FACTOR)


def _equilibrium_saturation(
    gf: NDArray[np.float64], d_dry: NDArray[np.float64], kappa: float, temperature_k: float,
    surface_tension: float = 0.0728,
) -> NDArray[np.float64]:
    """kappa-Koehler saturation ratio over a droplet of growth factor ``gf``."""
    kelvin_a = 4.0 * surface_tension * 0.018015 / (8.314462 * temperature_k * 997.0)
    g3 = gf**3
    raoult = (g3 - 1.0) / np.maximum(g3 - (1.0 - kappa), 1e-12)
    return raoult * np.exp(kelvin_a / np.maximum(gf * d_dry, 1e-12))


def kinetic_growth_trajectory(
    dry_diameter_m: ArrayLike,
    kappa: float,
    rh_ambient: float,
    times_s: NDArray[np.float64],
    rh_of_t,
    temperature_k: float = AIR_TEMPERATURE_K,
) -> NDArray[np.float64]:
    """
    Growth factor of each particle along a prescribed humidity history.

    Equilibrium growth assumes that a particle reaches its 99.5 % RH size the
    moment it is inhaled. Residence times in the head (~0.1 s) and conducting
    airways are comparable with the growth time of accumulation-mode particles
    near saturation, so the size actually seen by the nasal impactor is much
    closer to the ambient size. Here the diffusional growth equation for a
    solution droplet (Seinfeld and Pandis, eq. 13.x; Ferron 1977) is
    integrated with the water-vapour and heat-transfer transition corrections:

        D dD/dt = (S - S_eq(D)) / (F_d + F_k),
        F_d = rho_w R T / (4 p_s D_v' M_w),
        F_k = L rho_w / (4 k_a' T) * (L M_w / (R T) - 1).

    The step is implicit in D (bisection between the current and the
    equilibrium size), which is unconditionally stable for the fast
    small-particle limit. Returns GF with shape ``(len(times), n)``, starting
    from the ambient equilibrium growth factor.
    """
    d_dry = np.clip(_as_array(dry_diameter_m), 1e-10, None)
    if kappa <= 0.0:
        return np.ones((len(times_s), d_dry.size))
    t = temperature_k
    rho_w, m_w, r_gas = 997.0, 0.018015, 8.314462
    latent, k_air = 2.41e6, 0.0270
    p_sat = 610.94 * np.exp(17.625 * (t - 273.15) / (t - 273.15 + 243.04))
    d_v = 0.211e-4 * (t / 273.15) ** 1.94

    def resistance(dp):
        # Fuchs-Sutugin style transition corrections, accommodation = 1.
        dv = d_v / (1.0 + 2.0 * d_v / dp * np.sqrt(2.0 * np.pi * m_w / (r_gas * t)))
        ka = k_air / (1.0 + 2.0 * k_air / (dp * 0.7 * 1.2 * 1005.0) * np.sqrt(2.0 * np.pi * 0.02897 / (r_gas * t)))
        f_d = rho_w * r_gas * t / (4.0 * p_sat * dv * m_w)
        f_k = latent * rho_w / (4.0 * ka * t) * (latent * m_w / (r_gas * t) - 1.0)
        return f_d + f_k

    gf = hygroscopic_growth_factor(d_dry, kappa, min(max(rh_ambient, 0.0), 0.95), t)
    out = np.empty((len(times_s), d_dry.size))
    out[0] = gf
    for k in range(1, len(times_s)):
        dt = float(times_s[k] - times_s[k - 1])
        s_now = float(np.clip(rh_of_t(float(times_s[k])), 0.0, 0.99999))
        gf_eq = hygroscopic_growth_factor(d_dry, kappa, s_now, t)
        lo = np.minimum(gf, gf_eq)
        hi = np.maximum(gf, gf_eq)
        d_old2 = (gf * d_dry) ** 2
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            dp = mid * d_dry
            resid = dp**2 - d_old2 - 2.0 * dt * (s_now - _equilibrium_saturation(mid, d_dry, kappa, t)) / resistance(dp)
            lo = np.where(resid < 0.0, mid, lo)
            hi = np.where(resid < 0.0, hi, mid)
        gf = np.clip(0.5 * (lo + hi), 1.0, MAX_GROWTH_FACTOR)
        out[k] = gf
    return out


# ---------------------------------------------------------------------------
# Size distributions
# ---------------------------------------------------------------------------

def lognormal_size_bins(
    mass_median_diameter_um: float,
    gsd: float,
    n_bins: int = 24,
    span_gsd: float = 3.5,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Discretise a lognormal mass size distribution into bins.

    Returns ``(diameters_um, mass_fractions)`` where the fractions sum to 1.

    Treating PM2.5 as a single 2.5 um particle - which is what a surprising
    number of exposure calculators effectively do - is badly wrong: the mass
    median of urban PM2.5 sits near 0.6 um, and deposition efficiency varies by
    a factor of four across the width of the distribution. We therefore run the
    deposition model over the whole distribution and mass-weight the result.
    """
    if gsd <= 1.0:
        return np.array([mass_median_diameter_um]), np.array([1.0])

    ln_mmd = np.log(mass_median_diameter_um)
    ln_gsd = np.log(gsd)
    ln_edges = np.linspace(
        ln_mmd - span_gsd * ln_gsd, ln_mmd + span_gsd * ln_gsd, n_bins + 1
    )
    ln_centres = 0.5 * (ln_edges[:-1] + ln_edges[1:])

    # Mass fraction in each bin from the lognormal CDF.
    from math import erf, sqrt

    def cdf(x: float) -> float:
        return 0.5 * (1.0 + erf((x - ln_mmd) / (ln_gsd * sqrt(2.0))))

    fractions = np.array([cdf(ln_edges[i + 1]) - cdf(ln_edges[i]) for i in range(n_bins)])
    total = fractions.sum()
    if total <= 0:
        return np.exp(ln_centres), np.full(n_bins, 1.0 / n_bins)
    return np.exp(ln_centres), fractions / total
