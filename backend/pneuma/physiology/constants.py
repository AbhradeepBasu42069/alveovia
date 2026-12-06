"""
Physical, aerosol and physiological constants for the ALVEOVIA digital lung twin.

Every value here is traceable to a published source; the reference is given
inline so the numbers can be audited rather than taken on faith.

Primary references
------------------
[ICRP66]  ICRP Publication 66, "Human Respiratory Tract Model for Radiological
          Protection", Annals of the ICRP 24(1-3), 1994.
[Weibel]  Weibel E.R., "Morphometry of the Human Lung", Springer, 1963
          (Model "A", symmetric dichotomous branching, 23 generations).
[Hinds]   Hinds W.C., "Aerosol Technology", 2nd ed., Wiley, 1999
          (Ch. 11: the ICRP-66 regional deposition curve fits).
[Yeh-Schum] Yeh H.C. & Schum G.M., "Models of human lung airways and their
          application to inhaled particle deposition", Bull. Math. Biol. 42, 1980.
[GK]      Gormley P.G. & Kennedy M., "Diffusion from a stream flowing through a
          cylindrical tube", Proc. R. Irish Acad. 52A, 1949.
[Ainsworth] Ainsworth B.E. et al., "2011 Compendium of Physical Activities",
          Med. Sci. Sports Exerc. 43(8), 2011.
[EPA-EFH] US EPA, "Exposure Factors Handbook", EPA/600/R-09/052F, 2011,
          Chapter 6 (Inhalation Rates).
[ECSC]    Quanjer P.H. et al., "Lung volumes and forced ventilatory flows",
          Eur. Respir. J. 6 (Suppl 16), 1993.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np

# ---------------------------------------------------------------------------
# Fundamental physical constants
# ---------------------------------------------------------------------------

BOLTZMANN: Final[float] = 1.380649e-23  # J/K
GRAVITY: Final[float] = 9.80665  # m/s^2
STANDARD_PRESSURE: Final[float] = 101325.0  # Pa

#: Air properties at body conditions (37 degC, 1 atm, saturated - "BTPS").
#: The airway lumen is at core temperature and ~99.5 % relative humidity, which
#: is why we do not use room-temperature air properties.
AIR_TEMPERATURE_K: Final[float] = 310.15  # 37 degC
AIR_DYNAMIC_VISCOSITY: Final[float] = 1.90e-5  # Pa*s at 37 degC
AIR_DENSITY: Final[float] = 1.139  # kg/m^3 at 37 degC, 1 atm
#: Mean free path of air molecules at 37 degC (scaled from 0.0665 um at 20 degC
#: by lambda ~ T / (p * sqrt(1 + S/T)) with Sutherland constant S = 110.4 K).
MEAN_FREE_PATH: Final[float] = 0.0721e-6  # m

#: Reference density used to convert aerodynamic diameter to physical size.
UNIT_DENSITY: Final[float] = 1000.0  # kg/m^3
#: Bulk density of typical urban ambient particulate matter.
AMBIENT_PM_DENSITY: Final[float] = 1500.0  # kg/m^3


# ---------------------------------------------------------------------------
# Weibel Model "A" morphometry
# ---------------------------------------------------------------------------
# Symmetric dichotomous branching, 23 generations, referenced to a total lung
# volume of 4800 mL at ~75 % of total lung capacity [Weibel 1963, Table 11].
#
# Columns: generation, airway count, diameter (cm), length (cm),
#          branching angle (deg), gravity angle (deg)
#
# Branching and gravity angles follow the Yeh & Schum (1980) symmetric lung
# model, which supplies the geometric terms that Weibel's table omits.

_WEIBEL_A_RAW: Final[tuple[tuple[int, int, float, float, float, float], ...]] = (
    # gen, N,        d(cm),  L(cm),  theta(deg), phi(deg)
    (0,  1,          1.800, 12.000,  0.0,  0.0),
    (1,  2,          1.220,  4.760, 33.0, 20.0),
    (2,  4,          0.830,  1.900, 34.0, 31.0),
    (3,  8,          0.560,  0.760, 22.0, 43.0),
    (4,  16,         0.450,  1.270, 20.0, 39.0),
    (5,  32,         0.350,  1.070, 18.0, 39.0),
    (6,  64,         0.280,  0.900, 19.0, 40.0),
    (7,  128,        0.230,  0.760, 22.0, 36.0),
    (8,  256,        0.186,  0.640, 28.0, 39.0),
    (9,  512,        0.154,  0.540, 22.0, 45.0),
    (10, 1024,       0.130,  0.460, 33.0, 43.0),
    (11, 2048,       0.109,  0.390, 34.0, 45.0),
    (12, 4096,       0.095,  0.330, 37.0, 45.0),
    (13, 8192,       0.082,  0.270, 39.0, 60.0),
    (14, 16384,      0.074,  0.230, 39.0, 60.0),
    (15, 32768,      0.066,  0.200, 51.0, 60.0),
    (16, 65536,      0.060,  0.165, 45.0, 60.0),
    (17, 131072,     0.054,  0.141, 45.0, 60.0),
    (18, 262144,     0.050,  0.117, 45.0, 60.0),
    (19, 524288,     0.047,  0.099, 45.0, 60.0),
    (20, 1048576,    0.045,  0.083, 45.0, 60.0),
    (21, 2097152,    0.044,  0.070, 45.0, 60.0),
    (22, 4194304,    0.043,  0.059, 45.0, 60.0),
    (23, 8388608,    0.041,  0.050, 45.0, 60.0),
)

N_GENERATIONS: Final[int] = 24

WEIBEL_GENERATION: Final[np.ndarray] = np.array([r[0] for r in _WEIBEL_A_RAW], dtype=np.int32)
WEIBEL_COUNT: Final[np.ndarray] = np.array([r[1] for r in _WEIBEL_A_RAW], dtype=np.float64)
WEIBEL_DIAMETER_M: Final[np.ndarray] = np.array([r[2] for r in _WEIBEL_A_RAW]) * 1e-2
WEIBEL_LENGTH_M: Final[np.ndarray] = np.array([r[3] for r in _WEIBEL_A_RAW]) * 1e-2
WEIBEL_BRANCH_ANGLE_RAD: Final[np.ndarray] = np.deg2rad([r[4] for r in _WEIBEL_A_RAW])
WEIBEL_GRAVITY_ANGLE_RAD: Final[np.ndarray] = np.deg2rad([r[5] for r in _WEIBEL_A_RAW])

#: Cross-sectional area summed over all airways of a generation (m^2).
#: This is the famous "trumpet" curve: it collapses to ~2.5 cm^2 at the
#: trachea and explodes past 1 m^2 in the alveolar region, which is why
#: convective velocity - and therefore impaction - dies out distally.
WEIBEL_TOTAL_AREA_M2: Final[np.ndarray] = (
    WEIBEL_COUNT * np.pi * (WEIBEL_DIAMETER_M / 2.0) ** 2
)

#: Airway lumen volume per generation (m^3).
WEIBEL_VOLUME_M3: Final[np.ndarray] = WEIBEL_TOTAL_AREA_M2 * WEIBEL_LENGTH_M

#: Last purely conducting generation. Generations 0-16 constitute the
#: anatomical dead space (~150 mL); gas exchange begins at generation 17.
LAST_CONDUCTING_GENERATION: Final[int] = 16

#: Alveolar surface area recruited per generation (m^2), 0 for conducting
#: airways. Total ~ 130 m^2 for the reference adult [Weibel 1963].
ALVEOLAR_SURFACE_M2: Final[np.ndarray] = np.array(
    [0.0] * 17 + [1.41, 4.16, 10.4, 21.0, 34.4, 39.1, 12.7]
)


class LungRegion(str, Enum):
    """The four ICRP-66 anatomical regions used throughout ALVEOVIA."""

    #: Extrathoracic: anterior nose (ET1) plus posterior nasal passages,
    #: pharynx and larynx (ET2). Not part of the lung proper but it is where
    #: coarse particles are filtered out.
    EXTRATHORACIC = "extrathoracic"
    #: Bronchial: trachea and bronchi, Weibel generations 0-8. Ciliated,
    #: cleared in hours.
    BRONCHIAL = "bronchial"
    #: Bronchiolar: generations 9-16. Ciliated but slower.
    BRONCHIOLAR = "bronchiolar"
    #: Alveolar-interstitial: generations 17-23. No cilia; clearance is by
    #: macrophage phagocytosis over months to years. This is where chronic
    #: burden accumulates.
    ALVEOLAR = "alveolar"


#: Which Weibel generations map into which ICRP region.
REGION_GENERATIONS: Final[dict[LungRegion, tuple[int, ...]]] = {
    LungRegion.BRONCHIAL: tuple(range(0, 9)),
    LungRegion.BRONCHIOLAR: tuple(range(9, 17)),
    LungRegion.ALVEOLAR: tuple(range(17, 24)),
}


# ---------------------------------------------------------------------------
# ICRP-66 particle transport (clearance) rate constants
# ---------------------------------------------------------------------------
# Values in units of 1/day, from ICRP Publication 66 Table 17 ("reference
# values of particle transport rates"). The striking feature - and the reason
# a single-exponential "recovery" term is physiologically wrong - is that these
# rates span six orders of magnitude, from 100/day in the nasopharynx to
# 0.0001/day in the deep interstitium.

@dataclass(frozen=True)
class ClearanceCompartment:
    """One node of the ICRP-66 particle transport network."""

    key: str
    label: str
    region: LungRegion
    #: First-order transfer rate out of this compartment (1/day).
    rate_per_day: float
    #: Where the material goes: another compartment key, or a sink.
    destination: str
    #: Fraction of the region's deposit that is assigned to this compartment.
    deposit_fraction: float
    description: str

    @property
    def half_life_days(self) -> float:
        return float(np.log(2.0) / self.rate_per_day) if self.rate_per_day > 0 else np.inf


#: Sinks that leave the respiratory tract entirely.
SINK_GI = "gi_tract"        # swallowed, cleared to the gut
SINK_ENVIRONMENT = "environment"  # nose-blowing / expectoration
SINK_LYMPH = "lymph_nodes"  # thoracic lymph nodes - effectively permanent
SINK_BLOOD = "blood"        # dissolved and absorbed systemically

ICRP66_COMPARTMENTS: Final[tuple[ClearanceCompartment, ...]] = (
    ClearanceCompartment(
        key="ET1", label="Anterior nose", region=LungRegion.EXTRATHORACIC,
        rate_per_day=1.0, destination=SINK_ENVIRONMENT, deposit_fraction=0.0,
        description="Removed by nose-blowing and wiping; ~16 h half-time.",
    ),
    ClearanceCompartment(
        key="ET2", label="Posterior nasal / pharynx / larynx",
        region=LungRegion.EXTRATHORACIC,
        rate_per_day=100.0, destination=SINK_GI, deposit_fraction=1.0,
        description="Swallowed within ~10 minutes. Fastest compartment in the model.",
    ),
    ClearanceCompartment(
        key="BB1", label="Bronchial fast", region=LungRegion.BRONCHIAL,
        rate_per_day=10.0, destination="ET2", deposit_fraction=0.993,
        description="Mucociliary escalator, ~1.7 h half-time.",
    ),
    ClearanceCompartment(
        key="BB2", label="Bronchial slow", region=LungRegion.BRONCHIAL,
        rate_per_day=0.03, destination="BB1", deposit_fraction=0.007,
        description="Particles retained in or under the epithelium; ~23 d half-time.",
    ),
    ClearanceCompartment(
        key="bb1", label="Bronchiolar fast", region=LungRegion.BRONCHIOLAR,
        rate_per_day=2.0, destination="BB1", deposit_fraction=0.993,
        description="Slower distal mucociliary transport, ~8.3 h half-time.",
    ),
    ClearanceCompartment(
        key="bb2", label="Bronchiolar slow", region=LungRegion.BRONCHIOLAR,
        rate_per_day=0.03, destination="bb1", deposit_fraction=0.007,
        description="Sequestered bronchiolar fraction, ~23 d half-time.",
    ),
    ClearanceCompartment(
        key="AI1", label="Alveolar rapid", region=LungRegion.ALVEOLAR,
        rate_per_day=0.02, destination="bb1", deposit_fraction=0.30,
        description="Macrophage-mediated transport to the ciliated airways; ~35 d.",
    ),
    ClearanceCompartment(
        key="AI2", label="Alveolar slow", region=LungRegion.ALVEOLAR,
        rate_per_day=0.001, destination="bb1", deposit_fraction=0.60,
        description="~700 d half-time. Dominates the multi-year burden.",
    ),
    ClearanceCompartment(
        key="AI3", label="Alveolar sequestered", region=LungRegion.ALVEOLAR,
        rate_per_day=0.0001, destination="bb1", deposit_fraction=0.10,
        description="~7000 d half-time; effectively permanent within a lifetime.",
    ),
)

#: Additional transfer from the sequestered alveolar compartment into the
#: thoracic lymph nodes (ICRP-66 Table 17).
AI3_TO_LYMPH_RATE_PER_DAY: Final[float] = 0.00002

#: Fraction of deposited urban PM mass that is soluble and absorbs directly
#: into blood rather than being mechanically cleared. Ambient PM2.5 contains
#: 30-60 % water-soluble inorganic ions (sulphate, nitrate, ammonium); we treat
#: the soluble part as "Type F" (fast) absorption in ICRP terms.
SOLUBLE_MASS_FRACTION: Final[float] = 0.45
FAST_ABSORPTION_RATE_PER_DAY: Final[float] = 100.0  # Type F, ~10 min half-time
SLOW_ABSORPTION_RATE_PER_DAY: Final[float] = 0.005  # Type M/S residual
#: Dissolution of the insoluble alveolar remnant (ICRP-66 Type S slow rate).
#: The soluble fraction is removed at deposition, so what remains in AI1-AI3
#: is carbonaceous and crustal material that dissolves over decades.
INSOLUBLE_ABSORPTION_RATE_PER_DAY: Final[float] = 0.0001


# ---------------------------------------------------------------------------
# Metabolic equivalents (2011 Compendium of Physical Activities)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActivityProfile:
    """A behaviour a user can be doing in a given time slot."""

    key: str
    label: str
    met: float
    #: True when the activity happens outdoors and is therefore exposed to the
    #: full ambient concentration (modulated by proximity to traffic).
    outdoor: bool
    #: Multiplier applied to the local ambient concentration to represent
    #: proximity to the emission source (e.g. a cyclist in the traffic lane
    #: breathes a plume well above the background field).
    proximity_factor: float
    #: Compendium code, for traceability.
    compendium_code: str = ""


ACTIVITIES: Final[dict[str, ActivityProfile]] = {
    a.key: a
    for a in (
        ActivityProfile("sleep", "Sleeping", 0.95, False, 1.00, "07030"),
        ActivityProfile("rest", "Resting / lying awake", 1.0, False, 1.00, "07021"),
        ActivityProfile("sitting", "Sitting quietly", 1.3, False, 1.00, "07021"),
        ActivityProfile("office", "Desk / computer work", 1.5, False, 1.00, "11580"),
        ActivityProfile("standing", "Standing, light tasks", 2.0, False, 1.00, "11791"),
        ActivityProfile("housework", "Household chores", 3.3, False, 1.00, "05040"),
        ActivityProfile("cooking", "Cooking", 3.3, False, 1.00, "05035"),
        ActivityProfile("walk_slow", "Walking, 3.2 km/h", 2.8, True, 1.35, "17151"),
        ActivityProfile("walk", "Walking, 4.8 km/h", 3.5, True, 1.45, "17190"),
        ActivityProfile("walk_brisk", "Brisk walking, 5.6 km/h", 4.3, True, 1.55, "17200"),
        ActivityProfile("jog", "Jogging, 8 km/h", 8.3, True, 1.60, "12030"),
        ActivityProfile("run", "Running, 11 km/h", 11.0, True, 1.60, "12050"),
        ActivityProfile("cycle_leisure", "Cycling, <16 km/h", 4.0, True, 2.10, "01015"),
        ActivityProfile("cycle", "Cycling, 16-19 km/h", 6.8, True, 2.30, "01020"),
        ActivityProfile("cycle_fast", "Cycling, 19-22 km/h", 8.0, True, 2.30, "01030"),
        ActivityProfile("motorbike", "Riding a motorcycle", 3.5, True, 2.50, "16020"),
        ActivityProfile("drive", "Driving a car", 2.5, False, 1.80, "16010"),
        # Seated passenger of an open three-wheeler: passenger MET (riding in
        # a car or truck), in-plume factor of the driver's seat.
        ActivityProfile("auto_passenger", "Auto-rickshaw passenger", 1.3, False, 1.80, "16015"),
        ActivityProfile("bus", "Bus passenger", 1.3, False, 1.60, "16016"),
        ActivityProfile("metro", "Metro / subway passenger", 1.8, False, 2.20, "16016"),
        ActivityProfile("train", "Suburban train passenger", 1.5, False, 1.30, "16016"),
        ActivityProfile("gym", "Resistance training, vigorous", 6.0, False, 1.00, "02050"),
        ActivityProfile("yoga", "Yoga / stretching", 2.5, False, 1.00, "02150"),
        ActivityProfile("sport", "Team sport, competitive", 8.0, True, 1.20, "15610"),
    )
}


# ---------------------------------------------------------------------------
# Micro-environment infiltration
# ---------------------------------------------------------------------------
# F_INF is the fraction of the *outdoor* concentration that is present in a
# given indoor micro-environment at steady state. Values are pooled central
# estimates from the indoor-air literature (Chen & Zhao 2011, Atmos. Environ.;
# Diapouli et al. 2013; Shen & Gao 2019). Note the metro: underground rail
# systems are *net emitters* of iron-rich coarse and fine PM from wheel, rail
# and brake wear, so its factor exceeds 1.

@dataclass(frozen=True)
class MicroEnvironment:
    key: str
    label: str
    #: Infiltration / penetration factor per pollutant.
    factors: dict[str, float]
    #: Additive indoor source term (ug/m^3) present regardless of outdoor air,
    #: e.g. cooking, printers, rail dust.
    indoor_source: dict[str, float]
    description: str


MICRO_ENVIRONMENTS: Final[dict[str, MicroEnvironment]] = {
    m.key: m
    for m in (
        MicroEnvironment(
            "outdoor", "Outdoors",
            {"pm2_5": 1.00, "pm10": 1.00, "no2": 1.00, "o3": 1.00, "co": 1.00, "so2": 1.00},
            {}, "Full ambient exposure.",
        ),
        MicroEnvironment(
            "home", "Home (naturally ventilated)",
            {"pm2_5": 0.60, "pm10": 0.40, "no2": 0.65, "o3": 0.25, "co": 0.90, "so2": 0.40},
            {"pm2_5": 4.0}, "Typical urban dwelling without mechanical filtration.",
        ),
        MicroEnvironment(
            "home_filtered", "Home (HEPA / sealed)",
            {"pm2_5": 0.15, "pm10": 0.10, "no2": 0.50, "o3": 0.10, "co": 0.85, "so2": 0.25},
            {"pm2_5": 1.5}, "Portable HEPA purifier running, windows closed.",
        ),
        MicroEnvironment(
            "office", "Office (HVAC, MERV-13)",
            {"pm2_5": 0.30, "pm10": 0.20, "no2": 0.55, "o3": 0.20, "co": 0.85, "so2": 0.30},
            {"pm2_5": 2.0}, "Mechanically ventilated commercial building.",
        ),
        MicroEnvironment(
            "car_recirc", "Car (recirculation on)",
            {"pm2_5": 0.35, "pm10": 0.25, "no2": 0.40, "o3": 0.15, "co": 0.70, "so2": 0.35},
            {}, "Cabin filter plus recirculation strongly cuts the in-traffic plume.",
        ),
        MicroEnvironment(
            "car_fresh", "Car (fresh-air intake)",
            {"pm2_5": 0.90, "pm10": 0.75, "no2": 0.95, "o3": 0.30, "co": 1.00, "so2": 0.80},
            {}, "Drawing air directly from the exhaust plume ahead.",
        ),
        MicroEnvironment(
            "bus", "Bus",
            {"pm2_5": 0.85, "pm10": 0.70, "no2": 0.90, "o3": 0.25, "co": 0.95, "so2": 0.75},
            {"pm2_5": 3.0}, "Frequent door opening at kerbside.",
        ),
        MicroEnvironment(
            "metro_underground", "Metro (underground)",
            {"pm2_5": 0.50, "pm10": 0.45, "no2": 0.35, "o3": 0.05, "co": 0.60, "so2": 0.30},
            {"pm2_5": 55.0, "pm10": 130.0},
            "Underground rail is a net PM source: abrasion of wheel, rail and "
            "brake generates iron-rich particles that dominate the cabin aerosol.",
        ),
        MicroEnvironment(
            "metro_surface", "Metro / train (above ground)",
            {"pm2_5": 0.70, "pm10": 0.55, "no2": 0.60, "o3": 0.20, "co": 0.85, "so2": 0.55},
            {"pm2_5": 6.0}, "Above-ground rolling stock with door cycling.",
        ),
        MicroEnvironment(
            "gym", "Gym / indoor sports hall",
            {"pm2_5": 0.45, "pm10": 0.35, "no2": 0.55, "o3": 0.15, "co": 0.85, "so2": 0.35},
            {"pm2_5": 6.0},
            "Resuspension from foot traffic offsets some of the filtration benefit; "
            "the real risk driver here is the elevated ventilation rate.",
        ),
        MicroEnvironment(
            "mall", "Shopping centre / large indoor venue",
            {"pm2_5": 0.35, "pm10": 0.25, "no2": 0.50, "o3": 0.15, "co": 0.85, "so2": 0.30},
            {"pm2_5": 3.0}, "Large-volume HVAC space.",
        ),
        MicroEnvironment(
            "kitchen_cooking", "Kitchen while cooking",
            {"pm2_5": 0.60, "pm10": 0.40, "no2": 0.65, "o3": 0.20, "co": 0.90, "so2": 0.40},
            {"pm2_5": 90.0, "no2": 40.0, "co": 2500.0},
            "Combustion cooking is frequently the single largest daily PM peak "
            "for people who are not commuting through heavy traffic.",
        ),
    )
}


# ---------------------------------------------------------------------------
# Pollutant metadata
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Pollutant:
    key: str
    label: str
    unit: str
    #: WHO 2021 Global Air Quality Guideline, 24-hour (or 8-h for CO/O3).
    who_guideline_24h: float | None
    #: WHO annual guideline where one exists.
    who_guideline_annual: float | None
    #: Is this a particle (subject to deposition modelling) or a gas?
    is_particle: bool
    #: Representative count-median aerodynamic diameter (um) of the mass
    #: distribution, used to drive the deposition model.
    median_diameter_um: float | None
    #: Geometric standard deviation of the lognormal mass distribution.
    gsd: float | None


POLLUTANTS: Final[dict[str, Pollutant]] = {
    p.key: p
    for p in (
        # Urban ambient PM2.5 mass is dominated by the accumulation mode,
        # mass median aerodynamic diameter ~0.6 um, GSD ~2.0.
        Pollutant("pm2_5", "PM2.5", "ug/m3", 15.0, 5.0, True, 0.6, 2.0),
        # PM10 mass median sits in the coarse mode, ~5 um.
        Pollutant("pm10", "PM10", "ug/m3", 45.0, 15.0, True, 5.0, 2.2),
        Pollutant("no2", "Nitrogen dioxide", "ug/m3", 25.0, 10.0, False, None, None),
        Pollutant("o3", "Ozone", "ug/m3", 100.0, None, False, None, None),
        Pollutant("co", "Carbon monoxide", "ug/m3", 4000.0, None, False, None, None),
        Pollutant("so2", "Sulphur dioxide", "ug/m3", 40.0, None, False, None, None),
    )
}

PARTICLE_POLLUTANTS: Final[tuple[str, ...]] = ("pm2_5", "pm10")
GAS_POLLUTANTS: Final[tuple[str, ...]] = ("no2", "o3", "co", "so2")


# ---------------------------------------------------------------------------
# Hygroscopic growth
# ---------------------------------------------------------------------------
# Ambient particles entering the airways encounter ~99.5 % RH at 37 degC and
# take up water, growing by a factor GF. Because deposition efficiency depends
# on d^2 (impaction, sedimentation) this is a first-order effect that is
# routinely ignored by exposure models - and one of the reasons naive dose
# estimates are biased low for hygroscopic urban aerosol.
#
# kappa-Koehler hygroscopicity parameters (Petters & Kreidenweis 2007):
KAPPA_BY_SOURCE: Final[dict[str, float]] = {
    "traffic": 0.10,    # soot-dominated, weakly hygroscopic
    "biomass": 0.15,    # organic-rich
    "industrial": 0.45,  # sulphate-rich
    "dust": 0.03,       # crustal, nearly hydrophobic
    "secondary": 0.55,  # ammonium sulphate / nitrate
    "sea_salt": 1.10,
}
DEFAULT_KAPPA: Final[float] = 0.25
#: Source-mix labels used by the exposure walker mapped to the kappa classes
#: above. The submitted code looked the labels up directly, so every source
#: except traffic and industrial fell back to DEFAULT_KAPPA.
KAPPA_SOURCE_ALIASES: Final[dict[str, str]] = {
    "biomass_burning": "biomass",
    "road_dust": "dust",
    "construction_dust": "dust",
    "secondary_photochemical": "secondary",
}


def kappa_for_source(source: str | None) -> float:
    key = KAPPA_SOURCE_ALIASES.get(source or "", source or "")
    return KAPPA_BY_SOURCE.get(key, DEFAULT_KAPPA)
#: Relative humidity inside the conducting airways.
AIRWAY_RH: Final[float] = 0.995
#: Cap on growth factor to keep the Koehler singularity at RH -> 1 physical.
MAX_GROWTH_FACTOR: Final[float] = 4.0


# ---------------------------------------------------------------------------
# Ventilation
# ---------------------------------------------------------------------------

#: Oxygen cost of one MET, mL O2 per kg body mass per minute.
MET_OXYGEN_COST: Final[float] = 3.5
#: Ventilatory equivalent for oxygen (litres of air per litre of O2) at rest.
VENT_EQUIVALENT_REST: Final[float] = 27.0
#: Ventilatory equivalent at maximal exertion - respiratory compensation for
#: metabolic acidosis drives this up above the resting value.
VENT_EQUIVALENT_MAX: Final[float] = 36.0
#: MET at which the ventilatory equivalent starts to rise.
VENT_EQUIVALENT_BREAKPOINT: Final[float] = 4.0
VENT_EQUIVALENT_CEILING_MET: Final[float] = 12.0

#: Tidal-volume saturation constant, litres of ventilation (see ventilation.py).
TIDAL_VOLUME_SCALE: Final[float] = 33.0
#: Tidal volume saturates near 55-60 % of vital capacity.
TIDAL_VOLUME_VC_FRACTION: Final[float] = 0.55

#: Minute ventilation above which healthy adults recruit the oral route
#: (Niinimaa et al. 1980, Respir. Physiol. 42:61-71).
ORONASAL_SWITCH_VE: Final[float] = 35.0
ORONASAL_SATURATION_VE: Final[float] = 90.0
#: Maximum fraction of tidal flow taken through the mouth in habitual
#: nose-breathers at high ventilation.
MAX_ORAL_FRACTION: Final[float] = 0.55


# ---------------------------------------------------------------------------
# Reference lung function (ECSC / ERS 1993 prediction equations)
# ---------------------------------------------------------------------------

def predicted_fev1_litres(height_m: float, age_years: float, sex: str) -> float:
    """Predicted FEV1 for a healthy adult [ECSC 1993]."""
    if sex.lower().startswith("m"):
        return 4.30 * height_m - 0.029 * age_years - 2.49
    return 3.95 * height_m - 0.025 * age_years - 2.60


def predicted_fvc_litres(height_m: float, age_years: float, sex: str) -> float:
    """Predicted forced vital capacity for a healthy adult [ECSC 1993]."""
    if sex.lower().startswith("m"):
        return 5.76 * height_m - 0.026 * age_years - 4.34
    return 4.43 * height_m - 0.026 * age_years - 2.89


def predicted_vital_capacity_litres(height_m: float, age_years: float, sex: str) -> float:
    """Slow vital capacity, used to cap tidal volume during exertion."""
    return predicted_fvc_litres(height_m, age_years, sex) * 1.02


#: Normal age-related FEV1 decline after the mid-twenties plateau
#: (Kerstjens et al. 1997; Lange et al. 2015). Used to convert an excess
#: functional decrement into an equivalent number of years of ageing.
FEV1_DECLINE_ML_PER_YEAR: Final[float] = 30.0

#: Excess annual FEV1 decrement attributable to long-term PM2.5 exposure,
#: mL per year per 10 ug/m3 (pooled from ESCAPE, SAPALDIA and MESA-Lung
#: cohort analyses; central estimate used here, see docs/SCIENCE.md).
FEV1_DECLINE_ML_PER_YEAR_PER_10UG: Final[float] = 8.0


# ---------------------------------------------------------------------------
# Exposure-response coefficients
# ---------------------------------------------------------------------------
# Short-term (24 h) relative risks per 10 ug/m3 PM2.5 unless noted.
# Sources: WHO 2021 systematic review; Orellano et al. 2020 Environ. Int.;
# Zheng et al. 2015 PLoS ONE (asthma ED visits); Mills et al. 2015 BMJ Open.

SHORT_TERM_RR_PER_10UG: Final[dict[str, dict[str, float]]] = {
    "pm2_5": {
        "all_cause_mortality": 1.0065,
        "respiratory_admission": 1.0190,
        "asthma_ed_visit": 1.0230,
        "copd_exacerbation": 1.0310,
    },
    "pm10": {
        "all_cause_mortality": 1.0041,
        "respiratory_admission": 1.0100,
        "asthma_ed_visit": 1.0150,
        "copd_exacerbation": 1.0200,
    },
    "no2": {
        "all_cause_mortality": 1.0072,
        "respiratory_admission": 1.0150,
        "asthma_ed_visit": 1.0260,
        "copd_exacerbation": 1.0180,
    },
    "o3": {
        "all_cause_mortality": 1.0043,
        "respiratory_admission": 1.0090,
        "asthma_ed_visit": 1.0110,
        "copd_exacerbation": 1.0120,
    },
}

#: GEMM (Global Exposure Mortality Model, Burnett et al. 2018 PNAS) parameters
#: for non-communicable disease + lower respiratory infection, ages pooled.
#: hazard(z) = exp( theta * log(1 + z/alpha) / (1 + exp(-(z - mu)/nu)) )
#: with z = max(0, C - counterfactual).
GEMM_NCD_LRI: Final[dict[str, float]] = {
    "theta": 0.1430,
    "alpha": 1.6,
    "mu": 15.5,
    "nu": 36.8,
    "counterfactual": 2.4,
}
GEMM_COPD: Final[dict[str, float]] = {
    "theta": 0.2510,
    "alpha": 6.5,
    "mu": 2.5,
    "nu": 32.0,
    "counterfactual": 2.4,
}


# ---------------------------------------------------------------------------
# Susceptibility phenotypes
# ---------------------------------------------------------------------------
# Multipliers applied to the toxicodynamic response, not to the deposited dose.
# Asthma and COPD both impair mucociliary clearance and amplify the
# inflammatory response to a given deposited mass.

@dataclass(frozen=True)
class Phenotype:
    key: str
    label: str
    #: Multiplier on inflammatory response per unit deposited dose.
    sensitivity: float
    #: Multiplier on mucociliary clearance rates (<1 means impaired clearance).
    clearance_modifier: float
    #: Multiplier on airway resistance, feeds the deposition model via
    #: narrower effective airway calibre.
    airway_calibre_modifier: float
    description: str


PHENOTYPES: Final[dict[str, Phenotype]] = {
    p.key: p
    for p in (
        Phenotype("healthy", "No respiratory condition", 1.00, 1.00, 1.00,
                  "Reference adult."),
        Phenotype("mild_asthma", "Mild / intermittent asthma", 1.45, 0.80, 0.92,
                  "Airway hyper-responsiveness amplifies the response to a given dose."),
        Phenotype("moderate_asthma", "Moderate-severe asthma", 2.10, 0.65, 0.85,
                  "Narrowed airways increase central deposition and impair clearance."),
        Phenotype("copd", "COPD", 2.40, 0.50, 0.80,
                  "Mucociliary dysfunction roughly halves bronchial clearance rates."),
        Phenotype("allergic_rhinitis", "Allergic rhinitis", 1.20, 0.90, 0.96,
                  "Nasal congestion shifts breathing towards the oral route."),
        Phenotype("smoker", "Current smoker", 1.80, 0.55, 0.90,
                  "Cigarette smoke paralyses cilia; clearance is markedly slowed."),
        Phenotype("ex_smoker", "Former smoker", 1.30, 0.85, 0.95,
                  "Partial recovery of ciliary function."),
        Phenotype("athlete", "Endurance athlete", 0.85, 1.15, 1.05,
                  "Better clearance, but far higher ventilation raises the dose."),
        Phenotype("child", "Child (under 12)", 1.60, 1.05, 0.70,
                  "Smaller airways, higher ventilation per kg, developing lungs."),
        Phenotype("elderly", "Over 65", 1.50, 0.75, 0.95,
                  "Reduced ciliary beat frequency and immune clearance."),
        Phenotype("pregnant", "Pregnant", 1.35, 1.00, 1.00,
                  "Elevated minute ventilation from the first trimester onwards."),
    )
}


# ---------------------------------------------------------------------------
# Source apportionment reference profiles
# ---------------------------------------------------------------------------
# Normalised multi-pollutant signatures used to seed the pollution
# fingerprinting model. Each vector is the expected *ratio pattern* between
# co-measured species for a dominant source, drawn from receptor-modelling
# literature (US EPA PMF 5.0 guidance; Hopke 2016 JAWMA; Pant & Harrison 2012
# for Indian urban sources).

SOURCE_PROFILES: Final[dict[str, dict[str, float]]] = {
    "traffic": {
        # High NO2, high CO, PM2.5/PM10 ratio ~0.7, low SO2, O3 titrated down.
        "pm2_5_frac": 0.70, "no2_index": 1.00, "co_index": 0.85,
        "so2_index": 0.15, "o3_index": 0.10,
    },
    "biomass_burning": {
        # Very high PM2.5 fraction, moderate CO, low NO2, low SO2.
        "pm2_5_frac": 0.85, "no2_index": 0.25, "co_index": 0.95,
        "so2_index": 0.20, "o3_index": 0.25,
    },
    "industrial": {
        # SO2 is the tracer; sulphate-rich secondary PM2.5.
        "pm2_5_frac": 0.65, "no2_index": 0.55, "co_index": 0.35,
        "so2_index": 1.00, "o3_index": 0.20,
    },
    "road_dust": {
        # Coarse-dominated: PM2.5/PM10 collapses.
        "pm2_5_frac": 0.28, "no2_index": 0.30, "co_index": 0.20,
        "so2_index": 0.15, "o3_index": 0.35,
    },
    "construction_dust": {
        "pm2_5_frac": 0.22, "no2_index": 0.25, "co_index": 0.15,
        "so2_index": 0.10, "o3_index": 0.35,
    },
    "secondary_photochemical": {
        # Sunny, low wind, aged air mass: ozone high, primary tracers low.
        "pm2_5_frac": 0.75, "no2_index": 0.30, "co_index": 0.25,
        "so2_index": 0.35, "o3_index": 1.00,
    },
}

SOURCE_LABELS: Final[dict[str, str]] = {
    "traffic": "Vehicular traffic",
    "biomass_burning": "Biomass / crop burning",
    "industrial": "Industrial combustion",
    "road_dust": "Road & resuspended dust",
    "construction_dust": "Construction dust",
    "secondary_photochemical": "Secondary photochemical aerosol",
}


# ---------------------------------------------------------------------------
# Oxidative potential - "not every microgram is equal"
# ---------------------------------------------------------------------------
# Mass-based metrics implicitly assume a microgram of crustal dust is as
# harmful as a microgram of diesel soot. The redox-activity literature says
# otherwise by close to an order of magnitude. Oxidative potential measured by
# the dithiothreitol assay (OP-DTT, nmol DTT consumed per minute per ug of PM)
# is the most widely reported intrinsic toxicity metric and is a better
# predictor of asthma and airway inflammation endpoints than PM2.5 mass alone.
#
# Sources: Bates et al. 2019, Environ. Sci. Technol. 53:4003-4019 (review);
# Fang et al. 2016, ACP 16:3865-3879 (source-resolved OP in the south-eastern
# US); Verma et al. 2015; Patel & Rastogi 2018 (Indian urban aerosol).

OXIDATIVE_POTENTIAL_DTT: Final[dict[str, float]] = {
    "traffic": 0.043,                 # brake/tyre wear metals + soot quinones
    "biomass_burning": 0.055,         # humic-like substances, highly redox active
    "industrial": 0.030,
    "road_dust": 0.011,
    "construction_dust": 0.008,       # largely crustal, low intrinsic toxicity
    "secondary_photochemical": 0.019,
}
#: Population-average OP-DTT used when the source mix is unknown.
DEFAULT_OXIDATIVE_POTENTIAL: Final[float] = 0.026

#: Fraction of deposited mass in each region that is presented to epithelial
#: cells long enough to exert redox stress. The alveolar region has no cilia,
#: so residence time - and therefore effective redox exposure per microgram -
#: is far higher than in the conducting airways.
REDOX_REGION_WEIGHT: Final[dict[str, float]] = {
    "extrathoracic": 0.05,
    "bronchial": 0.35,
    "bronchiolar": 0.70,
    "alveolar": 1.00,
}
