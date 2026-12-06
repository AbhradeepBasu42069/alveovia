"""
Run-time switches for the model variants evaluated in the revised manuscript.

Every experiment in the paper runs through the same service code; these
options select between the submitted configuration and the revised one so
that each change can be reported with and without it.

Defaults are the revised configuration:
    * no hourly urban floor; CAMS PM is corrected with a monitor-fitted
      multiplicative bias model where one has been fitted (city boxes),
    * time-of-day traffic emission and congestion profiles,
    * bus trips include an access walk, a wait at the stop and an egress walk,
    * no respiratory protection unless requested.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

_DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass
class ModelOptions:
    #: Submitted model: hourly floors of 35/55 ug/m3 on PM2.5/PM10.
    urban_floor: bool = False
    #: Monitor-fitted CAMS bias correction (see data/cams_bias_correction.json).
    bias_correction: bool = True
    #: Diurnal traffic-activity profile on line-source emission strengths.
    traffic_profile: bool = True
    #: Time-of-day congestion multiplier on motorised travel times.
    congestion_profile: bool = True
    #: Access walk / wait / egress walk around a bus ride (minutes).
    bus_access_walk_min: float = 5.0
    bus_wait_min: float = 5.0
    bus_egress_walk_min: float = 5.0
    #: Fraction of PM penetrating respiratory protection (1 = none).
    mask_penetration: float = 1.0
    #: Roads summed per receptor within 600 m (0 = all). The submitted model
    #: kept the 40 nearest, which with residential streets included can drop
    #: an arterial a few hundred metres away.
    max_roads: int = 0
    #: Local time offset used for time-of-day profiles (IST).
    tz_offset_minutes: int = 330
    #: Scalar multipliers used by the sensitivity and uncertainty analyses.
    multipliers: dict[str, float] = field(default_factory=dict)

    def m(self, key: str) -> float:
        return float(self.multipliers.get(key, 1.0))


OPTIONS = ModelOptions()

#: Submitted configuration, for with/without comparisons.
SUBMITTED = dict(urban_floor=True, bias_correction=False, traffic_profile=False,
                 congestion_profile=False, bus_access_walk_min=0.0, bus_wait_min=0.0,
                 bus_egress_walk_min=0.0, max_roads=40)


def configure(**kw) -> ModelOptions:
    """Replace the global options (unspecified fields take their defaults)."""
    global OPTIONS
    new = ModelOptions(**kw)
    OPTIONS.__dict__.update(new.__dict__)
    return OPTIONS


# ---------------------------------------------------------------------------
# Time-of-day profiles
# ---------------------------------------------------------------------------
#: Hourly traffic volume (PCU) and mean speed (km/h) over Delhi road links,
#: all-day average of weekdays and weekends, digitised from Fig. 2 of
#: Biswal et al., Earth Syst. Sci. Data 15, 661-680 (2023), which used
#: counts at 72 locations (TRIPP, IIT Delhi). Hour index is local time (IST).
DELHI_HOURLY_PCU = (
    1050, 950, 850, 760, 810, 1000, 1380, 1960, 2580, 3060, 3300, 3380,
    3370, 3340, 3300, 3340, 3520, 3780, 3990, 3940, 3570, 3000, 2430, 2180,
)
DELHI_HOURLY_SPEED_KMH = (
    49.5, 50.2, 51.5, 51.5, 51.5, 51.0, 47.5, 40.0, 32.5, 27.5, 26.0, 26.0,
    26.5, 27.5, 28.8, 29.5, 28.3, 26.0, 24.0, 23.8, 25.0, 29.5, 35.0, 38.5,
)
_mean_pcu = sum(DELHI_HOURLY_PCU) / 24.0
#: Emission-activity multiplier (mean 1) applied to the line-source strengths.
TRAFFIC_PROFILE = tuple(v / _mean_pcu for v in DELHI_HOURLY_PCU)
#: Travel-time multiplier relative to free flow (night-time speed, 51.5 km/h).
CONGESTION_PROFILE = tuple(max(DELHI_HOURLY_SPEED_KMH) / v for v in DELHI_HOURLY_SPEED_KMH)


def local_hour(when: datetime) -> int:
    return int(((when + timedelta(minutes=OPTIONS.tz_offset_minutes)).hour) % 24)


def traffic_factor(when: datetime) -> float:
    if not OPTIONS.traffic_profile:
        return 1.0
    return TRAFFIC_PROFILE[local_hour(when)]


def congestion_factor(when: datetime) -> float:
    if not OPTIONS.congestion_profile:
        return 1.0
    return CONGESTION_PROFILE[local_hour(when)]


# ---------------------------------------------------------------------------
# Monitor-fitted bias correction of the regional CAMS field
# ---------------------------------------------------------------------------
_BIAS: dict | None = None


def _bias_model() -> dict:
    global _BIAS
    if _BIAS is None:
        path = _DATA / "cams_bias_correction.json"
        _BIAS = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"regions": []}
    return _BIAS


def reload_bias_model() -> None:
    global _BIAS
    _BIAS = None


def correct_regional(regional: dict[str, float], point: tuple[float, float]) -> dict[str, float]:
    """Apply the monitor-fitted correction to CAMS PM2.5/PM10 inside a fitted box.

    The correction is log-linear, ln(C_obs) = a + b ln(C_cams), fitted on
    hourly CPCB observations of a training period (see the revision script
    ``fit_bias_correction.py``). Outside the fitted boxes CAMS is returned
    unchanged.
    """
    if not OPTIONS.bias_correction:
        return regional
    for reg in _bias_model().get("regions", []):
        a, b, c, d = reg["bbox"]
        if a <= point[0] <= c and b <= point[1] <= d:
            out = dict(regional)
            for pol in ("pm2_5", "pm10"):
                coef = reg.get(pol)
                v = out.get(pol)
                if coef and v is not None and v > 0:
                    out[pol] = math.exp(coef["a"] + coef["b"] * math.log(max(v, 1.0)))
            return out
    return regional
