"""
Ensemble Kalman filter that keeps the lung twin tied to its physical counterpart.

A digital twin in the sense of Kritzinger et al. (2018) needs an automatic
data flow from the physical system back into the model. Here that flow is
home spirometry: each forced expiratory manoeuvre (FEV1, mL) is assimilated
into the twin's acute-response state (signal, inflammation, antioxidant
reserve) and into two subject parameters that cannot be read from a
questionnaire,

    theta  - inflammatory sensitivity (the phenotype multiplier), and
    b      - the subject's personal FEV1 offset from the reference equation.

The update is the stochastic (perturbed-observation) EnKF for joint state and
parameter estimation (Evensen, IEEE Control Syst. Mag. 29(3), 2009). The
observation operator is the twin's own FEV1 projection,

    FEV1 = FEV1_pred + b - dA * decline - 3 mL * inflammation,

where theta acts on the inflammation through the redox drive, so the personal offset absorbs between-subject scatter and theta is learned
from the day-to-day covariation of lung function with the deposited dose.

Minute ventilation can also be assimilated as an input: ``ventilation_from_heart_rate``
applies a subject-specific log-linear calibration ln VE = a + b HR, the form
used by Zuurbier et al. (Environ. Health 8:48, 2009); its coefficients must
come from the subject's own calibration and have no default.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

import numpy as np

from .engine import DepositionInput, LungTwinEngine
from .state import StateIndex

__all__ = ["EnsembleTwin", "assimilate_series", "ventilation_from_heart_rate"]

from .engine import ACUTE_FEV1_DECREMENT_ML_PER_AU  # noqa: E402,F401


def ventilation_from_heart_rate(heart_rate_bpm: float, a: float, b: float) -> float:
    """Minute ventilation (L/min) from heart rate with a subject's own calibration."""
    return float(math.exp(a + b * heart_rate_bpm))


@dataclass
class AnalysisRecord:
    day: float
    observed_ml: float
    forecast_mean_ml: float
    analysis_mean_ml: float
    theta_mean: float
    theta_sd: float
    inflammation_mean: float


class EnsembleTwin:
    """N twin engines with perturbed parameters, updated by the EnKF."""

    def __init__(self, template: LungTwinEngine, n_members: int = 40, theta_prior_mean: float = 1.0,
                 theta_prior_log_sd: float = 0.40, offset_prior_sd_ml: float = 400.0,
                 inflation: float = 1.02, param_inflation: float = 1.0, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.inflation = inflation
        self.param_inflation = param_inflation
        self.members: list[LungTwinEngine] = []
        self.theta = theta_prior_mean * np.exp(self.rng.normal(0.0, theta_prior_log_sd, n_members))
        self.offset = self.rng.normal(0.0, offset_prior_sd_ml, n_members)
        for k in range(n_members):
            m = copy.deepcopy(template)
            m.phenotype = replace(m.phenotype, sensitivity=float(self.theta[k]))
            self.members.append(m)
        self.records: list[AnalysisRecord] = []

    # ------------------------------------------------------------------
    def advance(self, deposition: DepositionInput) -> None:
        for m in self.members:
            m.advance(deposition)

    def _resp(self) -> np.ndarray:
        idx = [StateIndex.response_by_key[k] for k in ("signal", "inflammation", "antioxidant")]
        return np.array([[m.state.vector[i] for i in idx] for m in self.members])

    def _fev1(self) -> np.ndarray:
        out = []
        for m, b in zip(self.members, self.offset):
            met = m.metrics()
            out.append(met.fev1_estimated_ml + b)
        return np.array(out)

    def assimilate_fev1(self, observed_ml: float, sigma_ml: float, day: float = 0.0) -> AnalysisRecord:
        """Perturbed-observation EnKF update of [ln theta, offset, signal, inflammation, antioxidant]."""
        y = self._fev1()
        X = np.column_stack([np.log(self.theta), self.offset, self._resp()])
        xm = X.mean(0)
        infl = np.array([self.param_inflation] * 2 + [self.inflation] * 3)
        X = xm + infl * (X - xm)
        ym = y.mean()
        n = len(self.members)
        cxy = (X - xm).T @ (y - ym) / (n - 1)
        cyy = float(((y - ym) ** 2).sum() / (n - 1))
        gain = cxy / (cyy + sigma_ml ** 2)
        perturbed = observed_ml + self.rng.normal(0.0, sigma_ml, n)
        Xa = X + np.outer(perturbed - y, gain)
        self.theta = np.exp(np.clip(Xa[:, 0], math.log(0.2), math.log(6.0)))
        self.offset = Xa[:, 1]
        for k, m in enumerate(self.members):
            m.phenotype = replace(m.phenotype, sensitivity=float(self.theta[k]))
            m.state.vector[StateIndex.response_by_key["signal"]] = max(0.0, Xa[k, 2])
            m.state.vector[StateIndex.response_by_key["inflammation"]] = max(0.0, Xa[k, 3])
            m.state.vector[StateIndex.response_by_key["antioxidant"]] = float(np.clip(Xa[k, 4], 0.05, 1.0))
        rec = AnalysisRecord(day, observed_ml, float(ym), float(self._fev1().mean()), float(self.theta.mean()),
                             float(self.theta.std(ddof=1)), float(self._resp()[:, 1].mean()))
        self.records.append(rec)
        return rec


def assimilate_series(template: LungTwinEngine, days: list[tuple[DepositionInput, float | None]],
                      sigma_ml: float = 100.0, n_members: int = 40, seed: int = 0) -> dict:
    """Run the filter over a sequence of daily deposits with optional FEV1 readings.

    ``days`` holds one (deposition, fev1_ml or None) pair per day, the deposition
    being the routed trips of that day. The prior on theta is centred on the
    sensitivity of the template's declared phenotype.
    """
    ens = EnsembleTwin(template, n_members=n_members, theta_prior_mean=template.phenotype.sensitivity,
                       seed=seed)
    for d, (dep, fev1) in enumerate(days):
        ens.advance(dep)
        if fev1 is not None:
            ens.assimilate_fev1(float(fev1), sigma_ml, day=float(d))
    return {
        "theta_prior_mean": float(template.phenotype.sensitivity),
        "theta_mean": float(ens.theta.mean()),
        "theta_sd": float(ens.theta.std(ddof=1)),
        "offset_mean_ml": float(ens.offset.mean()),
        "fev1_forecast_ml": float(ens._fev1().mean()),
        "records": [r.__dict__ for r in ens.records],
    }
