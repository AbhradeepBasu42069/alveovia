"""
A learned surrogate for the mechanistic dose pipeline.

The physics engine - hygroscopic growth, extrathoracic capture, a multi-path
walk over 24 airway generations, a stiff nine-compartment clearance ODE - is
the source of truth, but it is not something you can call a hundred thousand
times inside an optimiser loop or on every slider drag in a browser.

So we sample it and fit a gradient-boosted emulator. This buys three things:

    speed        microseconds instead of milliseconds, which is what makes the
                 counterfactual explorer and the schedule optimiser interactive
    attribution  SHAP on a tree ensemble is exact and fast, so "why is today's
                 dose high" gets a principled decomposition rather than a
                 hand-written rule
    sensitivity  the emulator's partial dependence *is* the physics model's
                 sensitivity, and it can be read off directly

The surrogate is never the system of record. Every headline number the user
sees comes from the mechanistic engine; the surrogate drives exploration, and
its emulation error against held-out physics runs is reported honestly in the
model card.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..physiology.constants import ACTIVITIES, MICRO_ENVIRONMENTS, PHENOTYPES

__all__ = ["DoseSurrogate", "SURROGATE_FEATURES", "SURROGATE_TARGETS"]


SURROGATE_FEATURES: tuple[str, ...] = (
    "pm2_5",
    "pm10",
    "no2",
    "o3",
    "co",
    "so2",
    "met",
    "duration_min",
    "infiltration_pm25",
    "indoor_source_pm25",
    "proximity_factor",
    "is_outdoor",
    "relative_humidity",
    "temperature",
    "wind_speed",
    "boundary_layer_height",
    "age",
    "weight_kg",
    "height_m",
    "fitness",
    "sensitivity",
    "clearance_modifier",
    "airway_calibre",
    "oxidative_potential",
)

SURROGATE_TARGETS: tuple[str, ...] = (
    "deposited_total_ug",
    "deposited_alveolar_ug",
    "deposited_tracheobronchial_ug",
    "redox_dose",
    "minute_ventilation",
)

#: Human-readable names used in the explanation panel.
FEATURE_LABELS: dict[str, str] = {
    "pm2_5": "Ambient PM2.5",
    "pm10": "Ambient PM10",
    "no2": "Nitrogen dioxide",
    "o3": "Ozone",
    "co": "Carbon monoxide",
    "so2": "Sulphur dioxide",
    "met": "Physical exertion (MET)",
    "duration_min": "Time spent",
    "infiltration_pm25": "Indoor filtration",
    "indoor_source_pm25": "Indoor emission source",
    "proximity_factor": "Proximity to traffic",
    "is_outdoor": "Outdoors",
    "relative_humidity": "Humidity (particle growth)",
    "temperature": "Temperature",
    "wind_speed": "Wind speed",
    "boundary_layer_height": "Mixing-layer depth",
    "age": "Age",
    "weight_kg": "Body mass",
    "height_m": "Height",
    "fitness": "Cardiorespiratory fitness",
    "sensitivity": "Respiratory susceptibility",
    "clearance_modifier": "Mucociliary clearance capacity",
    "airway_calibre": "Airway calibre",
    "oxidative_potential": "Aerosol oxidative potential",
}


@dataclass
class SurrogateExplanation:
    prediction: float
    base_value: float
    contributions: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "prediction": self.prediction,
            "base_value": self.base_value,
            "contributions": self.contributions,
        }


class DoseSurrogate:
    """Gradient-boosted emulator of the mechanistic dose pipeline."""

    def __init__(self, random_state: int = 42):
        self.models: dict[str, object] = {}
        self.metrics: dict = {}
        self.random_state = random_state
        self._explainers: dict[str, object] = {}

    # ------------------------------------------------------------------

    def fit(self, samples: pd.DataFrame) -> "DoseSurrogate":
        import lightgbm as lgb
        from sklearn.metrics import mean_absolute_error, r2_score

        x = samples[list(SURROGATE_FEATURES)].to_numpy(dtype=np.float32)
        n = len(x)
        split = int(n * 0.85)

        self.metrics = {"n_samples": n, "targets": {}}
        for target in SURROGATE_TARGETS:
            if target not in samples.columns:
                continue
            y = samples[target].to_numpy(dtype=np.float64)
            # Dose is strictly positive and spans orders of magnitude, so the
            # emulator learns log-dose and we exponentiate on the way out.
            log_space = target.endswith("_ug") or target == "redox_dose"
            y_fit = np.log1p(np.clip(y, 0, None)) if log_space else y

            model = lgb.LGBMRegressor(
                n_estimators=900,
                learning_rate=0.035,
                num_leaves=64,
                min_child_samples=25,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                verbose=-1,
                random_state=self.random_state,
            )
            model.fit(x[:split], y_fit[:split])
            self.models[target] = (model, log_space)

            pred_fit = model.predict(x[split:])
            pred = np.expm1(pred_fit) if log_space else pred_fit
            actual = y[split:]
            self.metrics["targets"][target] = {
                "r2": float(r2_score(actual, pred)),
                "mae": float(mean_absolute_error(actual, pred)),
                "mean_actual": float(actual.mean()),
                "relative_mae_pct": float(
                    100.0 * mean_absolute_error(actual, pred) / max(abs(actual.mean()), 1e-9)
                ),
            }
        return self

    # ------------------------------------------------------------------

    def predict(self, features: dict | pd.DataFrame, target: str = "deposited_total_ug") -> np.ndarray:
        if target not in self.models:
            raise KeyError(f"surrogate has no model for {target!r}")
        model, log_space = self.models[target]
        frame = (
            pd.DataFrame([features]) if isinstance(features, dict) else features
        )
        x = frame.reindex(columns=list(SURROGATE_FEATURES), fill_value=0.0).to_numpy(
            dtype=np.float32
        )
        out = model.predict(x)
        return np.expm1(out) if log_space else out

    # ------------------------------------------------------------------

    def explain(
        self, features: dict, target: str = "deposited_total_ug", top_k: int = 10
    ) -> SurrogateExplanation:
        """
        Exact SHAP attribution for one prediction.

        TreeSHAP gives the unique additive decomposition satisfying local
        accuracy and consistency, so the contributions genuinely sum to the
        prediction rather than merely correlating with it.
        """
        import shap

        model, log_space = self.models[target]
        if target not in self._explainers:
            self._explainers[target] = shap.TreeExplainer(model)
        explainer = self._explainers[target]

        frame = pd.DataFrame([features]).reindex(
            columns=list(SURROGATE_FEATURES), fill_value=0.0
        )
        x = frame.to_numpy(dtype=np.float32)
        values = np.asarray(explainer.shap_values(x))[0]
        base = float(np.atleast_1d(explainer.expected_value)[0])

        raw_prediction = float(model.predict(x)[0])
        prediction = float(np.expm1(raw_prediction)) if log_space else raw_prediction

        # In log space the SHAP values are additive in log-dose. Convert each to
        # the multiplicative effect on the final number, which is what a reader
        # actually understands: "cycling multiplied your dose by 3.4".
        contributions = []
        for i, name in enumerate(SURROGATE_FEATURES):
            v = float(values[i])
            if abs(v) < 1e-9:
                continue
            entry = {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "value": float(frame.iloc[0][name]),
                "shap": v,
            }
            if log_space:
                entry["multiplier"] = float(np.exp(v))
                entry["percent_effect"] = float((np.exp(v) - 1.0) * 100.0)
            else:
                entry["percent_effect"] = float(
                    100.0 * v / max(abs(prediction), 1e-9)
                )
            contributions.append(entry)

        contributions.sort(key=lambda c: -abs(c["shap"]))
        return SurrogateExplanation(
            prediction=prediction,
            base_value=float(np.expm1(base)) if log_space else base,
            contributions=contributions[:top_k],
        )

    # ------------------------------------------------------------------

    def global_importance(self, target: str = "deposited_total_ug") -> list[dict]:
        model, _ = self.models[target]
        importance = np.asarray(model.feature_importances_, dtype=np.float64)
        total = importance.sum() or 1.0
        rows = [
            {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "importance": float(importance[i] / total),
            }
            for i, name in enumerate(SURROGATE_FEATURES)
        ]
        rows.sort(key=lambda r: -r["importance"])
        return rows

    # ------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        import joblib

        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, directory / "dose_surrogate.joblib")
        (directory / "dose_surrogate_metrics.json").write_text(
            json.dumps(self.metrics, indent=2)
        )

    @classmethod
    def load(cls, directory: Path) -> "DoseSurrogate":
        import joblib

        model = cls()
        model.models = joblib.load(directory / "dose_surrogate.joblib")
        metrics_path = directory / "dose_surrogate_metrics.json"
        if metrics_path.exists():
            model.metrics = json.loads(metrics_path.read_text())
        return model


# ---------------------------------------------------------------------------
# Sampling the physics engine
# ---------------------------------------------------------------------------

def generate_training_samples(n: int = 30000, seed: int = 7) -> pd.DataFrame:
    """
    Latin-hypercube-style sampling of the physics engine's input space.

    Concentrations are drawn lognormally, which is how ambient pollutant
    distributions actually look, and the activity/micro-environment pairs are
    drawn from realistic combinations rather than the full Cartesian product -
    nobody cycles inside a metro carriage.
    """
    from ..physiology.deposition import compute_deposition
    from ..physiology.ventilation import Subject, ventilation_for_activity
    from ..physiology.constants import (
        DEFAULT_OXIDATIVE_POTENTIAL,
        OXIDATIVE_POTENTIAL_DTT,
        POLLUTANTS,
        REDOX_REGION_WEIGHT,
    )

    rng = np.random.default_rng(seed)

    plausible_pairs: list[tuple[str, str]] = []
    for activity_key, activity in ACTIVITIES.items():
        for micro_key, micro in MICRO_ENVIRONMENTS.items():
            if activity.outdoor and micro_key not in ("outdoor",):
                continue
            if not activity.outdoor and micro_key == "outdoor" and activity_key not in (
                "standing", "sitting", "rest"
            ):
                continue
            if activity_key in ("drive",) and micro_key not in ("car_fresh", "car_recirc"):
                continue
            if activity_key == "bus" and micro_key != "bus":
                continue
            if activity_key == "metro" and micro_key not in (
                "metro_underground", "metro_surface"
            ):
                continue
            if activity_key == "gym" and micro_key not in ("gym", "outdoor"):
                continue
            if activity_key == "cooking" and micro_key not in ("kitchen_cooking", "home"):
                continue
            plausible_pairs.append((activity_key, micro_key))

    phenotype_keys = list(PHENOTYPES)
    source_keys = list(OXIDATIVE_POTENTIAL_DTT)
    rows: list[dict] = []

    # Cache deposition by its true determinants so the sampler is not
    # recomputing identical physics thousands of times.
    dep_cache: dict[tuple, object] = {}

    for _ in range(n):
        activity_key, micro_key = plausible_pairs[rng.integers(len(plausible_pairs))]
        micro = MICRO_ENVIRONMENTS[micro_key]
        activity = ACTIVITIES[activity_key]

        pm25 = float(np.clip(rng.lognormal(mean=3.2, sigma=0.95), 1.0, 600.0))
        fine_fraction = float(np.clip(rng.normal(0.58, 0.15), 0.2, 0.92))
        pm10 = pm25 / fine_fraction
        no2 = float(np.clip(rng.lognormal(2.9, 0.75), 1.0, 300.0))
        o3 = float(np.clip(rng.lognormal(3.6, 0.7), 1.0, 320.0))
        co = float(np.clip(rng.lognormal(6.3, 0.8), 80.0, 20000.0))
        so2 = float(np.clip(rng.lognormal(1.9, 0.9), 0.3, 200.0))

        humidity = float(np.clip(rng.beta(3, 2), 0.15, 0.95))
        temperature = float(rng.normal(22, 10))
        wind = float(np.clip(rng.gamma(2.0, 1.4), 0.2, 18.0))
        blh = float(np.clip(rng.lognormal(6.4, 0.6), 60.0, 3500.0))

        age = float(np.clip(rng.normal(35, 16), 8, 85))
        weight = float(np.clip(rng.normal(68, 14), 25, 130))
        height = float(np.clip(rng.normal(1.68, 0.10), 1.20, 2.05))
        fitness = float(np.clip(rng.beta(2.2, 2.2), 0.0, 1.0))
        sex = "male" if rng.random() < 0.5 else "female"
        phenotype = phenotype_keys[rng.integers(len(phenotype_keys))]
        source = source_keys[rng.integers(len(source_keys))]
        duration = float(np.clip(rng.gamma(2.0, 18.0), 3.0, 240.0))

        subject = Subject(
            age_years=age, sex=sex, height_m=height, weight_kg=weight,
            phenotype=phenotype, fitness=fitness,
        )
        ventilation = ventilation_for_activity(activity_key, subject)

        breathed_pm25 = pm25 * micro.factors.get("pm2_5", 1.0) + micro.indoor_source.get("pm2_5", 0.0)
        breathed_pm10 = pm10 * micro.factors.get("pm10", 1.0) + micro.indoor_source.get("pm10", 0.0)
        if activity.outdoor and micro_key == "outdoor":
            breathed_pm25 *= activity.proximity_factor
            breathed_pm10 *= activity.proximity_factor

        air_m3 = ventilation.minute_ventilation_l_min * duration / 1000.0

        key = (
            round(humidity, 1), activity_key, phenotype, source,
            round(age / 10), round(weight / 10), round(height, 1), round(fitness, 1), sex,
        )
        cached = dep_cache.get(key)
        if cached is None:
            dep_fine = compute_deposition(
                POLLUTANTS["pm2_5"].median_diameter_um, POLLUTANTS["pm2_5"].gsd,
                ventilation, subject, source, humidity, n_size_bins=12, n_parcels=10,
            )
            dep_coarse = compute_deposition(
                POLLUTANTS["pm10"].median_diameter_um, POLLUTANTS["pm10"].gsd,
                ventilation, subject, source, humidity, n_size_bins=12, n_parcels=10,
            )
            dep_cache[key] = (dep_fine, dep_coarse)
        else:
            dep_fine, dep_coarse = cached

        coarse_mass = max(0.0, breathed_pm10 - breathed_pm25) * air_m3
        fine_mass = breathed_pm25 * air_m3

        regional = {}
        for region in ("extrathoracic", "bronchial", "bronchiolar", "alveolar"):
            regional[region] = (
                fine_mass * dep_fine.regional.get(region, 0.0)
                + coarse_mass * dep_coarse.regional.get(region, 0.0)
            )

        total = sum(regional.values())
        op = OXIDATIVE_POTENTIAL_DTT.get(source, DEFAULT_OXIDATIVE_POTENTIAL)
        redox = op * sum(
            REDOX_REGION_WEIGHT.get(r, 0.5) * m for r, m in regional.items()
        )

        rows.append(
            {
                "pm2_5": pm25, "pm10": pm10, "no2": no2, "o3": o3, "co": co, "so2": so2,
                "met": ventilation.met,
                "duration_min": duration,
                "infiltration_pm25": micro.factors.get("pm2_5", 1.0),
                "indoor_source_pm25": micro.indoor_source.get("pm2_5", 0.0),
                "proximity_factor": activity.proximity_factor if activity.outdoor else 1.0,
                "is_outdoor": 1.0 if micro_key == "outdoor" else 0.0,
                "relative_humidity": humidity,
                "temperature": temperature,
                "wind_speed": wind,
                "boundary_layer_height": blh,
                "age": age, "weight_kg": weight, "height_m": height, "fitness": fitness,
                "sensitivity": PHENOTYPES[phenotype].sensitivity,
                "clearance_modifier": PHENOTYPES[phenotype].clearance_modifier,
                "airway_calibre": PHENOTYPES[phenotype].airway_calibre_modifier,
                "oxidative_potential": op,
                "deposited_total_ug": total,
                "deposited_alveolar_ug": regional["alveolar"],
                "deposited_tracheobronchial_ug": regional["bronchial"] + regional["bronchiolar"],
                "redox_dose": redox,
                "minute_ventilation": ventilation.minute_ventilation_l_min,
                "activity": activity_key,
                "micro_environment": micro_key,
                "phenotype": phenotype,
                "source": source,
            }
        )

    return pd.DataFrame(rows)
