"""
Pollution fingerprinting: what is this air actually made of?

Receptor modelling proper - EPA PMF, chemical mass balance - needs speciated
filter chemistry: elemental carbon, organic carbon, sulphate, nitrate, trace
metals. No public real-time API serves that. What every city *does* publish is
the criteria-pollutant vector (PM2.5, PM10, NO2, SO2, CO, O3) alongside
meteorology, and it turns out that carries a surprising amount of source
information once you look at the *ratios* rather than the levels:

    PM2.5 / PM10           fine-dominated combustion vs coarse mechanical dust
    NO2 / CO               fresh vehicle exhaust vs aged or non-traffic air
    SO2                    the only routine tracer for coal and heavy industry
    CO / PM2.5             smouldering biomass combustion runs very high here
    O3 with low NOx        photochemically aged, secondary-dominated air mass
    wind direction sector  where the air came from, resolved by sector

This module implements a two-stage receptor model over exactly those signals:

    Stage 1  Non-negative matrix factorisation of the concentration matrix,
             which is the same mathematics as PMF without the measurement
             uncertainty weighting. Produces k factor profiles and their hourly
             contributions, entirely unsupervised.
    Stage 2  Each learned factor is matched to a physical source by cosine
             similarity against literature source profiles, then a gradient
             boosted classifier is trained to map an *instantaneous* feature
             vector to factor contributions - so the whole thing runs in real
             time on a single hour of data without refitting.

A conditional bivariate probability function (CBPF) over wind speed and
direction is computed alongside, which is the standard diagnostic for locating
a source geographically from receptor data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..physiology.constants import SOURCE_LABELS, SOURCE_PROFILES

__all__ = [
    "FingerprintModel",
    "FingerprintResult",
    "compute_cbpf",
    "engineer_features",
]

FEATURE_COLUMNS: tuple[str, ...] = (
    "pm2_5",
    "pm10",
    "no2",
    "so2",
    "co",
    "o3",
    "fine_fraction",
    "coarse_ug",
    "no2_per_pm25",
    "co_per_pm25",
    "so2_per_pm25",
    "o3_per_no2",
    "ox",
    "wind_speed",
    "wind_sin",
    "wind_cos",
    "temperature",
    "humidity_proxy",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_rush_hour",
)

#: Species used to build the NMF input matrix. CO is scaled down because it is
#: reported in a unit two orders of magnitude larger and would otherwise
#: dominate the factorisation purely through its magnitude.
NMF_SPECIES: tuple[str, ...] = ("pm2_5", "coarse_ug", "no2", "so2", "co_scaled", "o3")


@dataclass
class FingerprintResult:
    """Source attribution for one observation."""

    contributions: dict[str, float]     # ug/m3 of PM2.5 by source
    shares: dict[str, float]            # normalised to 1
    dominant: str
    dominant_label: str
    confidence: float
    #: Which measured ratios drove the call, for the explanation panel.
    evidence: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "contributions": self.contributions,
            "shares": self.shares,
            "dominant": self.dominant,
            "dominant_label": self.dominant_label,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the ratio-based feature matrix.

    The engineered ratios matter far more than the raw levels: absolute
    concentration tells you how bad the air is, the ratios tell you what it is.
    """
    out = pd.DataFrame(index=df.index)
    eps = 1e-3

    pm25 = df.get("pm2_5", pd.Series(0.0, index=df.index)).clip(lower=0)
    pm10 = df.get("pm10", pm25).clip(lower=0)
    pm10 = pm10.where(pm10 >= pm25, pm25)
    no2 = df.get("no2", pd.Series(0.0, index=df.index)).clip(lower=0)
    so2 = df.get("so2", pd.Series(0.0, index=df.index)).clip(lower=0)
    co = df.get("co", pd.Series(0.0, index=df.index)).clip(lower=0)
    o3 = df.get("o3", pd.Series(0.0, index=df.index)).clip(lower=0)

    out["pm2_5"] = pm25
    out["pm10"] = pm10
    out["no2"] = no2
    out["so2"] = so2
    out["co"] = co
    out["o3"] = o3
    out["fine_fraction"] = pm25 / (pm10 + eps)
    out["coarse_ug"] = (pm10 - pm25).clip(lower=0)
    out["no2_per_pm25"] = no2 / (pm25 + eps)
    out["co_per_pm25"] = co / (pm25 + eps)
    out["so2_per_pm25"] = so2 / (pm25 + eps)
    out["o3_per_no2"] = o3 / (no2 + eps)
    # Ox = O3 + NO2 is conserved under NO titration, so it separates a genuine
    # photochemical air mass from one that merely lacks fresh NO.
    out["ox"] = o3 + no2

    wind_speed = df.get("wind_speed", pd.Series(2.0, index=df.index)).fillna(2.0)
    wind_dir = df.get("wind_direction", pd.Series(0.0, index=df.index)).fillna(0.0)
    out["wind_speed"] = wind_speed
    out["wind_sin"] = np.sin(np.radians(wind_dir))
    out["wind_cos"] = np.cos(np.radians(wind_dir))

    temperature = df.get("temperature", pd.Series(20.0, index=df.index)).fillna(20.0)
    out["temperature"] = temperature
    dew = df.get("dew_point", temperature - 8.0).fillna(temperature - 8.0)
    # Dew-point depression is a robust humidity proxy that survives missing RH.
    out["humidity_proxy"] = (temperature - dew).clip(lower=0)

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
    else:
        ts = pd.to_datetime(df.index)
    hour = ts.dt.hour.to_numpy()
    month = ts.dt.month.to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float).to_numpy()
    out["is_rush_hour"] = (
        ((hour >= 7) & (hour <= 10)) | ((hour >= 17) & (hour <= 20))
    ).astype(float)

    return out[list(FEATURE_COLUMNS)].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def compute_cbpf(
    wind_direction: np.ndarray,
    wind_speed: np.ndarray,
    concentration: np.ndarray,
    percentile: float = 75.0,
    n_sectors: int = 24,
    n_speed_bins: int = 6,
) -> dict:
    """
    Conditional bivariate probability function.

    For each (wind direction, wind speed) cell, the probability that the
    concentration exceeds a high percentile. Local sources light up at low wind
    speed in a narrow sector; regional transport lights up at high wind speed
    across a broad sector. It is the cheapest way to point at a source on a map
    using nothing but a receptor time series.

    Uria-Tellaetxe I. & Carslaw D.C. (2014), Environ. Model. Softw. 59:1-9.
    """
    valid = np.isfinite(wind_direction) & np.isfinite(wind_speed) & np.isfinite(concentration)
    wd, ws, c = wind_direction[valid], wind_speed[valid], concentration[valid]
    if c.size == 0:
        return {"sectors": [], "threshold": 0.0}

    threshold = float(np.percentile(c, percentile))
    sector_width = 360.0 / n_sectors
    speed_edges = np.linspace(0, max(np.percentile(ws, 98), 1.0), n_speed_bins + 1)

    cells = []
    for s in range(n_sectors):
        lo, hi = s * sector_width, (s + 1) * sector_width
        in_sector = (wd >= lo) & (wd < hi)
        for b in range(n_speed_bins):
            in_speed = (ws >= speed_edges[b]) & (ws < speed_edges[b + 1])
            sel = in_sector & in_speed
            n = int(sel.sum())
            if n < 5:
                continue
            cells.append(
                {
                    "direction": float(lo + sector_width / 2),
                    "speed_lo": float(speed_edges[b]),
                    "speed_hi": float(speed_edges[b + 1]),
                    "probability": float((c[sel] > threshold).mean()),
                    "mean": float(c[sel].mean()),
                    "n": n,
                }
            )
    return {"sectors": cells, "threshold": threshold, "percentile": percentile}


class FingerprintModel:
    """Two-stage receptor model: unsupervised NMF, then a supervised emulator."""

    def __init__(self, n_factors: int = 6, random_state: int = 42):
        self.n_factors = n_factors
        self.random_state = random_state
        self.nmf = None
        self.classifier = None
        self.factor_names: list[str] = []
        self.factor_profiles: np.ndarray | None = None
        self.species_scale: dict[str, float] = {}
        self.feature_columns: list[str] = list(FEATURE_COLUMNS)
        self.metrics: dict = {}

    # ------------------------------------------------------------------

    @staticmethod
    def _nmf_matrix(features: pd.DataFrame) -> pd.DataFrame:
        m = pd.DataFrame(index=features.index)
        m["pm2_5"] = features["pm2_5"]
        m["coarse_ug"] = features["coarse_ug"]
        m["no2"] = features["no2"]
        m["so2"] = features["so2"]
        m["co_scaled"] = features["co"] / 100.0
        m["o3"] = features["o3"]
        return m.clip(lower=0.0)

    def _match_factor_to_source(self, profile: np.ndarray, species: list[str]) -> tuple[str, float]:
        """
        Assign a physical name to a learned factor by cosine similarity against
        literature source profiles. The alternative - a human eyeballing the
        loadings - is what receptor modellers actually do, so this simply
        automates a standard and otherwise subjective step.
        """
        lookup = dict(zip(species, profile))
        total_pm = lookup.get("pm2_5", 0.0) + lookup.get("coarse_ug", 0.0)
        observed = np.array(
            [
                lookup.get("pm2_5", 0.0) / max(total_pm, 1e-6),
                lookup.get("no2", 0.0),
                lookup.get("co_scaled", 0.0),
                lookup.get("so2", 0.0),
                lookup.get("o3", 0.0),
            ]
        )
        # Normalise the tracer block so magnitudes are comparable.
        tracer = observed[1:]
        if tracer.max() > 0:
            tracer = tracer / tracer.max()
        observed = np.concatenate([[observed[0]], tracer])

        best_name, best_score = "traffic", -1.0
        for name, ref in SOURCE_PROFILES.items():
            reference = np.array(
                [
                    ref["pm2_5_frac"], ref["no2_index"], ref["co_index"],
                    ref["so2_index"], ref["o3_index"],
                ]
            )
            denom = np.linalg.norm(observed) * np.linalg.norm(reference)
            score = float(observed @ reference / denom) if denom > 0 else 0.0
            if score > best_score:
                best_name, best_score = name, score
        return best_name, best_score

    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "FingerprintModel":
        from sklearn.decomposition import NMF
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.metrics import r2_score
        import lightgbm as lgb

        features = engineer_features(df)
        matrix = self._nmf_matrix(features)
        species = list(matrix.columns)

        # Scale each species to unit interquartile range so the factorisation
        # is driven by covariance structure rather than by units.
        scale = {}
        scaled = matrix.copy()
        for col in species:
            iqr = float(matrix[col].quantile(0.75) - matrix[col].quantile(0.25))
            s = iqr if iqr > 1e-6 else float(matrix[col].std() or 1.0)
            scale[col] = max(s, 1e-6)
            scaled[col] = matrix[col] / scale[col]
        self.species_scale = scale

        valid = scaled.notna().all(axis=1) & (scaled.sum(axis=1) > 0)
        x = scaled[valid].to_numpy(dtype=np.float64)

        self.nmf = NMF(
            n_components=self.n_factors,
            init="nndsvda",
            max_iter=600,
            random_state=self.random_state,
            l1_ratio=0.15,
            alpha_W=1e-4,
        )
        contributions = self.nmf.fit_transform(x)      # (n_samples, k)
        self.factor_profiles = self.nmf.components_    # (k, n_species)

        # Name each factor, keeping names unique.
        names, used = [], set()
        for i in range(self.n_factors):
            name, score = self._match_factor_to_source(self.factor_profiles[i], species)
            base = name
            suffix = 2
            while name in used:
                name = f"{base}_{suffix}"
                suffix += 1
            used.add(name)
            names.append(name)
        self.factor_names = names

        # Convert factor contributions to PM2.5 mass so the numbers are
        # physically interpretable rather than arbitrary factor units.
        pm25_index = species.index("pm2_5")
        pm25_loading = self.factor_profiles[:, pm25_index] * scale["pm2_5"]
        mass = contributions * pm25_loading[None, :]
        observed_pm25 = matrix.loc[valid, "pm2_5"].to_numpy()
        total = mass.sum(axis=1)
        renorm = np.divide(
            observed_pm25, np.maximum(total, 1e-6),
            out=np.ones_like(observed_pm25), where=total > 1e-6,
        )
        mass = mass * renorm[:, None]

        # Stage 2: learn the instantaneous map from features to contributions.
        x_feat = features[valid].to_numpy(dtype=np.float32)
        split = int(len(x_feat) * 0.8)
        base = lgb.LGBMRegressor(
            n_estimators=420, learning_rate=0.05, num_leaves=48,
            min_child_samples=40, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.85, reg_lambda=1.0, verbose=-1,
            random_state=self.random_state,
        )
        self.classifier = MultiOutputRegressor(base)
        self.classifier.fit(x_feat[:split], mass[:split])

        predicted = np.clip(self.classifier.predict(x_feat[split:]), 0, None)
        self.metrics = {
            "n_samples": int(len(x_feat)),
            "n_factors": self.n_factors,
            "factor_names": self.factor_names,
            "nmf_reconstruction_error": float(self.nmf.reconstruction_err_),
            "explained_variance_pm25": float(
                1.0
                - np.var(observed_pm25 - mass.sum(axis=1)) / max(np.var(observed_pm25), 1e-9)
            ),
            "emulator_r2_per_factor": {
                self.factor_names[i]: float(r2_score(mass[split:, i], predicted[:, i]))
                for i in range(self.n_factors)
            },
            "mean_contribution_ug": {
                self.factor_names[i]: float(mass[:, i].mean())
                for i in range(self.n_factors)
            },
            "factor_profiles": {
                self.factor_names[i]: {
                    species[j]: float(self.factor_profiles[i, j])
                    for j in range(len(species))
                }
                for i in range(self.n_factors)
            },
        }
        return self

    # ------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> list[FingerprintResult]:
        if self.classifier is None:
            raise RuntimeError("FingerprintModel has not been fitted or loaded")
        features = engineer_features(df)
        x = features.to_numpy(dtype=np.float32)
        mass = np.clip(self.classifier.predict(x), 0.0, None)

        results: list[FingerprintResult] = []
        for row_index in range(mass.shape[0]):
            row = mass[row_index]
            total = float(row.sum())
            contributions = {
                self._canonical(self.factor_names[i]): float(row[i])
                for i in range(len(self.factor_names))
            }
            merged: dict[str, float] = {}
            for k, v in contributions.items():
                merged[k] = merged.get(k, 0.0) + v
            shares = (
                {k: v / total for k, v in merged.items()}
                if total > 1e-9
                else {k: 1.0 / len(merged) for k in merged}
            )
            dominant = max(shares, key=shares.get)
            ordered = sorted(shares.values(), reverse=True)
            confidence = float(ordered[0] - (ordered[1] if len(ordered) > 1 else 0.0))
            results.append(
                FingerprintResult(
                    contributions=merged,
                    shares=shares,
                    dominant=dominant,
                    dominant_label=SOURCE_LABELS.get(dominant, dominant),
                    confidence=confidence,
                    evidence=self._evidence(features.iloc[row_index], dominant),
                )
            )
        return results

    @staticmethod
    def _canonical(factor_name: str) -> str:
        return factor_name.split("_")[0] if factor_name[-1].isdigit() else factor_name

    @staticmethod
    def _evidence(row: pd.Series, dominant: str) -> list[dict]:
        """Human-readable justification for the attribution."""
        items: list[dict] = []
        fine = float(row["fine_fraction"])
        items.append(
            {
                "metric": "PM2.5 / PM10 ratio",
                "value": round(fine, 2),
                "reading": (
                    "fine-dominated, consistent with combustion"
                    if fine > 0.6
                    else "coarse-dominated, consistent with mechanical dust"
                    if fine < 0.4
                    else "mixed fine and coarse"
                ),
            }
        )
        items.append(
            {
                "metric": "NO2 / PM2.5",
                "value": round(float(row["no2_per_pm25"]), 2),
                "reading": (
                    "high - fresh vehicle exhaust nearby"
                    if row["no2_per_pm25"] > 0.9
                    else "low - the particles did not come from local traffic"
                ),
            }
        )
        items.append(
            {
                "metric": "SO2",
                "value": round(float(row["so2"]), 1),
                "reading": (
                    "elevated - coal or heavy industry in the air mass"
                    if row["so2"] > 20
                    else "background"
                ),
            }
        )
        items.append(
            {
                "metric": "CO / PM2.5",
                "value": round(float(row["co_per_pm25"]), 1),
                "reading": (
                    "high - smouldering biomass combustion signature"
                    if row["co_per_pm25"] > 22
                    else "typical of flaming or vehicular combustion"
                ),
            }
        )
        return items

    # ------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        import joblib

        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "nmf": self.nmf,
                "classifier": self.classifier,
                "factor_names": self.factor_names,
                "factor_profiles": self.factor_profiles,
                "species_scale": self.species_scale,
                "n_factors": self.n_factors,
            },
            directory / "fingerprint.joblib",
        )
        (directory / "fingerprint_metrics.json").write_text(
            json.dumps(self.metrics, indent=2)
        )

    @classmethod
    def load(cls, directory: Path) -> "FingerprintModel":
        import joblib

        blob = joblib.load(directory / "fingerprint.joblib")
        model = cls(n_factors=blob["n_factors"])
        model.nmf = blob["nmf"]
        model.classifier = blob["classifier"]
        model.factor_names = blob["factor_names"]
        model.factor_profiles = blob["factor_profiles"]
        model.species_scale = blob["species_scale"]
        metrics_path = directory / "fingerprint_metrics.json"
        if metrics_path.exists():
            model.metrics = json.loads(metrics_path.read_text())
        return model
