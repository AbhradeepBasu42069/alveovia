"""
Physics-ML fusion orchestrator.

Physics hyperlocal downscaling is the source of truth; ML applies bounded
residual corrections when trained artifacts are present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..config import settings

__all__ = ["PhysicsMLEngine", "get_physics_ml_engine"]

_engine: "PhysicsMLEngine | None" = None


class PhysicsMLEngine:
  def __init__(self) -> None:
    self._spatial_model = None
    self._loaded = False
    self._load()

  def _load(self) -> None:
    artifact = settings.model_dir / "vellore_spatial_correction.json"
    if artifact.exists():
      try:
        data = json.loads(artifact.read_text())
        self._spatial_model = data
        self._loaded = True
      except Exception:
        pass

  @property
  def models_loaded(self) -> dict[str, bool]:
    return {
      "physics": True,
      "spatial_correction": self._loaded,
      "forecaster": (settings.model_dir / "tft_config.json").exists(),
      "fingerprint": (settings.model_dir / "fingerprint_metrics.json").exists(),
    }

  def apply_spatial_correction(
    self, concentrations: dict[str, float], point: tuple[float, float],
  ) -> dict[str, float]:
    """Bounded ±40% ML residual on PM2.5/PM10, inside its training domain only.

    The residual is a linear lat/lon gradient fitted around one city. Applied
    hundreds of kilometres away it extrapolates straight to its clip limits
    (e.g. x0.6 in Delhi), so outside the fitted box it is the identity.
    """
    if not self._spatial_model:
      return concentrations
    lat_off = point[0] - self._spatial_model.get("center_lat", 12.9165)
    lon_off = point[1] - self._spatial_model.get("center_lon", 79.1325)
    domain = float(self._spatial_model.get("domain_half_width_deg", 0.2))
    if abs(lat_off) > domain or abs(lon_off) > domain:
      return concentrations
    out = dict(concentrations)
    pm25_factor = 1.0 + self._spatial_model.get("pm25_coef_lat", 0) * lat_off
    pm25_factor += self._spatial_model.get("pm25_coef_lon", 0) * lon_off
    pm25_factor = float(np.clip(pm25_factor, 0.6, 1.4))
    out["pm2_5"] = out.get("pm2_5", 35) * pm25_factor
    out["pm10"] = out.get("pm10", 55) * pm25_factor
    return out


def get_physics_ml_engine() -> PhysicsMLEngine:
  global _engine
  if _engine is None:
    _engine = PhysicsMLEngine()
  return _engine
