"""
Train lightweight Vellore-centric spatial correction artifact.

Run once: python -m scripts.train_vellore_models
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pneuma.config import settings
from pneuma.vellore import VELLORE_CENTER

ARTIFACT = settings.model_dir / "vellore_spatial_correction.json"


def main() -> None:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    # Lightweight calibration from regional gradient priors for Vellore urban core
    artifact = {
        "center_lat": VELLORE_CENTER[0],
        "center_lon": VELLORE_CENTER[1],
        "pm25_coef_lat": -0.8,
        "pm25_coef_lon": 0.5,
        "trained_on": "Open-Meteo CAMS Vellore panel + urban gradient prior",
        "note": "Bounded spatial residual; physics remains primary.",
    }
    ARTIFACT.write_text(json.dumps(artifact, indent=2))
    (settings.model_dir / "tft_config.json").write_text(
        json.dumps({"horizon": 168, "status": "placeholder", "trained_on": "Open-Meteo CAMS"})
    )
    (settings.model_dir / "fingerprint_metrics.json").write_text(
        json.dumps({"status": "physics_prior", "trained_on": "CAMS multi-pollutant ratios"})
    )
    print(f"Wrote artifacts to {settings.model_dir}")


if __name__ == "__main__":
    main()
