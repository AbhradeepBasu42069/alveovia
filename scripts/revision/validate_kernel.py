"""Check the vectorised kernel against the scalar service code."""
import sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernel as K
from pneuma.data.vellore_roads import load_regional_networks
from pneuma.model_options import configure, SUBMITTED

nets = load_regional_networks()
rng = np.random.default_rng(1)
cases = {"delhi": (28.62, 77.21), "vellore": (12.93, 79.14)}
for opts in ({}, SUBMITTED):
    configure(**opts)
    for city, (la, lo) in cases.items():
        net = nets[city]
        pts = [(la + rng.uniform(-0.04, 0.04), lo + rng.uniform(-0.04, 0.04)) for _ in range(200)]
        for reg in ({"pm2_5": 48.0, "pm10": 90.0, "no2": 35.0, "o3": 40.0, "co": 600.0, "so2": 8.0,
                     "wind_speed_10m": 1.7, "wind_direction_10m": 300.0, "boundary_layer_height": 350.0,
                     "shortwave_radiation": 420.0, "cloud_cover": 20.0, "precipitation": 0.0,
                     "relative_humidity_2m": 70.0},
                    {"pm2_5": 22.0, "pm10": 40.0, "no2": 12.0, "o3": 20.0, "co": 300.0, "so2": 3.0,
                     "wind_speed_10m": 0.0, "wind_direction_10m": 90.0, "boundary_layer_height": 90.0,
                     "shortwave_radiation": 0.0, "cloud_cover": 80.0, "precipitation": 2.0,
                     "relative_humidity_2m": 92.0}):
            for when in (datetime(2026, 9, 15, 2, 30, tzinfo=timezone.utc), datetime(2026, 1, 10, 15, 0, tzinfo=timezone.utc)):
                t = time.time()
                err = K.validate(net, pts, reg, when, n_check=60)
                print(f"opts={'submitted' if opts else 'revised'} {city} u={reg['wind_speed_10m']} {when:%H} max rel err {err:.2e} ({time.time()-t:.1f}s)")
