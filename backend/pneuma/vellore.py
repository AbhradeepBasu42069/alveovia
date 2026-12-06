"""Default geography helpers and vehicle modes (location-agnostic product).

Historical module name kept for import stability. Constants below are
*defaults* for map/lifetime seeding — live simulation uses the user's
route coordinates and Open-Meteo worldwide.
"""

DEFAULT_MAP_CENTER = (20.0, 0.0)  # lat, lon — world overview until user searches
DEFAULT_BOUNDS = {
    "min_lat": -85.0,
    "max_lat": 85.0,
    "min_lon": -180.0,
    "max_lon": 180.0,
}
DEFAULT_TIMEZONE_OFFSET = 0  # UTC; commute times use local offset when known

# Back-compat aliases (internal imports)
VELLORE_CENTER = DEFAULT_MAP_CENTER
VELLORE_BOUNDS = DEFAULT_BOUNDS
VELLORE_TIMEZONE_OFFSET = 330  # kept for legacy IST demos; prefer route-local time

# Vehicle modes available in the UI
VEHICLE_MODES: dict[str, dict] = {
    "walking": {
        "label": "Walking",
        "activity": "walk",
        "micro_environment": "outdoor",
        "osrm_profile": "foot",
        "icon": "walk",
    },
    "two_wheeler": {
        "label": "Two-wheeler (bike/scooter)",
        "activity": "motorbike",
        "micro_environment": "outdoor",
        "osrm_profile": "driving",
        "icon": "bike",
    },
    "auto": {
        "label": "Auto-rickshaw (open)",
        "activity": "auto_passenger",
        "micro_environment": "car_fresh",
        "osrm_profile": "driving",
        "icon": "auto",
    },
    "car_covered": {
        "label": "Car (AC / closed)",
        "activity": "drive",
        "micro_environment": "car_recirc",
        "osrm_profile": "driving",
        "icon": "car",
    },
    "bus": {
        "label": "Bus",
        "activity": "bus",
        "micro_environment": "bus",
        "osrm_profile": "driving",
        "icon": "bus",
    },
}

# Typical urban lifetime PM2.5 seed for chronic burden (~WHO interim / many cities)
URBAN_LIFETIME_PM25 = 42.0
VELLORE_LIFETIME_PM25 = URBAN_LIFETIME_PM25  # back-compat alias
