"""Application configuration. Everything has a working default: no keys needed."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PNEUMA_", env_file=".env", extra="ignore"
    )

    app_name: str = "ALVEOVIA - Digital Lung Twin"
    version: str = "1.0.0"
    debug: bool = True

    # --- storage -----------------------------------------------------------
    data_dir: Path = BACKEND_ROOT / "data"
    model_dir: Path = BACKEND_ROOT / "artifacts"
    database_url: str = ""

    # --- upstream services (all free, all key-less) ------------------------
    open_meteo_air_url: str = "https://air-quality-api.open-meteo.com/v1/air-quality"
    open_meteo_weather_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    open_meteo_historical_forecast_url: str = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    osrm_url: str = "https://router.project-osrm.org"
    osrm_foot_url: str = "https://routing.openstreetmap.de/routed-foot"
    overpass_url: str = "https://overpass-api.de/api/interpreter"
    nominatim_url: str = "https://nominatim.openstreetmap.org"
    user_agent: str = "ALVEOVIA-DigitalLungTwin/1.0 (academic research project)"

    tomtom_api_key: str = ""
    firms_map_key: str = ""

    http_timeout_seconds: float = 30.0

    # --- cache TTLs --------------------------------------------------------
    ttl_air_quality: float = 30 * 60
    ttl_weather: float = 30 * 60
    ttl_archive: float = 7 * 24 * 3600
    ttl_osm: float = 30 * 24 * 3600
    ttl_route: float = 7 * 24 * 3600
    ttl_geocode: float = 30 * 24 * 3600

    # --- modelling ---------------------------------------------------------
    #: Time resolution of the exposure walk, minutes.
    exposure_step_minutes: int = 10
    #: Number of points sampled along a commute polyline.
    route_sample_points: int = 24

    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ]

    @property
    def cache_path(self) -> Path:
        return self.data_dir / "cache" / "upstream.sqlite"

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        db = self.data_dir / "pneuma.sqlite"
        db.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db.as_posix()}"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.model_dir.mkdir(parents=True, exist_ok=True)
