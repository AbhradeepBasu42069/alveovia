"""Pydantic schemas for the ALVEOVIA API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


class SubjectIn(BaseModel):
    age_years: float = 30.0
    sex: str = "male"
    height_m: float = 1.72
    weight_kg: float = 70.0
    phenotype: str = "healthy"
    fitness: float = 0.5
    nasal_breather: bool = True



class TwinDayIn(BaseModel):
    """One day of routed deposition (ug by ICRP region) and an optional home FEV1 reading."""
    regional_ug: dict[str, float]
    source_mix: dict[str, float] = {"traffic": 0.6, "secondary_photochemical": 0.4}
    fev1_ml: float | None = None


class AssimilateRequest(BaseModel):
    subject: SubjectIn
    days: list[TwinDayIn]
    lifetime_pm25: float | None = None
    sigma_ml: float = 100.0
    n_members: int = 40
    seed: int = 0

class PlaceIn(BaseModel):
    key: str
    label: str
    latitude: float
    longitude: float
    micro_environment: str = "home"


class AnchorIn(BaseModel):
    place_key: str
    start: str  # HH:MM
    end: str
    activity: str = "office"
    day_type: str = "any"
    micro_environment: str | None = None
    label: str = ""


class CommuteIn(BaseModel):
    origin_key: str
    destination_key: str
    start: str
    mode: str = "drive"
    duration_minutes: float | None = None
    day_type: str = "weekday"
    label: str = ""


class RoutineIn(BaseModel):
    name: str = "My routine"
    places: list[PlaceIn]
    anchors: list[AnchorIn] = Field(default_factory=list)
    commutes: list[CommuteIn] = Field(default_factory=list)
    timezone_offset_minutes: int = 330


class WaypointIn(BaseModel):
    latitude: float
    longitude: float
    label: str = ""


class RoutePreviewRequest(BaseModel):
    waypoints: list[WaypointIn]
    vehicle: str = "two_wheeler"


class RouteSimulateRequest(BaseModel):
    waypoints: list[WaypointIn]
    subject: SubjectIn
    vehicle: str = "two_wheeler"
    label: str = "Commute"
    find_alternative: bool = True


class ForecastHealthRequest(BaseModel):
    waypoints: list[WaypointIn]
    subject: SubjectIn
    vehicle: str = "two_wheeler"
    horizons: list[int] = Field(default_factory=lambda: [3, 5])


class NotificationRequest(BaseModel):
    waypoints: list[WaypointIn] = Field(default_factory=list)
    vehicle: str = "two_wheeler"


class VehicleModeOut(BaseModel):
    key: str
    label: str
    icon: str


class RouteSimulateResponse(BaseModel):
    metrics: TwinMetricsOut
    exposure: dict[str, Any]
    attribution: dict[str, Any]
    counterfactuals: list[dict[str, Any]]
    route: dict[str, Any]
    alternative_route: dict[str, Any] | None
    recommendation: str
    route_pollution: list[dict[str, Any]]
    timeline: list[dict[str, Any]]
    state_history: list[dict[str, Any]]
    geo: dict[str, Any] | None = None
    vellore: dict[str, Any] | None = None  # deprecated alias of geo
    data_disclaimer: str | None = None


class SimulateRequest(BaseModel):
    subject: SubjectIn
    routine_key: str | None = None
    routine: RoutineIn | None = None
    day: date | None = None
    latitude: float = 28.6139
    longitude: float = 77.2090
    seed_lifetime_burden: bool = True
    lifetime_mean_pm25: float = 45.0


class TwinMetricsOut(BaseModel):
    lung_burden_index: float
    chronic_burden_index: float
    respiratory_risk_index: float
    alveolar_burden_ug: float
    tracheobronchial_burden_ug: float
    total_retained_ug: float
    deposited_today_ug: float
    inhaled_today_ug: float
    inflammation: float
    antioxidant_reserve: float
    oxidative_stress: float
    pulmonary_age_delta_years: float
    fev1_predicted_ml: float
    fev1_estimated_ml: float
    excess_risk: dict[str, float]
    regional_burden_ug: dict[str, float]
    per_generation_burden_ug: list[float]
    clearance_half_life_days: float


class SimulateResponse(BaseModel):
    metrics: TwinMetricsOut
    exposure: dict[str, Any]
    attribution: dict[str, Any]
    counterfactuals: list[dict[str, Any]]
    optimization: dict[str, Any]
    timeline: list[dict[str, Any]]
    state_history: list[dict[str, Any]]


class HealthOut(BaseModel):
    status: str
    version: str
    models_loaded: dict[str, bool]


class DemoRoutineOut(BaseModel):
    key: str
    name: str
    description: str


class PhenotypeOut(BaseModel):
    key: str
    label: str
    description: str


class ActivityOut(BaseModel):
    key: str
    label: str
    met: float
    outdoor: bool


class AirQualityOut(BaseModel):
    latitude: float
    longitude: float
    timestamp: datetime
    concentrations: dict[str, float]
    hyperlocal: dict[str, Any]
    stability_class: str
    stability_label: str
