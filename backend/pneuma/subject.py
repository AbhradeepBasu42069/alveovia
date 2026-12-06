"""Shared subject conversion — avoids importing the full service stack."""

from __future__ import annotations

from .physiology.ventilation import Subject
from .schemas.models import SubjectIn


def subject_from_schema(s: SubjectIn) -> Subject:
    return Subject(
        age_years=s.age_years,
        sex=s.sex,
        height_m=s.height_m,
        weight_kg=s.weight_kg,
        phenotype=s.phenotype,
        fitness=s.fitness,
        nasal_breather=s.nasal_breather,
    )
