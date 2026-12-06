"""
Chronic Burden Index behaviour.

CBI must respond to what actually builds a retained alveolar burden (age,
long-term exposure, clearance) and must not be a constant set by phenotype.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pneuma.physiology.constants import PHENOTYPES
from pneuma.physiology.ventilation import Subject
from pneuma.twin.engine import DepositionInput, LungTwinEngine
from pneuma.twin.state import (
    CBI_REFERENCE_AGE_YEARS,
    CBI_REFERENCE_PM25,
    seed_lifetime_burden,
)


def _cbi(phenotype: str, age: float, lifetime_pm25: float, commute_hours: float = 0.0) -> float:
    subject = Subject(age_years=age, sex="male", height_m=1.74, weight_kg=68, phenotype=phenotype)
    engine = LungTwinEngine(subject, start_time=datetime.now(timezone.utc))
    seed_lifetime_burden(engine.state, age, lifetime_pm25, PHENOTYPES[phenotype].clearance_modifier)
    if commute_hours:
        days = commute_hours / 24.0
        engine.advance(DepositionInput(
            duration_days=days,
            regional_ug_per_day={"extrathoracic": 180.0 / days, "bronchial": 2.0 / days,
                                 "bronchiolar": 2.0 / days, "alveolar": 8.0 / days},
            source_mix={"traffic": 0.7, "road_dust": 0.3},
        ))
    return engine.metrics().chronic_burden_index


def test_benchmark_is_fifty():
    cbi = _cbi("healthy", CBI_REFERENCE_AGE_YEARS, CBI_REFERENCE_PM25)
    print("  benchmark CBI %.2f" % cbi)
    assert abs(cbi - 50.0) < 0.5, cbi


def test_exposure_drives_cbi():
    clean, vellore, delhi = (_cbi("healthy", 28, c) for c in (5.0, 39.5, 87.3))
    print("  healthy 28 y: WHO-level %.1f, 39.5 ug/m3 %.1f, 87.3 ug/m3 %.1f" % (clean, vellore, delhi))
    assert clean < 15 < vellore < delhi


def test_children_carry_less_than_adults():
    child, adult = _cbi("child", 10, 39.5), _cbi("healthy", 28, 39.5)
    print("  same air: child 10 y %.1f, adult 28 y %.1f" % (child, adult))
    assert child < adult - 5


def test_impaired_clearance_raises_cbi_and_commute_keeps_it_nonzero():
    healthy = _cbi("healthy", 28, 42.0, commute_hours=4)
    rhinitis = _cbi("allergic_rhinitis", 28, 42.0, commute_hours=4)
    asthma = _cbi("moderate_asthma", 28, 42.0, commute_hours=4)
    print("  after 4-h commute: healthy %.1f, rhinitis %.1f, moderate asthma %.1f" % (healthy, rhinitis, asthma))
    assert healthy > 20 and rhinitis > healthy and asthma > rhinitis


if __name__ == "__main__":
    for t in (test_benchmark_is_fifty, test_exposure_drives_cbi, test_children_carry_less_than_adults,
              test_impaired_clearance_raises_cbi_and_commute_keeps_it_nonzero):
        print(t.__name__)
        t()
        print("  PASS")
