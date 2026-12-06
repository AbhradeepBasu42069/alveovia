"""
Validation of the physiological core against published reference values.

These are not smoke tests. Each one pins a number that appears in the
literature, so if a refactor quietly breaks the dosimetry the failure says
which piece of physics stopped being true.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pneuma.physiology.aerosol import (  # noqa: E402
    cunningham_slip,
    diffusion_coefficient,
    hygroscopic_growth_factor,
    settling_velocity,
)
from pneuma.physiology.constants import (  # noqa: E402
    LAST_CONDUCTING_GENERATION,
    WEIBEL_TOTAL_AREA_M2,
    WEIBEL_VOLUME_M3,
)
from pneuma.physiology.deposition import (  # noqa: E402
    compute_deposition,
    icrp66_regional_fractions,
)
from pneuma.physiology.ventilation import Subject, ventilation_for_activity  # noqa: E402


def approx(a, b, rel=0.15):
    return abs(a - b) <= rel * abs(b)


def test_cunningham_slip():
    """C_c ~ 1 for coarse particles, ~22 at 10 nm (Hinds Table 3.1)."""
    assert approx(float(cunningham_slip(10e-6)), 1.016, rel=0.02)
    assert approx(float(cunningham_slip(1e-6)), 1.166, rel=0.05)
    assert approx(float(cunningham_slip(0.01e-6)), 22.7, rel=0.15)
    print("  slip correction: 10 um -> %.3f, 1 um -> %.3f, 10 nm -> %.1f" % (
        cunningham_slip(10e-6), cunningham_slip(1e-6), cunningham_slip(0.01e-6)
    ))


def test_settling_velocity():
    """A 10 um unit-density sphere settles at ~3.0 mm/s (Hinds Table 3.2)."""
    v = float(settling_velocity(10e-6, density=1000.0))
    assert approx(v, 3.06e-3, rel=0.10), v
    v1 = float(settling_velocity(1e-6, density=1000.0))
    assert approx(v1, 3.5e-5, rel=0.15), v1
    print("  settling: 10 um -> %.2f mm/s, 1 um -> %.1f um/s" % (v * 1000, v1 * 1e6))


def test_diffusion_coefficient():
    """D(10 nm) ~ 5.2e-8 m2/s; D(1 um) ~ 2.7e-11 m2/s (Hinds Table 7.1)."""
    d_small = float(diffusion_coefficient(0.01e-6))
    d_large = float(diffusion_coefficient(1e-6))
    assert approx(d_small, 5.4e-8, rel=0.20), d_small
    assert approx(d_large, 2.8e-11, rel=0.25), d_large
    print("  diffusion: 10 nm -> %.2e, 1 um -> %.2e m2/s" % (d_small, d_large))


def test_weibel_geometry():
    """Anatomical dead space ~150 mL; respiratory-zone lumen exceeds it.

    The tabulated Weibel volumes are cylindrical airway lumens. They exclude
    the alveolar airspace, so their sum (about 1.6 L) is not a total lung
    volume; the submitted test compared it with 3-6 L, which was a wrong
    expectation rather than a geometry error.
    """
    dead_space_ml = float(WEIBEL_VOLUME_M3[: LAST_CONDUCTING_GENERATION + 1].sum() * 1e6)
    total_ml = float(WEIBEL_VOLUME_M3.sum() * 1e6)
    assert 130 < dead_space_ml < 200, dead_space_ml
    assert total_ml > 5 * dead_space_ml, total_ml
    # The trumpet: total cross-section explodes distally.
    assert WEIBEL_TOTAL_AREA_M2[23] / WEIBEL_TOTAL_AREA_M2[0] > 1000
    print("  dead space %.0f mL, total airway volume %.0f mL, area ratio %.0fx" % (
        dead_space_ml, total_ml, WEIBEL_TOTAL_AREA_M2[23] / WEIBEL_TOTAL_AREA_M2[0]
    ))


def test_icrp_curve_fits():
    """Spot-check the published ICRP-66 regional deposition fractions."""
    r = icrp66_regional_fractions(np.array([0.02, 1.0, 5.0, 10.0]))
    # 20 nm: alveolar deposition peaks near 0.5
    assert 0.40 < r["alveolar"][0] < 0.58, r["alveolar"][0]
    # 1 um: the penetration window, alveolar ~0.12
    assert 0.08 < r["alveolar"][1] < 0.18, r["alveolar"][1]
    # 10 um: the nose is an excellent coarse filter
    assert r["head"][3] > 0.7, r["head"][3]
    print("  ICRP alveolar: 20 nm %.2f, 1 um %.2f | head at 10 um %.2f" % (
        r["alveolar"][0], r["alveolar"][1], r["head"][3]
    ))


def test_ventilation_scaling():
    """Resting ~7 L/min; hard cycling near 50-70 L/min for a 70 kg adult."""
    s = Subject(age_years=30, sex="male", height_m=1.75, weight_kg=70)
    rest = ventilation_for_activity("sitting", s)
    cycle = ventilation_for_activity("cycle", s)
    run = ventilation_for_activity("run", s)

    assert 5.0 < rest.minute_ventilation_l_min < 9.5, rest.minute_ventilation_l_min
    assert 0.35 < rest.tidal_volume_l < 0.75, rest.tidal_volume_l
    assert 10 < rest.breathing_frequency < 20, rest.breathing_frequency
    assert rest.oral_fraction < 0.05

    assert 35 < cycle.minute_ventilation_l_min < 70, cycle.minute_ventilation_l_min
    assert cycle.oral_fraction > 0.05, "should recruit the oral route"
    assert run.minute_ventilation_l_min > cycle.minute_ventilation_l_min
    assert run.oral_fraction > cycle.oral_fraction

    print("  sitting %.1f L/min (VT %.2f L, f %.0f)  cycling %.0f L/min (oral %.0f%%)"
          "  running %.0f L/min (oral %.0f%%)" % (
              rest.minute_ventilation_l_min, rest.tidal_volume_l, rest.breathing_frequency,
              cycle.minute_ventilation_l_min, cycle.oral_fraction * 100,
              run.minute_ventilation_l_min, run.oral_fraction * 100,
          ))


def test_hygroscopic_growth():
    """Urban aerosol grows substantially on entering saturated airway air."""
    gf = float(hygroscopic_growth_factor(0.5e-6, kappa=0.3, relative_humidity=0.995))
    assert 1.5 < gf < 4.0, gf
    dry = float(hygroscopic_growth_factor(0.5e-6, kappa=0.03, relative_humidity=0.995))
    assert dry < gf, "hydrophobic dust must grow less than sulphate-rich aerosol"
    print("  growth factor at 99.5%% RH: kappa=0.30 -> %.2f, kappa=0.03 -> %.2f" % (gf, dry))


def test_deposition_responds_to_exertion():
    """
    The headline claim of the whole project: same air, different person-state,
    materially different deposited dose.
    """
    s = Subject(age_years=30, sex="male", height_m=1.75, weight_kg=70)
    rest_v = ventilation_for_activity("sitting", s)
    cycle_v = ventilation_for_activity("cycle", s)

    rest = compute_deposition(0.6, 2.0, rest_v, s, "traffic", 0.55)
    cycle = compute_deposition(0.6, 2.0, cycle_v, s, "traffic", 0.55)

    assert 0.05 < rest.total < 0.75, rest.total
    assert 0.05 < cycle.total < 0.95, cycle.total

    conc = 80.0  # ug/m3
    rest_dose_per_hour = conc * rest_v.minute_ventilation_l_min * 60 / 1000 * rest.total
    cycle_dose_per_hour = conc * cycle_v.minute_ventilation_l_min * 60 / 1000 * cycle.total
    ratio = cycle_dose_per_hour / rest_dose_per_hour
    assert ratio > 3.0, f"exertion must dominate; got {ratio:.1f}x"

    print("  at 80 ug/m3: sitting %.0f ug/h, cycling %.0f ug/h -> %.1fx" % (
        rest_dose_per_hour, cycle_dose_per_hour, ratio
    ))
    print("  deposition fractions: sitting %.3f, cycling %.3f" % (rest.total, cycle.total))
    print("  regional (cycling): %s" % {
        k: round(v, 4) for k, v in cycle.regional.items()
    })


def test_deposition_mass_conservation():
    """Nothing may deposit more than was inhaled."""
    s = Subject()
    v = ventilation_for_activity("walk", s)
    for mmd, gsd in ((0.05, 1.8), (0.6, 2.0), (2.5, 2.0), (5.0, 2.2), (10.0, 2.4)):
        r = compute_deposition(mmd, gsd, v, s)
        assert r.total <= r.inhalable + 1e-6, (mmd, r.total, r.inhalable)
        assert r.total >= 0
        assert abs(r.per_generation.sum() - r.thoracic) < 1e-9
    print("  mass conservation holds across 0.05-10 um")


def test_phenotype_effects():
    """Asthma narrows airways and impairs clearance -> more central deposition."""
    healthy = Subject(phenotype="healthy")
    asthma = Subject(phenotype="moderate_asthma")
    v_h = ventilation_for_activity("walk", healthy)
    v_a = ventilation_for_activity("walk", asthma)

    d_h = compute_deposition(0.6, 2.0, v_h, healthy)
    d_a = compute_deposition(0.6, 2.0, v_a, asthma)
    central_h = d_h.regional["bronchial"] + d_h.regional["bronchiolar"]
    central_a = d_a.regional["bronchial"] + d_a.regional["bronchiolar"]
    assert central_a > central_h, (central_a, central_h)
    print("  central deposition: healthy %.4f, moderate asthma %.4f (+%.0f%%)" % (
        central_h, central_a, 100 * (central_a / central_h - 1)
    ))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            print(f"\n{t.__name__}")
            t()
            print("  PASS")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
