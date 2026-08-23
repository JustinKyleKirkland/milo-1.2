"""Check physical constants against reference values and for self consistency."""

import math

import pytest

from milo import scientific_constants as sc


# CODATA / NIST reference values
HARTREE_IN_RECIP_CM = 219474.6313632
HARTREE_IN_EV = 27.211386245988
HARTREE_IN_KCAL_PER_MOLE = 627.5094740631
BOHR_IN_ANGSTROM = 0.529177210903


def test_wavenumber_to_hartree_matches_reference():
    """1 Eh must be 219474.63 cm^-1.

    Regression test: this used the speed of light in m/s rather than cm/s,
    which made the constant 100x too small.
    """
    assert 1 / sc.WAVENUMBER_TO_HARTREE == pytest.approx(HARTREE_IN_RECIP_CM, rel=1e-9)


def test_wavenumber_to_hartree_agrees_with_recip_cm_to_joule():
    """The two cm^-1 conversions must describe the same physics."""
    via_joule = sc.RECIP_CM_TO_JOULE * sc.JOULE_TO_HARTREE
    assert sc.WAVENUMBER_TO_HARTREE == pytest.approx(via_joule, rel=1e-12)


def test_speed_of_light_in_cm_per_sec():
    assert sc.c_CM_PER_SEC == pytest.approx(sc.c_M_PER_SEC * 100, rel=1e-12)


def test_hartree_to_electronvolt():
    ratio = sc.HARTREE_TO_JOULE * sc.JOULE_TO_ELECTRONVOLT
    assert ratio == pytest.approx(HARTREE_IN_EV, rel=1e-9)


def test_hartree_to_kcal_per_mole():
    ratio = sc.HARTREE_TO_JOULE * sc.JOULE_TO_KCAL_PER_MOLE
    assert ratio == pytest.approx(HARTREE_IN_KCAL_PER_MOLE, rel=1e-9)


def test_bohr_to_angstrom():
    assert sc.BOHR_TO_ANGSTROM == pytest.approx(BOHR_IN_ANGSTROM, rel=1e-12)


def test_gas_constant():
    """R = k * N_A, about 8.314 J / (K mol)."""
    assert sc.GAS_CONSTANT_JOULE == pytest.approx(8.31446261815324, rel=1e-9)


@pytest.mark.parametrize(
    "forward,reverse",
    [
        ("ANGSTROM_TO_METER", "METER_TO_ANGSTROM"),
        ("BOHR_TO_ANGSTROM", "ANGSTROM_TO_BOHR"),
        ("BOHR_TO_METER", "METER_TO_BOHR"),
        ("AMU_TO_KG", "KG_TO_AMU"),
        ("NEWTON_TO_DYNE", "DYNE_TO_NEWTON"),
        ("CALORIE_TO_JOULE", "JOULE_TO_CALORIE"),
        ("HARTREE_TO_JOULE", "JOULE_TO_HARTREE"),
        ("ELECTRONVOLT_TO_JOULE", "JOULE_TO_ELECTRONVOLT"),
        ("JOULE_TO_KCAL_PER_MOLE", "KCAL_PER_MOLE_TO_JOULE"),
        ("RECIP_CM_TO_JOULE", "JOULE_TO_RECIP_CM"),
        ("JOULE_TO_MILLIDYNE_ANGSTROM", "MILLIDYNE_ANGSTROM_TO_JOULE"),
        ("HARTREE_PER_BOHR_TO_NEWTON", "NEWTON_TO_HARTREE_PER_BOHR"),
        ("NEWTOM_TO_EV_PER_ANG", "EV_PER_ANG_TO_NEWTON"),
        ("SECOND_TO_FEMTOSECOND", "FEMTOSECOND_TO_SECOND"),
        ("ATOMIC_TO_SECOND", "SECOND_TO_ATOMIC"),
        ("TO_KILO", "FROM_KILO"),
        ("TO_MILLI", "FROM_MILLI"),
        ("TO_CENTI", "FROM_CENTI"),
        ("TO_FEMTO", "FROM_FEMTO"),
    ],
)
def test_conversion_pairs_are_reciprocal(forward, reverse):
    """Every X_TO_Y must be the exact reciprocal of its Y_TO_X."""
    a = getattr(sc, forward)
    b = getattr(sc, reverse)
    assert a * b == pytest.approx(1.0, rel=1e-12)


def test_atomic_time_unit():
    """1 atomic time unit is about 24.19 attoseconds."""
    assert sc.ATOMIC_TO_SECOND == pytest.approx(2.4188843265857e-17, rel=1e-12)
    assert math.isclose(1 / sc.SECOND_TO_ATOMIC, sc.ATOMIC_TO_SECOND)
