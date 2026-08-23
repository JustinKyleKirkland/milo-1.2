"""Unit round trips and arithmetic for the container classes."""

import operator

import pytest

from milo import containers
from milo import enumerations as en
from milo import scientific_constants as sc


class TestPositions:
    def test_angstrom_round_trip(self):
        p = containers.Positions()
        p.append(1.0, 2.0, 3.0, en.DistanceUnit.ANGSTROM)
        assert p.as_angstrom(0) == pytest.approx((1.0, 2.0, 3.0))

    def test_bohr_input_converts_to_angstrom(self):
        p = containers.Positions()
        p.append(1.0, 0.0, 0.0, en.DistanceUnit.BOHR)
        assert p.as_angstrom(0)[0] == pytest.approx(sc.BOHR_TO_ANGSTROM)
        assert p.as_bohr(0)[0] == pytest.approx(1.0)

    def test_meter_round_trip(self):
        p = containers.Positions()
        p.append(1e-10, 0.0, 0.0, en.DistanceUnit.METER)
        assert p.as_angstrom(0)[0] == pytest.approx(1.0)
        assert p.as_meter(0)[0] == pytest.approx(1e-10)

    def test_alter_replaces_in_place(self):
        p = containers.Positions()
        p.append(1.0, 1.0, 1.0, en.DistanceUnit.ANGSTROM)
        p.alter(0, 9.0, 8.0, 7.0, en.DistanceUnit.ANGSTROM)
        assert p.as_angstrom(0) == pytest.approx((9.0, 8.0, 7.0))
        assert len(p) == 1

    def test_unknown_unit_raises(self):
        p = containers.Positions()
        with pytest.raises(ValueError):
            p.append(1, 1, 1, en.VelocityUnit.METER_PER_SEC)

    def test_add_and_subtract(self):
        a, b = containers.Positions(), containers.Positions()
        a.append(1.0, 2.0, 3.0, en.DistanceUnit.ANGSTROM)
        b.append(0.5, 0.5, 0.5, en.DistanceUnit.ANGSTROM)
        assert (a + b).as_angstrom(0) == pytest.approx((1.5, 2.5, 3.5))
        assert (a - b).as_angstrom(0) == pytest.approx((0.5, 1.5, 2.5))

    def test_scalar_multiplication_both_sides(self):
        a = containers.Positions()
        a.append(1.0, 2.0, 3.0, en.DistanceUnit.ANGSTROM)
        assert (a * 2).as_angstrom(0) == pytest.approx((2.0, 4.0, 6.0))
        assert (2 * a).as_angstrom(0) == pytest.approx((2.0, 4.0, 6.0))

    def test_from_velocity_is_v_times_t(self):
        v = containers.Velocities()
        v.append(100.0, 0.0, 0.0, en.VelocityUnit.METER_PER_SEC)
        dt = containers.Time(1.0, en.TimeUnit.FEMTOSECOND)
        dx = containers.Positions.from_velocity(v, dt)
        # 100 m/s for 1 fs is 1e-13 m, which is 1e-3 angstrom
        assert dx.as_angstrom(0)[0] == pytest.approx(1e-3)

    def test_from_velocity_rejects_wrong_types(self):
        with pytest.raises(TypeError):
            containers.Positions.from_velocity(object(), object())


class TestVelocities:
    def test_angstrom_per_fs_round_trip(self):
        v = containers.Velocities()
        v.append(1.0, 0.0, 0.0, en.VelocityUnit.ANGSTROM_PER_FS)
        # 1 angstrom/fs is 1e5 m/s
        assert v.as_meter_per_sec(0)[0] == pytest.approx(1e5)
        assert v.as_angstrom_per_fs(0)[0] == pytest.approx(1.0)

    def test_angstrom_per_sec_round_trip(self):
        v = containers.Velocities()
        v.append(1e10, 0.0, 0.0, en.VelocityUnit.ANGSTROM_PER_SEC)
        assert v.as_meter_per_sec(0)[0] == pytest.approx(1.0)

    def test_from_acceleration_is_a_times_t(self):
        a = containers.Accelerations()
        a.append(10.0, 0.0, 0.0, en.AccelerationUnit.METER_PER_SEC_SQRD)
        dt = containers.Time(2.0, en.TimeUnit.SECOND)
        dv = containers.Velocities.from_acceleration(a, dt)
        assert dv.as_meter_per_sec(0)[0] == pytest.approx(20.0)


class TestAccelerations:
    def test_from_forces_is_f_over_m(self, water_atoms):
        f = containers.Forces()
        for _ in range(3):
            f.append(1.0, 0.0, 0.0, en.ForceUnit.NEWTON)
        a = containers.Accelerations.from_forces(f, water_atoms)
        expected = 1.0 / (water_atoms[0].mass * sc.AMU_TO_KG)
        assert a.as_meter_per_sec_sqrd(0)[0] == pytest.approx(expected)

    def test_heavier_atom_accelerates_less(self, water_atoms):
        f = containers.Forces()
        for _ in range(3):
            f.append(1.0, 0.0, 0.0, en.ForceUnit.NEWTON)
        a = containers.Accelerations.from_forces(f, water_atoms)
        oxygen = a.as_meter_per_sec_sqrd(0)[0]
        hydrogen = a.as_meter_per_sec_sqrd(1)[0]
        assert oxygen < hydrogen


class TestForces:
    def test_hartree_per_bohr_round_trip(self):
        f = containers.Forces()
        f.append(1.0, 0.0, 0.0, en.ForceUnit.HARTREE_PER_BOHR)
        assert f.as_newton(0)[0] == pytest.approx(sc.HARTREE_PER_BOHR_TO_NEWTON)
        assert f.as_hartree_per_bohr(0)[0] == pytest.approx(1.0)

    def test_dyne_round_trip(self):
        f = containers.Forces()
        f.append(1e5, 0.0, 0.0, en.ForceUnit.DYNE)
        assert f.as_newton(0)[0] == pytest.approx(1.0)
        assert f.as_dyne(0)[0] == pytest.approx(1e5)

    def test_as_newton_returns_a_copy(self):
        """Mutating the returned list must not corrupt the container."""
        f = containers.Forces()
        f.append(1.0, 2.0, 3.0, en.ForceUnit.NEWTON)
        grabbed = f.as_newton()
        grabbed[0] = (99.0, 99.0, 99.0)
        assert f.as_newton(0) == pytest.approx((1.0, 2.0, 3.0))


class TestEnergy:
    def test_hartree_round_trip(self):
        e = containers.Energy(1.0, en.EnergyUnit.HARTREE)
        assert e.as_joule() == pytest.approx(sc.HARTREE_TO_JOULE)
        assert e.as_hartree() == pytest.approx(1.0)

    def test_kcal_per_mole_round_trip(self):
        e = containers.Energy(1.0, en.EnergyUnit.KCAL_PER_MOLE)
        assert e.as_kcal_per_mole() == pytest.approx(1.0)

    def test_arithmetic_and_ordering(self):
        a = containers.Energy(3.0)
        b = containers.Energy(1.0)
        assert (a + b).as_joule() == pytest.approx(4.0)
        assert (a - b).as_joule() == pytest.approx(2.0)
        assert (a * 2).as_joule() == pytest.approx(6.0)
        assert b < a

    def test_comparison_with_non_energy_raises(self):
        with pytest.raises(TypeError):
            operator.lt(containers.Energy(1.0), 1.0)


class TestTime:
    def test_femtosecond_round_trip(self):
        t = containers.Time(1.0, en.TimeUnit.FEMTOSECOND)
        assert t.as_second() == pytest.approx(1e-15)
        assert t.as_femtosecond() == pytest.approx(1.0)

    def test_atomic_units(self):
        """1 fs is about 41.34 atomic time units."""
        t = containers.Time(1.0, en.TimeUnit.FEMTOSECOND)
        assert t.as_atomic() == pytest.approx(41.341373, rel=1e-5)


class TestMasses:
    def test_amu_kilogram_gram_consistency(self):
        m = containers.Masses()
        m.append(1.0, en.MassUnit.AMU)
        assert m.as_kilogram(0) == pytest.approx(sc.AMU_TO_KG)
        assert m.as_gram(0) == pytest.approx(sc.AMU_TO_KG * 1e3)

    def test_gram_input(self):
        m = containers.Masses()
        m.append(1e-3, en.MassUnit.GRAM)
        assert m.as_kilogram(0) == pytest.approx(1e-6)
