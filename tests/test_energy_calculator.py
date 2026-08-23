"""Kinetic and translational energy bookkeeping."""

import pytest

from milo import containers
from milo import energy_calculator
from milo import enumerations as en
from milo import scientific_constants as sc
from milo.atom import Atom


class TestKineticEnergy:
    def test_zero_velocity_is_zero_energy(self, water_atoms, zero_velocities):
        e = energy_calculator.kinetic_energy(zero_velocities, water_atoms)
        assert e.as_joule() == pytest.approx(0.0)

    def test_matches_one_half_m_v_squared(self):
        atoms = [Atom.from_symbol("H")]
        v = containers.Velocities()
        v.append(1000.0, 0.0, 0.0, en.VelocityUnit.METER_PER_SEC)
        expected = 0.5 * atoms[0].mass * sc.AMU_TO_KG * 1000.0**2
        assert energy_calculator.kinetic_energy(v, atoms).as_joule() == pytest.approx(expected)

    def test_scales_with_the_square_of_speed(self):
        atoms = [Atom.from_symbol("H")]
        slow, fast = containers.Velocities(), containers.Velocities()
        slow.append(100.0, 0.0, 0.0, en.VelocityUnit.METER_PER_SEC)
        fast.append(200.0, 0.0, 0.0, en.VelocityUnit.METER_PER_SEC)
        ratio = (
            energy_calculator.kinetic_energy(fast, atoms).as_joule()
            / energy_calculator.kinetic_energy(slow, atoms).as_joule()
        )
        assert ratio == pytest.approx(4.0)

    def test_components_add_in_quadrature(self):
        atoms = [Atom.from_symbol("H")]
        axis, diagonal = containers.Velocities(), containers.Velocities()
        axis.append(100.0, 0.0, 0.0, en.VelocityUnit.METER_PER_SEC)
        diagonal.append(100.0, 100.0, 100.0, en.VelocityUnit.METER_PER_SEC)
        ratio = (
            energy_calculator.kinetic_energy(diagonal, atoms).as_joule()
            / energy_calculator.kinetic_energy(axis, atoms).as_joule()
        )
        assert ratio == pytest.approx(3.0)

    def test_accepts_a_plain_list_of_velocities(self, water_atoms):
        as_list = [(0.0, 0.0, 0.0)] * 3
        e = energy_calculator.kinetic_energy(as_list, water_atoms)
        assert e.as_joule() == pytest.approx(0.0)
