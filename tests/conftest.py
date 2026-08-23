"""Shared fixtures for the Milo test suite."""

import pytest

from milo import atom
from milo import containers
from milo import enumerations as en


@pytest.fixture
def water_atoms():
    """Three atoms, O H H, with default isotope masses."""
    return [atom.Atom.from_symbol(s) for s in ("O", "H", "H")]


@pytest.fixture
def water_positions():
    """A rough water geometry in angstroms."""
    positions = containers.Positions()
    for x, y, z in (
        (0.000000, 0.000000, 0.117300),
        (0.000000, 0.757200, -0.469200),
        (0.000000, -0.757200, -0.469200),
    ):
        positions.append(x, y, z, en.DistanceUnit.ANGSTROM)
    return positions


@pytest.fixture
def zero_velocities():
    """Three atoms worth of zero velocity."""
    velocities = containers.Velocities()
    for _ in range(3):
        velocities.append(0, 0, 0, en.VelocityUnit.METER_PER_SEC)
    return velocities
