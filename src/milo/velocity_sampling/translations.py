#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sample translational velocity for molecule groups in program state."""

import numpy as np

from milo import containers
from milo import energy_calculator
from milo import enumerations as en
from milo import scientific_constants as sc


def sample(ps):
    """
    Sample translational velocities from a Maxwell-Boltzmann distribution.

    x-, y- and z-components of velocity are indiviudally sampled from a
    Gaussian distribution with a mean of 0 and a standard deviation of
    a = sqrt(kT/m). The resulting speed (sqrt(x^2+y^2+z^2)) will then be from
    the correct Maxwell-Boltzmann distribution.

    The velocities are scaled by sqrt(translational_energy_scalar) so that the
    energy is scaled by translational_energy_scalar.
    """

    velocities = containers.Velocities()
    for _ in range(ps.number_atoms):
        velocities.append(0, 0, 0, en.VelocityUnit.METER_PER_SEC)

    print("### Translational Velocity Sampling ------------------------------")
    if not ps.translations:
        print("  No translational velocity added.")
        print()
        return velocities

    for group_index in ps.translations:
        molecule_group = ps.molecule_groups[group_index]
        if not molecule_group:
            continue

        mass = sum(ps.atoms[i].mass for i in molecule_group) * sc.AMU_TO_KG
        a = np.sqrt(sc.k_JOULE_PER_KELVIN * ps.temperature / mass)
        x, y, z = [ps.random.gauss(0, a) for _ in range(3)]

        for index in molecule_group:
            velocities.alter(index, x, y, z, en.VelocityUnit.METER_PER_SEC)

    # Scale translational velcoities, if requested
    if ps.translational_energy_scalar != 1:
        scalar = np.sqrt(ps.translational_energy_scalar)
        print(f"  Scaling translational velocities by {scalar:.6f}, so the")
        print(f"  translational energy will be scaled by "
              f"{ps.translational_energy_scalar}.")
        velocities *= scalar

    print("  Translational Velocities (meter/second):")
    for atom, (x, y, z) in zip(ps.atoms, velocities.as_meter_per_sec()):
        print(f"    {atom.symbol:2} {x:15.6e} {y:15.6e} {z:15.6e}")

    print("  Translational Kinetic Energy (kcal/mol):")
    energy = energy_calculator.kinetic_energy(velocities, ps.atoms)
    print(f"    {energy.as_kcal_per_mole():.6f}")

    print()

    return velocities
