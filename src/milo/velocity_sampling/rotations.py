#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sample rotational velocity for molecule groups in program state."""

import numpy as np

from milo import containers
from milo import energy_calculator
from milo import enumerations as en
from milo import scientific_constants as sc


def sample(ps):
    """Calculate rotational velocities."""

    velocities = containers.Velocities()
    for _ in range(ps.number_atoms):
        velocities.append(0, 0, 0, en.VelocityUnit.METER_PER_SEC)

    print("### Rotational Velocity Sampling ---------------------------------")

    if not ps.rotations:
        print("  No rotational velocity added.")
        print()
        return velocities

    moments_of_inertia = list()
    angular_momenta = list()

    for group_index in ps.rotations:
        molecule_group = ps.molecule_groups[group_index]
        if not molecule_group:
            continue

        # Shift coordinates to have center of mass at (0, 0, 0)
        masses = np.array(
            [ps.atoms[i].mass * sc.AMU_TO_KG for i in molecule_group])
        com = np.array(
            ps.get_molecule_group_COM(molecule_group).as_meter(0))
        coords = np.array(
            [ps.structures[-1].as_meter(i) for i in molecule_group])
        centered = coords - com

        # Define moments of inertia tensor
        x = centered[:, 0]
        y = centered[:, 1]
        z = centered[:, 2]
        inertia_tensor = np.array([
            [np.sum(masses * (y**2 + z**2)),
                -np.sum(masses * x * y),
                -np.sum(masses * x * z)],
            [-np.sum(masses * x * y),
                np.sum(masses * (x**2 + z**2)),
                -np.sum(masses * y * z)],
            [-np.sum(masses * x * z),
                -np.sum(masses * y * z),
                np.sum(masses * (x**2 + y**2))],
        ])

        # Find principal rotation axes (columns of V) and moments of inertia
        moments, V = np.linalg.eigh(inertia_tensor)
        moments_of_inertia.append(moments)
        if np.linalg.det(V) < 0:  # ensure right handed coordinate system
            V[:, 2] = -V[:, 2]

        # Define rotation matrices
        # M --> Molecule (coordinate system defined by principal rotation axes)
        # S --> Simulation (coordinate system used everywhere else)
        R_M_to_S = V
        R_S_to_M = V.T

        # Get coordinates in molecule principal axes frame
        coords_M = (R_S_to_M @ centered.T).T

        # Angular momentum sampling
        kT = sc.k_JOULE_PER_KELVIN * ps.temperature
        if ps.rotational_sampling is en.RotationalSampling.EQUIPARTITION:
            angular_momentum = np.sqrt(moments * kT)
            signs = np.array([ps.random.one_or_neg_one() for _ in range(3)])
            angular_momentum *= signs
        elif ps.rotational_sampling is en.RotationalSampling.SYMMETRIC_TOP:
            Ix, Iy, Iz = moments
            if (Iy - Ix) > (Iz - Iy):  # Ix < Iy ~= Iz (prolate)
                Lx = ps.random.gauss(mu=0, sigma=np.sqrt(Ix * kT))
                R1 = ps.random.uniform()
                Ltot = np.sqrt(Lx**2 - (2 * Iz * kT * np.log(1 - R1)))
                R2 = ps.random.uniform()
                Ly = np.sqrt(Ltot**2 - Lx**2) * np.sin(2 * np.pi * R2)
                Lz = np.sqrt(Ltot**2 - Lx**2) * np.cos(2 * np.pi * R2)
            else:  # # Ix ~= Iy < Iz (oblate)
                Lz = ps.random.gauss(mu=0, sigma=np.sqrt(Iz * kT))
                R1 = ps.random.uniform()
                Ltot = np.sqrt(Lz**2 - (2 * Ix * kT * np.log(1 - R1)))
                R2 = ps.random.uniform()
                Lx = np.sqrt(Ltot**2 - Lz**2) * np.sin(2 * np.pi * R2)
                Ly = np.sqrt(Ltot**2 - Lz**2) * np.cos(2 * np.pi * R2)
            angular_momentum = np.array([Lx, Ly, Lz])
        angular_momenta.append(angular_momentum)

        # Calculate rotational speeds from angular momentum
        angular_speed = angular_momentum / moments
        angular_speed[np.isnan(angular_speed)] = 0.0  # For linear molecules

        # Convert to polar coordinates
        x_M = coords_M[:, 0]
        y_M = coords_M[:, 1]
        z_M = coords_M[:, 2]
        r = np.sqrt(x_M**2 + y_M**2 + z_M**2)

        theta_zrot = np.arccos(z_M / r)  # inclination angle relative to z-axis
        theta_zrot[np.isnan(theta_zrot)] = 0.0  # For when r = 0
        phi_zrot = np.arctan2(y_M, x_M)

        theta_yrot = np.arccos(y_M / r)  # inclination angle relative to y-axis
        theta_yrot[np.isnan(theta_yrot)] = 0.0  # For when r = 0
        phi_yrot = np.arctan2(x_M, z_M)

        theta_xrot = np.arccos(x_M / r)  # inclination angle relative to x-axis
        theta_xrot[np.isnan(theta_xrot)] = 0.0  # For when r = 0
        phi_xrot = np.arctan2(z_M, y_M)

        # Calculate the xyz atomic velocities for each rotational axis
        zeros = np.zeros(len(molecule_group))

        x_col = -np.sin(phi_zrot) * np.sin(theta_zrot) * r * angular_speed[2]
        y_col = np.cos(phi_zrot) * np.sin(theta_zrot) * r * angular_speed[2]
        zrot = np.column_stack((x_col, y_col, zeros))

        x_col = np.cos(phi_yrot) * np.sin(theta_yrot) * r * angular_speed[1]
        z_col = -np.sin(phi_yrot) * np.sin(theta_yrot) * r * angular_speed[1]
        yrot = np.column_stack((x_col, zeros, z_col))

        y_col = -np.sin(phi_xrot) * np.sin(theta_xrot) * r * angular_speed[0]
        z_col = np.cos(phi_xrot) * np.sin(theta_xrot) * r * angular_speed[0]
        xrot = np.column_stack((zeros, y_col, z_col))

        # Sum the velocities
        tot_rot_M = zrot + yrot + xrot

        # Put the velocities back into the simulation coordinate system
        total_rotational_velocity = (R_M_to_S @ tot_rot_M.T).T

        # Save in container
        for i, (x, y, z) in zip(molecule_group, total_rotational_velocity):
            velocities.alter(i, x, y, z, en.VelocityUnit.METER_PER_SEC)

    # Summary Output
    print("  Moment of Inertia (kg m^2):")
    print("  Molecule Group              Ix              Iy              Iz")
    print("  --------------------------------------------------------------")
    for group_index, (x, y, z) in zip(ps.rotations, moments_of_inertia):
        print(f"  {group_index + 1:>14} {x:15.6e} {y:15.6e} {z:15.6e}")

    print("  Angular Momentum (kg m^2/s):")
    print("  Molecule Group              Lx              Ly              Lz")
    print("  --------------------------------------------------------------")
    for group_index, (x, y, z) in zip(ps.rotations, angular_momenta):
        print(f"  {group_index + 1:>14} {x:15.6e} {y:15.6e} {z:15.6e}")

    # Scale rotational velcoities, if requested
    if ps.rotational_energy_scalar != 1:
        scalar = np.sqrt(ps.rotational_energy_scalar)
        print(f"  Scaling rotational velocities by {scalar:.6f}, so the")
        print(f"  rotational energy will be scaled by "
              f"{ps.rotational_energy_scalar}.")
        velocities *= scalar

    print("  Rotational Velocities (meter/second):")
    for atom, (x, y, z) in zip(ps.atoms, velocities.as_meter_per_sec()):
        print(f"    {atom.symbol:2} {x:15.6e} {y:15.6e} {z:15.6e}")

    print("  Rotational Kinetic Energy (kcal/mol):")
    energy = energy_calculator.kinetic_energy(velocities, ps.atoms)
    print(f"    {energy.as_kcal_per_mole():.6f}")

    print()

    return velocities
