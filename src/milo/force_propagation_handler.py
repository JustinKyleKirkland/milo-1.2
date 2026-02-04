#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate the next position using force data from previous step."""

from milo import containers
from milo import enumerations as en
from milo.program_state import ProgramState
from milo.thermostats import Thermostat

import numpy as np

def get_propagation_handler(ps: ProgramState):
    """Return the correct propagation handler class based on program state."""
    if ps.propagation_algorithm is \
            en.PropagationAlgorithm.VERLET:
        return Verlet
    elif ps.propagation_algorithm is \
            en.PropagationAlgorithm.VELOCITY_VERLET:
        return VelocityVerlet
    elif ps.propagation_algorithm is \
            en.PropagationAlgorithm.STEEPEST_DESCENT:
        return SteepestDescent
    else:
        raise ValueError(f"Unknown force propagation algorithm:"
                         f"{ps.propagation_algorithm}")


class ForcePropagationHandler:
    """Template class for force propagation handlers."""

    @staticmethod
    def _calculate_acceleration(ps: ProgramState):
        """Calculate acceleration with F = m*a."""

        acceleration = containers.Accelerations.from_forces(
            ps.forces[-1], ps.atoms)
        for group_index in ps.frozen:
            for i in ps.molecule_groups[group_index]:
                acceleration.alter(
                    i, 0, 0, 0, en.AccelerationUnit.METER_PER_SEC_SQRD)
        ps.accelerations.append(acceleration)

    @staticmethod
    def _calculate_velocity(ps: ProgramState):
        """Calculate velocity with v(n) = v(n-1) + 1/2*(a(n-1) + a(n))*dt."""
        acceleration_term = containers.Velocities.from_acceleration(
            ps.accelerations[-1] + ps.accelerations[-2], ps.step_size) * 0.5
        velocity = ps.velocities[-1] + acceleration_term
        for group_index in ps.frozen:
            for i in ps.molecule_groups[group_index]:
                velocity.alter(
                    i, 0, 0, 0, en.VelocityUnit.METER_PER_SEC)
        ps.velocities.append(velocity)


class Verlet(ForcePropagationHandler):
    """
    Calculates the next structure using the Verlet algorithm.

    Each pass calculates the acceleration and velocity of the previous time
    step, then calculates the new positions for the current time step.

    Velocities are calculated in this algorithm only to be output. They are
    not used in the actual force propagation algorithm.

    Verlet algorithm equations:
        a(n-1) = F*m
        x(n) = x(n-1) + v(n-1)*dt + 1/2*a(n-1)*(dt^2);    when n == 1
             = 2*x(n-1) - x(n-2) + a(n-1)*(dt^2);         when n >= 2

        v(n-1) = v(n-2) + 1/2*(a(n-2) + a(n-1))*dt;       only used for output
    """

    @classmethod
    def run_next_step(cls, ps: ProgramState, tc: Thermostat):
        """Calculate the next structure using the Verlet algorithm."""
        if tc is not None:
            raise RuntimeError(
                "cannot use a thermostat with velocityless Verlet propogation\n"
                "try using 'integration_algorithm velocity_verlet' in the Milo input file" 
            )
        # Calculate a(n-1) from forces
        cls._calculate_acceleration(ps)

        # Calculate v(n-1) using equation above (only used for output)
        if not ps.first_step:
            cls._calculate_velocity(ps)

        # Calculate x(n) using one of the equations above
        if ps.first_step:
            accelerations = ps.accelerations[-1]
            velocities = ps.velocities[-1]
            structure = ps.structures[-1]
            step_size = ps.step_size
            coordinate_change = containers.Positions.from_velocity(
                velocities, step_size
            )
            coordinate_change += 0.5 * containers.Positions.from_acceleration(
                accelerations, step_size
            )
            if ps.constraints:
                from AaronTools.internal_coordinates import (
                    CartesianCoordinate,
                    XCoordinate,
                    YCoordinate,
                    ZCoordinate,
                )
                for con in ps.constraints:
                    if isinstance(con, CartesianCoordinate):
                        coordinate_change.alter(con.atom, 0, 0, 0, en.DistanceUnit.ANGSTROM)
                    else:
                        raise NotImplementedError(
                            "constraint type not implemented with Verlet propogator: %s" % repr(con)
                        )
            structure += coordinate_change
            ps.append_structure(structure)
        else:
            current = ps.structures[-1]
            previous = ps.get_COM_translated_structure(-2, False)
            accelerations = ps.accelerations[-1]
            step_size = ps.step_size
            structure = (current * 2) - previous
            structure += containers.Positions.from_acceleration(accelerations, step_size)
            if ps.constraints:
                from AaronTools.internal_coordinates import (
                    CartesianCoordinate,
                )
                for con in ps.constraints:
                    if isinstance(con, CartesianCoordinate):
                        structure.alter(con.atom, *current[con.atom].as_angstrom(con.atom), en.DistanceUnit.ANGSTROM)
                    else:
                        raise NotImplementedError(
                            "constraint type not implemented with Verlet propogator: %s" % repr(con)
                        )
            structure += coordinate_change
            ps.append_structure(structure)

        # Set flags
        ps.set_boundary_flags()

        # Replace the calculated structure with the structure that ensures
        # everything is inside the box
        ps.get_COM_translated_structure(-1, True)

        # Correct velocities if the molecule crossed the boundary
        new_velocities = ps.get_COM_corrected_velocities(update_ps=False)

        ps.velocities[-1] = new_velocities


class VelocityVerlet(ForcePropagationHandler):
    """
    Calculates the next structure using the Velocity Verlet algorithm.

    Each pass calculates the acceleration and velocity of the previous time
    step, then calculates the new positions for the current time step.

    On the first pass, the velocities are not calculated and instead come from
    initialization.

    molecule_group limits the molecules which are moved in this
    time step.

    Velocity Verlet algorithm equations:
        a(n-1) = F*m
        v(n-1) = v(n-2) + 1/2*(a(n-2) + a(n-1))*dt
        x(n) = x(n-1) + v(n-1)*dt + 1/2*a(n-1)*dt^2
    """

    @classmethod
    def run_next_step(cls, ps: ProgramState, tc: Thermostat):
        """Calculate the next structure using the Velocity Verlet algorithm."""
        # Calculate a(n-1) from forces
        cls._calculate_acceleration(ps)

        # Calculate v(n-1) using equation above
        if len(ps.accelerations) > 1:
            cls._calculate_velocity(ps)
            if tc is not None:
                tc.adjust_velocities(ps)

        # Calculate x(n) using equation above
        accelerations = ps.accelerations[-1]
        velocities = ps.velocities[-1]
        structure = ps.structures[-1]
        step_size = ps.step_size
        coordinate_change = containers.Positions.from_velocity(
            velocities, step_size
        )
        coordinate_change += 0.5 * containers.Positions.from_acceleration(
            accelerations, step_size
        )
        if ps.constraints:
            from AaronTools.internal_coordinates import (
                CartesianCoordinate,
            )
            for con in ps.constraints:
                if isinstance(con, CartesianCoordinate):
                    coordinate_change.alter(con.atom, 0, 0, 0, en.DistanceUnit.ANGSTROM) 
                else:
                    raise NotImplementedError(
                        "constraint type not implemented with Verlet propogator: %s" % repr(con)
                    )

        structure += coordinate_change
        ps.append_structure(structure)
       
        # Set flags
        ps.set_boundary_flags()

        # Replace the calculated structure with the structure that ensures
        # everything is inside the box
        ps.get_COM_translated_structure(-1, True)

        # Correct velocities if the molecule crossed the boundary
        new_velocities = ps.get_COM_corrected_velocities(update_ps=True)


class SteepestDescent(ForcePropagationHandler):
    """
    steepest descent with momentum
    take a small step in the direction of the force
    
    with a learning rate that is too large, steepest descent tends to oscillate around
    the minimum
    with a learning rate that is too small, it will take longer to get close to the minimum

    for momentum, also take a small step in the direction of the previous step
    this helps reduce oscillations
    """

    @classmethod
    def run_next_step(cls, ps: ProgramState, tc: Thermostat):
        """Calculate the next structure using the steepest descent algorithm.
        tc is ignored, as steepest descent doesn't use velocities"""
        cls._calculate_acceleration(ps)

        # use mass-weighted forces (acceleration)
        forces = np.array(ps.forces[-1].as_millidyne())
        for group_index in ps.frozen:
            forces[ps.molecule_groups[group_index], :] *= 0
        masses = np.array([a.mass for a in ps.atoms])
        accelerations = forces / masses[:, np.newaxis]
        # just in case someone does something with 0 mass
        # not sure why they would
        accelerations[np.isnan(accelerations)] = 0.0
        structure = np.array(ps.structures[-1].as_angstrom())
        step_size = ps.learning_rate
        # no atom can move more than step_size
        # if no atom is moved more than step_size, the step
        # is still scaled by step_size
        a_norm = np.linalg.norm(accelerations, axis=1)
        a_max = max(a_norm)
        if a_max > ps.max_step_size:
            step_size *= (ps.max_step_size / a_max)
        try:
            previous_structure = np.array(ps.structures[-2].as_angstrom())
            previous_dx = structure - previous_structure
            step_size *= (1 - ps.momentum_ratio)
            structure += ps.momentum_ratio * ps.learning_rate * previous_dx
        except IndexError:
            # it's the first step - we don't have 2 structures
            pass

        if ps.constraints:
            from AaronTools.internal_coordinates import (
                CartesianCoordinate,
            )
            for con in ps.constraints:
                if isinstance(con, CartesianCoordinate):
                    step_size.alter(con.atom, 0, 0, 0, en.DistanceUnit.ANGSTROM)
                else:
                    raise NotImplementedError(
                        "constraint type not implemented with Verlet propogator: %s" % repr(con)
                    )
            
        structure += step_size * accelerations
        positions = containers.Positions()
        for xyz in structure:
            positions.append(*xyz, en.DistanceUnit.ANGSTROM)

        ps.append_structure(positions)
      
        # Set flags
        ps.set_boundary_flags()

        # Replace the calculated structure with the structure that ensures
        # everything is inside the box
        ps.get_COM_translated_structure(-1, True)


